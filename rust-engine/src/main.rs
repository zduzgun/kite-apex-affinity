// SPDX-License-Identifier: Apache-2.0
mod canonical_aa;
mod canonical_ccd;
mod cuda_api;
mod engine;
mod featurizer;
mod init_stage;
mod kaff;
mod prng;

use engine::{Boltz2GpuEngine, DebugCheckpoints};
use featurizer::{featurize_from_files, FeaturizeConfig};
use init_stage::CaseInputs;
use kaff::KaffStore;
use serde::Deserialize;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const EMBEDDED_PTX: &str = include_str!("../../cuda/kernels.ptx");

fn usage() -> &'static str {
    "boltz2-affinity-rs — Pure-Rust + Embedded-PTX Boltz-2 Fixed-Pose Affinity Scorer (Zero Python / Zero RDKit / Zero BOLTZ_CACHE)

Usage:
  1) Direct raw PDB + SDF + A3M scoring:
     boltz2-affinity score --receptor <rec.pdb> --ligand <lig.sdf> [--msa <[CHAIN:]aln.a3m[.gz]> ...]
                           [--case-id <name>] [--max-msa-seqs 8192] [--seed 20261201]
                           [--no-augment] [--ignore-hetatm]
                           [--weights <bundle.kaff|.kaff2>] [--repeats N] [--warmup]
                           [--output <result.json>] [--dump-featurized <dir>]

  2) Multi-pair batch scoring in one warm GPU session:
     boltz2-affinity score-batch <batch_manifest.json> [--weights <bundle.kaff|.kaff2>]
                                 [--max-msa-seqs 8192] [--seed 20261201]
                                 [--no-augment] [--ignore-hetatm] [--warmup]
                                 [--output-jsonl <results.jsonl>]

  3) Legacy pre-dumped tensor directory scoring:
     boltz2-affinity score [--weights <bundle.kaff|.kaff2>] [--repeats N] [--warmup] <case_dir> [<case_dir2> ...]

  4) Pack standalone single-file executable:
     boltz2-affinity pack-self <base_binary> <weights.kaff|.kaff2> <output_binary>
"
}

#[derive(Deserialize)]
struct BatchJob {
    case: String,
    receptor: String,
    ligand: String,
    #[serde(default)]
    msa: Vec<String>,
}

fn pack_self(base_bin: &Path, weights: &Path, output_bin: &Path) -> Result<(), String> {
    let mut bin_bytes = fs::read(base_bin).map_err(|e| format!("read {}: {e}", base_bin.display()))?;
    let w_bytes = fs::read(weights).map_err(|e| format!("read {}: {e}", weights.display()))?;
    while bin_bytes.len() % 64 != 0 {
        bin_bytes.push(0);
    }
    let w_len = w_bytes.len() as u64;
    bin_bytes.extend_from_slice(&w_bytes);
    let mut tail = [0u8; 48];
    tail[0..8].copy_from_slice(&w_len.to_le_bytes());
    tail[40..48].copy_from_slice(b"KITEAFF2");
    bin_bytes.extend_from_slice(&tail);
    if let Some(parent) = output_bin.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    fs::write(output_bin, &bin_bytes).map_err(|e| format!("write {}: {e}", output_bin.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(output_bin, fs::Permissions::from_mode(0o755));
    }
    println!(
        "{}",
        serde_json::json!({
            "packed_binary": output_bin.display().to_string(),
            "total_bytes": bin_bytes.len(),
            "total_mb": (bin_bytes.len() as f64) / 1e6,
            "weights_bytes": w_len,
            "weights_mb": (w_len as f64) / 1e6,
        })
    );
    Ok(())
}

fn dump_featurized_case(dir: &Path, c: &CaseInputs) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let wf32 = |name: &str, v: &[f32]| -> Result<(), String> {
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        fs::write(dir.join(format!("{name}.bin")), b).map_err(|e| e.to_string())
    };
    let wi64 = |name: &str, v: &[i64]| -> Result<(), String> {
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
        fs::write(dir.join(format!("{name}.bin")), b).map_err(|e| e.to_string())
    };
    wf32("coords", &c.coords)?;
    wf32("ref_pos", &c.ref_pos)?;
    wf32("ref_charge", &c.ref_charge)?;
    wf32("ref_element", &c.ref_element)?;
    wf32("ref_atom_name_chars", &c.ref_atom_name_chars)?;
    wi64("ref_space_uid", &c.ref_space_uid)?;
    wf32("atom_to_token", &c.atom_to_token)?;
    wf32("token_to_rep_atom", &c.token_to_rep_atom)?;
    wf32("res_type", &c.res_type)?;
    wf32("profile", &c.profile)?;
    wf32("profile_affinity", &c.profile_affinity)?;
    wi64("mol_type", &c.mol_type)?;
    wi64("asym_id", &c.asym_id)?;
    wi64("residue_index", &c.residue_index)?;
    wi64("entity_id", &c.entity_id)?;
    wi64("sym_id", &c.sym_id)?;
    wf32("token_bonds", &c.token_bonds)?;
    wi64("type_bonds", &c.type_bonds)?;
    wf32("affinity_token_mask", &c.affinity_token_mask)?;
    wi64("msa", &c.msa)?;
    let summary = serde_json::json!({
        "n_atoms": c.n_atoms,
        "n_tokens": c.n_tokens,
        "n_msa": c.n_msa,
    });
    fs::write(
        dir.join("summary.json"),
        serde_json::to_vec_pretty(&summary).unwrap(),
    )
    .map_err(|e| e.to_string())
}

fn run_batch(args: &[String]) -> Result<(), String> {
    let mut manifest_path: Option<PathBuf> = None;
    let mut weights_path: Option<PathBuf> = None;
    let mut output_jsonl: Option<PathBuf> = None;
    let mut warmup = false;
    let mut fcfg = FeaturizeConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights_path = Some(PathBuf::from(args.get(i).ok_or("missing --weights")?));
            }
            "--output-jsonl" => {
                i += 1;
                output_jsonl = Some(PathBuf::from(args.get(i).ok_or("missing --output-jsonl")?));
            }
            "--max-msa-seqs" => {
                i += 1;
                fcfg.max_msa_seqs = args
                    .get(i)
                    .ok_or("missing --max-msa-seqs")?
                    .parse()
                    .map_err(|_| "invalid --max-msa-seqs")?;
            }
            "--seed" => {
                i += 1;
                fcfg.seed = args
                    .get(i)
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--no-augment" => fcfg.no_augment = true,
            "--ignore-hetatm" => fcfg.ignore_hetatm = true,
            "--warmup" => warmup = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag}")),
            path => {
                if manifest_path.is_some() {
                    return Err("expected a single <batch_manifest.json>".into());
                }
                manifest_path = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let mpath = manifest_path.ok_or("missing <batch_manifest.json>")?;
    let jobs: Vec<BatchJob> = serde_json::from_slice(
        &fs::read(&mpath).map_err(|e| format!("read {}: {e}", mpath.display()))?,
    )
    .map_err(|e| format!("parse {}: {e}", mpath.display()))?;
    if jobs.is_empty() {
        return Err("batch manifest is empty".into());
    }

    let t_load = Instant::now();
    let (store, payload_bytes) = KaffStore::load_from_path_or_self(weights_path.as_deref())?;
    let unpack_s = t_load.elapsed().as_secs_f64();

    let t_gpu = Instant::now();
    let engine = Boltz2GpuEngine::load(EMBEDDED_PTX, &store)?;
    let gpu_upload_s = t_gpu.elapsed().as_secs_f64();
    let cold_ready_s = t_load.elapsed().as_secs_f64();
    drop(store);

    if warmup {
        let j0 = &jobs[0];
        let inp0 = featurize_from_files(Path::new(&j0.receptor), Path::new(&j0.ligand), &j0.msa, &fcfg)?;
        let _ = engine.score_case(&inp0, None)?;
    }

    let mut out_file = if let Some(ref op) = output_jsonl {
        if let Some(p) = op.parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
        }
        Some(fs::File::create(op).map_err(|e| format!("create {}: {e}", op.display()))?)
    } else {
        None
    };

    for job in &jobs {
        let t_feat = Instant::now();
        let inputs = featurize_from_files(
            Path::new(&job.receptor),
            Path::new(&job.ligand),
            &job.msa,
            &fcfg,
        )
        .map_err(|e| format!("case {}: {e}", job.case))?;
        let feat_s = t_feat.elapsed().as_secs_f64();

        let out = engine
            .score_case(&inputs, None)
            .map_err(|e| format!("case {} GPU forward: {e}", job.case))?;
        let (free_b, total_b) = engine.ctx.mem_info()?;

        let rec = serde_json::json!({
            "case": job.case,
            "device": engine.ctx.device_name,
            "n_atoms": inputs.n_atoms,
            "n_tokens": inputs.n_tokens,
            "n_msa": inputs.n_msa,
            "payload_mb": (payload_bytes as f64) / 1e6,
            "cold_unpack_s": unpack_s,
            "gpu_upload_s": gpu_upload_s,
            "cold_ready_s": cold_ready_s,
            "featurize_ms": feat_s * 1000.0,
            "init_stage_s": out.init_s,
            "trunk_plus_heads_s": out.forward_s,
            "warm_gpu_s": out.total_s,
            "warm_end_to_end_s": feat_s + out.total_s,
            "head1": out.head1,
            "head2": out.head2,
            "affinity_pred_value": out.affinity_pred_value,
            "ranking_score": out.ranking_score,
            "prob1": out.prob1,
            "prob2": out.prob2,
            "prob_mean": out.prob_mean,
            "weights_vram_mib": out.weights_vram_mib,
            "engine_peak_vram_mib": out.engine_peak_vram_mib,
            "device_used_mib": ((total_b - free_b) as f64) / (1024.0 * 1024.0),
        });
        let line = rec.to_string();
        if let Some(ref mut f) = out_file {
            writeln!(f, "{line}").map_err(|e| e.to_string())?;
        }
        println!("{line}");
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        eprintln!("{}", usage());
        return Ok(());
    }

    if args[0] == "pack-self" {
        if args.len() != 4 {
            return Err(format!("expected 3 arguments for pack-self\n{}", usage()));
        }
        return pack_self(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3]));
    }

    if args[0] == "score-batch" {
        return run_batch(&args[1..]);
    }

    if args[0] != "score" {
        return Err(format!("unknown subcommand {:?}\n{}", args[0], usage()));
    }

    let mut weights_path: Option<PathBuf> = None;
    let mut repeats: usize = 1;
    let mut warmup = false;
    let mut dump_ckpt: Option<PathBuf> = None;
    let mut dump_feat: Option<PathBuf> = None;
    let mut output_json: Option<PathBuf> = None;
    let mut receptor_pdb: Option<PathBuf> = None;
    let mut ligand_sdf: Option<PathBuf> = None;
    let mut msa_specs: Vec<String> = Vec::new();
    let mut case_id_override: Option<String> = None;
    let mut fcfg = FeaturizeConfig::default();
    let mut cases: Vec<PathBuf> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights_path = Some(PathBuf::from(args.get(i).ok_or("missing --weights value")?));
            }
            "--receptor" => {
                i += 1;
                receptor_pdb = Some(PathBuf::from(args.get(i).ok_or("missing --receptor path")?));
            }
            "--ligand" => {
                i += 1;
                ligand_sdf = Some(PathBuf::from(args.get(i).ok_or("missing --ligand path")?));
            }
            "--msa" => {
                i += 1;
                msa_specs.push(args.get(i).ok_or("missing --msa path")?.clone());
            }
            "--case-id" => {
                i += 1;
                case_id_override = Some(args.get(i).ok_or("missing --case-id")?.clone());
            }
            "--max-msa-seqs" => {
                i += 1;
                fcfg.max_msa_seqs = args
                    .get(i)
                    .ok_or("missing --max-msa-seqs")?
                    .parse()
                    .map_err(|_| "invalid --max-msa-seqs")?;
            }
            "--seed" => {
                i += 1;
                fcfg.seed = args
                    .get(i)
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--no-augment" => fcfg.no_augment = true,
            "--ignore-hetatm" => fcfg.ignore_hetatm = true,
            "--repeats" => {
                i += 1;
                repeats = args
                    .get(i)
                    .ok_or("missing --repeats value")?
                    .parse()
                    .map_err(|_| "invalid --repeats")?;
            }
            "--warmup" => warmup = true,
            "--output" => {
                i += 1;
                output_json = Some(PathBuf::from(args.get(i).ok_or("missing --output path")?));
            }
            "--dump-checkpoints" => {
                i += 1;
                dump_ckpt = Some(PathBuf::from(args.get(i).ok_or("missing --dump-checkpoints dir")?));
            }
            "--dump-featurized" => {
                i += 1;
                dump_feat = Some(PathBuf::from(args.get(i).ok_or("missing --dump-featurized dir")?));
            }
            flag if flag.starts_with('-') => return Err(format!("unknown flag {flag}")),
            path => cases.push(PathBuf::from(path)),
        }
        i += 1;
    }

    let raw_mode = receptor_pdb.is_some() || ligand_sdf.is_some();
    if raw_mode && (receptor_pdb.is_none() || ligand_sdf.is_none()) {
        return Err("both --receptor <rec.pdb> and --ligand <lig.sdf> are required in raw mode".into());
    }
    if !raw_mode && cases.is_empty() {
        return Err(format!("expected either --receptor/--ligand or <case_dir>\n{}", usage()));
    }

    // If only dumping featurized tensors without needing GPU (optional fast path when weights not packed):
    if raw_mode && dump_feat.is_some() && repeats == 0 {
        let rec = receptor_pdb.as_ref().unwrap();
        let lig = ligand_sdf.as_ref().unwrap();
        let t_f = Instant::now();
        let inp = featurize_from_files(rec, lig, &msa_specs, &fcfg)?;
        let feat_ms = t_f.elapsed().as_secs_f64() * 1000.0;
        dump_featurized_case(dump_feat.as_ref().unwrap(), &inp)?;
        println!(
            "{}",
            serde_json::json!({
                "dumped": dump_feat.as_ref().unwrap().display().to_string(),
                "n_atoms": inp.n_atoms,
                "n_tokens": inp.n_tokens,
                "n_msa": inp.n_msa,
                "featurize_ms": feat_ms,
            })
        );
        return Ok(());
    }

    let t_load = Instant::now();
    let (store, payload_bytes) = KaffStore::load_from_path_or_self(weights_path.as_deref())?;
    let unpack_s = t_load.elapsed().as_secs_f64();

    let t_gpu = Instant::now();
    let engine = Boltz2GpuEngine::load(EMBEDDED_PTX, &store)?;
    let gpu_upload_s = t_gpu.elapsed().as_secs_f64();
    let cold_ready_s = t_load.elapsed().as_secs_f64();
    drop(store);

    if raw_mode {
        let rec = receptor_pdb.as_ref().unwrap();
        let lig = ligand_sdf.as_ref().unwrap();
        let case_name = case_id_override.unwrap_or_else(|| {
            lig.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("raw_case")
                .to_string()
        });

        let t_feat = Instant::now();
        let inputs = featurize_from_files(rec, lig, &msa_specs, &fcfg)?;
        let feat_s = t_feat.elapsed().as_secs_f64();

        if let Some(ref df_dir) = dump_feat {
            dump_featurized_case(df_dir, &inputs)?;
        }

        if warmup {
            let _ = engine.score_case(&inputs, None)?;
        }

        for rep in 0..repeats {
            let out = engine.score_case(&inputs, None)?;
            let (free_b, total_b) = engine.ctx.mem_info()?;
            let jval = serde_json::json!({
                "case": case_name,
                "repeat": rep + 1,
                "device": engine.ctx.device_name,
                "n_atoms": inputs.n_atoms,
                "n_tokens": inputs.n_tokens,
                "n_msa": inputs.n_msa,
                "payload_mb": (payload_bytes as f64) / 1e6,
                "cold_unpack_s": unpack_s,
                "gpu_upload_s": gpu_upload_s,
                "cold_ready_s": cold_ready_s,
                "featurize_ms": feat_s * 1000.0,
                "init_stage_s": out.init_s,
                "trunk_plus_heads_s": out.forward_s,
                "warm_total_s": out.total_s,
                "warm_end_to_end_s": feat_s + out.total_s,
                "head1": out.head1,
                "head2": out.head2,
                "affinity_pred_value": out.affinity_pred_value,
                "ranking_score": out.ranking_score,
                "prob1": out.prob1,
                "prob2": out.prob2,
                "prob_mean": out.prob_mean,
                "weights_vram_mib": out.weights_vram_mib,
                "engine_peak_vram_mib": out.engine_peak_vram_mib,
                "device_used_mib": ((total_b - free_b) as f64) / (1024.0 * 1024.0),
            });
            if let Some(ref op) = output_json {
                fs::write(op, serde_json::to_vec_pretty(&jval).unwrap()).map_err(|e| e.to_string())?;
            }
            println!("{jval}");
        }
        return Ok(());
    }

    for case_dir in &cases {
        let case_name = case_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("case")
            .to_string();
        let inputs = CaseInputs::load(case_dir)?;

        if warmup {
            let _ = engine.score_case(&inputs, None)?;
        }

        for rep in 0..repeats {
            let mut dbg = if rep == 0 && dump_ckpt.is_some() {
                Some(DebugCheckpoints::default())
            } else {
                None
            };
            let out = engine.score_case(&inputs, dbg.as_mut())?;
            if let (Some(dir), Some(d)) = (&dump_ckpt, dbg) {
                fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                let write_bin = |name: &str, v: &[f32]| -> Result<(), String> {
                    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
                    fs::write(dir.join(format!("{name}.bin")), b).map_err(|e| e.to_string())
                };
                write_bin("s_inputs", &d.s_inputs)?;
                write_bin("s_inputs_aff", &d.s_inputs_aff)?;
                write_bin("s_init", &d.s_init)?;
                write_bin("z_init", &d.z_init)?;
                write_bin("z_after_msa0", &d.z_after_msa0)?;
                write_bin("s_after_pf0_layer0", &d.s_after_pf0_layer0)?;
                write_bin("z_after_pf0_layer0", &d.z_after_pf0_layer0)?;
            }

            let (free_b, total_b) = engine.ctx.mem_info()?;
            println!(
                "{}",
                serde_json::json!({
                    "case": case_name,
                    "repeat": rep + 1,
                    "device": engine.ctx.device_name,
                    "n_atoms": inputs.n_atoms,
                    "n_tokens": inputs.n_tokens,
                    "n_msa": inputs.n_msa,
                    "payload_mb": (payload_bytes as f64) / 1e6,
                    "cold_unpack_s": unpack_s,
                    "gpu_upload_s": gpu_upload_s,
                    "cold_ready_s": cold_ready_s,
                    "init_stage_s": out.init_s,
                    "trunk_plus_heads_s": out.forward_s,
                    "warm_total_s": out.total_s,
                    "head1": out.head1,
                    "head2": out.head2,
                    "affinity_pred_value": out.affinity_pred_value,
                    "ranking_score": out.ranking_score,
                    "prob1": out.prob1,
                    "prob2": out.prob2,
                    "prob_mean": out.prob_mean,
                    "weights_vram_mib": out.weights_vram_mib,
                    "engine_peak_vram_mib": out.engine_peak_vram_mib,
                    "device_used_mib": ((total_b - free_b) as f64) / (1024.0 * 1024.0),
                })
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

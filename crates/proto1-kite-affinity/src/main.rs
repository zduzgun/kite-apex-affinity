//! Prototype 1 (`kite-affinity`): Universal Standalone Fixed-Pose Affinity Rescorer
//! Connects to ANY external molecular docking tool (`SDF`, `PDBQT`, `MOL2`, `PDB`, or `--docker` CLI).

use kite_affinity_core::{
    bundle, compute_hybrid_consensus,
    docker_bridge::{run_external_docker, DockerRunSpec},
    featurizer::FeaturizeConfig,
    kaff::KaffStore,
    AffinityScorerSession, PoseAffinityResult,
};
use serde::Deserialize;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn usage() -> &'static str {
    "kite-affinity (Prototype 1) — Universal Python-Free Pure-Rust/PTX Boltz-2 Fixed-Pose Rescorer
Connects to any docking engine: AutoDock Vina / QVina2 / Smina (PDBQT), GNINA / DiffDock / Matcha /
Glide / KITE (multi-pose SDF), PLANTS / GOLD / DOCK6 (MOL2), or complex/ligand PDB files.

Commands:
  1) Universal multi-format pose rescoring (`SDF` | `PDBQT` | `MOL2` | `PDB`):
     kite-affinity score --receptor <rec.pdb> --poses <poses.sdf|.pdbqt|.mol2|.pdb>
                         [--ligand-ref <template.sdf|.mol2>] [--ligand-resname <RES>]
                         [--top-k <1|N|all>] [--msa <[CHAIN:]aln.a3m[.gz]> ...]
                         [--auto-msa] [--msa-cache <dir>]
                         [--case-id <id>] [--seed 20261201] [--ignore-hetatm] [--no-augment]
                         [--weights <bundle.kaff|.kaff2>]
                         [--output <results.json>] [--output-csv <results.csv>]

  2) Run an external docking CLI and immediately rescore its poses in one command:
     kite-affinity run-docker --docker <vina|qvina2|smina|gnina|kite|\"cmd ... {out}\">
                              [--docker-bin <path>] [--docker-receptor <rec.pdbqt|.pdb>]
                              [--docker-ligand <lig.pdbqt|.sdf>] [--box <config.txt|box.json>]
                              [--docker-arg <arg> ...] [--save-poses <poses.pdbqt|.sdf>]
                              --receptor <rec.pdb> [--ligand-ref <lig.sdf>]
                              [--top-k <5|all>] [--msa <aln.a3m> | --auto-msa]
                              [--weights <bundle.kaff|.kaff2>] [--output <results.json>] [--output-csv <results.csv>]

  3) Warm single-GPU batch rescoring across mixed-format docking outputs:
     kite-affinity score-batch <manifest.json> [--weights <bundle.kaff|.kaff2>]
                               [--seed 20261201] [--ignore-hetatm] [--auto-msa]
                               [--output-jsonl <out.jsonl>]

  4) Check CUDA driver, cuBLAS 12, and embedded/external weights:
     kite-affinity doctor [--weights <bundle.kaff|.kaff2>]

  5) Pack standalone single-file executable (default Q8_G32 ~238 MB):
     kite-affinity pack-self <base_binary> <weights.kaff|.kaff2> <output_binary>
"
}

#[derive(Deserialize)]
struct UniversalBatchJob {
    case: String,
    receptor: String,
    #[serde(alias = "poses")]
    ligand: String,
    #[serde(default)]
    ligand_ref: Option<String>,
    #[serde(default)]
    ligand_resname: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    msa: Vec<String>,
}

fn parse_top_k(val: &str) -> Result<Option<usize>, String> {
    if val.eq_ignore_ascii_case("all") {
        return Ok(None);
    }
    let k: usize = val
        .parse()
        .map_err(|_| format!("invalid --top-k '{val}' (expected positive integer or 'all')"))?;
    if k == 0 {
        return Err("--top-k must be >= 1".into());
    }
    Ok(Some(k))
}

fn write_csv_results(path: &Path, rows: &[PoseAffinityResult]) -> Result<(), String> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
    }
    let mut f = fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    writeln!(
        f,
        "case_id,affinity_rank,input_pose_rank,rmsd_to_anchor_A,format,topology_source,pose_title,native_docker_tag,native_docker_score,s_rank,y_hat_log10_uM,p_bind,head1,head2,prob1,prob2,n_tokens,n_msa,msa_source,featurize_ms,gpu_s"
    )
    .map_err(|e| e.to_string())?;

    let mut ordered: Vec<&PoseAffinityResult> = rows.iter().collect();
    ordered.sort_by_key(|r| r.affinity_rank);
    for r in ordered {
        let nat_tag = r.pose_meta.native_score_tag.as_deref().unwrap_or("");
        let nat_val = r
            .pose_meta
            .native_docker_score
            .map(|v| format!("{v:.4}"))
            .unwrap_or_default();
        let clean_title = r.pose_meta.title.replace(',', ";");
        writeln!(
            f,
            "{},{},{},{:.3},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{:.2},{:.4}",
            r.case_id,
            r.affinity_rank,
            r.pose_rank_input,
            r.rmsd_to_anchor_a,
            r.pose_meta.format,
            r.pose_meta.topology_source,
            clean_title,
            nat_tag,
            nat_val,
            r.ranking_score,
            r.affinity_pred_value,
            r.binder_probability,
            r.head1,
            r.head2,
            r.prob1,
            r.prob2,
            r.n_tokens,
            r.n_msa,
            r.msa_source,
            r.featurize_ms,
            r.gpu_s
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn cmd_doctor(args: &[String]) -> Result<(), String> {
    let mut weights: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights = Some(PathBuf::from(args.get(i).ok_or("missing --weights")?));
            }
            other => return Err(format!("unknown doctor flag '{other}'")),
        }
        i += 1;
    }
    let sess = AffinityScorerSession::load(weights.as_deref())?;
    let (free_b, total_b) = sess.engine.ctx.mem_info()?;
    let rep = serde_json::json!({
        "status": "ok",
        "prototype": "proto1-kite-affinity",
        "device": sess.engine.ctx.device_name,
        "payload_mb": (sess.payload_bytes as f64) / 1e6,
        "cold_ready_s": sess.cold_ready_s,
        "vram_used_mib": ((total_b - free_b) as f64) / (1024.0 * 1024.0),
        "vram_total_mib": (total_b as f64) / (1024.0 * 1024.0),
        "supported_pose_formats": ["SDF (V2000/V3000 multi-pose)", "PDBQT (Vina/QVina2/Smina/AD4)", "MOL2 (PLANTS/GOLD/DOCK6)", "PDB (ligand/complex)"],
        "msa_modes": ["--msa <[CHAIN:]aln.a3m[.gz]>", "query-only single-sequence fallback", "--auto-msa (ColabFold MMseqs2 API)"],
    });
    println!("{}", serde_json::to_string_pretty(&rep).unwrap());
    Ok(())
}

fn cmd_score(args: &[String]) -> Result<(), String> {
    let mut receptor: Option<PathBuf> = None;
    let mut poses: Option<PathBuf> = None;
    let mut ligand_ref: Option<PathBuf> = None;
    let mut ligand_resname: Option<String> = None;
    let mut top_k: Option<usize> = Some(1); // default Top-1 (compatible with `score --ligand`), use `--top-k all` or `--top-k N` for multi-pose
    let mut msas: Vec<String> = Vec::new();
    let mut auto_msa = false;
    let mut msa_cache: Option<PathBuf> = None;
    let mut case_id: Option<String> = None;
    let mut weights: Option<PathBuf> = None;
    let mut output_json: Option<PathBuf> = None;
    let mut output_csv: Option<PathBuf> = None;
    let mut fcfg = FeaturizeConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--receptor" => {
                i += 1;
                receptor = Some(PathBuf::from(args.get(i).ok_or("missing --receptor")?));
            }
            "--poses" | "--ligand" => {
                i += 1;
                poses = Some(PathBuf::from(args.get(i).ok_or("missing --poses/--ligand")?));
            }
            "--ligand-ref" => {
                i += 1;
                ligand_ref = Some(PathBuf::from(args.get(i).ok_or("missing --ligand-ref")?));
            }
            "--ligand-resname" => {
                i += 1;
                ligand_resname = Some(args.get(i).ok_or("missing --ligand-resname")?.clone());
            }
            "--top-k" => {
                i += 1;
                top_k = parse_top_k(args.get(i).ok_or("missing --top-k")?)?;
            }
            "--msa" => {
                i += 1;
                msas.push(args.get(i).ok_or("missing --msa")?.clone());
            }
            "--auto-msa" => auto_msa = true,
            "--msa-cache" => {
                i += 1;
                msa_cache = Some(PathBuf::from(args.get(i).ok_or("missing --msa-cache")?));
            }
            "--case-id" => {
                i += 1;
                case_id = Some(args.get(i).ok_or("missing --case-id")?.clone());
            }
            "--weights" => {
                i += 1;
                weights = Some(PathBuf::from(args.get(i).ok_or("missing --weights")?));
            }
            "--seed" => {
                i += 1;
                fcfg.seed = args
                    .get(i)
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--max-msa-seqs" => {
                i += 1;
                fcfg.max_msa_seqs = args
                    .get(i)
                    .ok_or("missing --max-msa-seqs")?
                    .parse()
                    .map_err(|_| "invalid --max-msa-seqs")?;
            }
            "--no-augment" => fcfg.no_augment = true,
            "--ignore-hetatm" => fcfg.ignore_hetatm = true,
            "--output" => {
                i += 1;
                output_json = Some(PathBuf::from(args.get(i).ok_or("missing --output")?));
            }
            "--output-csv" => {
                i += 1;
                output_csv = Some(PathBuf::from(args.get(i).ok_or("missing --output-csv")?));
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let rec_p = receptor.ok_or("missing --receptor <rec.pdb>")?;
    let pos_p = poses.ok_or("missing --poses <poses.sdf|.pdbqt|.mol2|.pdb>")?;
    let cid = case_id.unwrap_or_else(|| {
        pos_p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("case")
            .to_string()
    });

    let sess = AffinityScorerSession::load(weights.as_deref())?;
    let results = sess.score_universal_file(
        &cid,
        &rec_p,
        &pos_p,
        ligand_ref.as_deref(),
        ligand_resname.as_deref(),
        top_k,
        &msas,
        auto_msa,
        msa_cache.as_deref(),
        &fcfg,
    )?;

    let best = results
        .iter()
        .find(|r| r.affinity_rank == 1)
        .unwrap_or(&results[0]);
    let hybrid = compute_hybrid_consensus(&results, None);
    let (free_b, total_b) = sess.engine.ctx.mem_info()?;

    let summary = serde_json::json!({
        "case_id": cid,
        "device": sess.engine.ctx.device_name,
        "n_poses_scored": results.len(),
        "best_pose_input_rank": best.pose_rank_input,
        "best_ranking_score": best.ranking_score,
        "best_affinity_pred_value": best.affinity_pred_value,
        "best_binder_probability": best.binder_probability,
        "hybrid_s_rank": hybrid.hybrid_s_rank,
        "hybrid_pk": hybrid.hybrid_pk,
        "hybrid_consensus": hybrid,
        "msa_source": best.msa_source,
        "cold_ready_s": sess.cold_ready_s,
        "vram_used_mib": ((total_b - free_b) as f64) / (1024.0 * 1024.0),
        "poses": results,
    });

    let pretty = serde_json::to_string_pretty(&summary).unwrap();
    if let Some(op) = output_json {
        if let Some(p) = op.parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
        }
        fs::write(&op, &pretty).map_err(|e| format!("write {}: {e}", op.display()))?;
    }
    if let Some(cp) = output_csv {
        write_csv_results(&cp, &results)?;
    }
    println!("{pretty}");
    Ok(())
}

fn cmd_run_docker(args: &[String]) -> Result<(), String> {
    let mut driver: Option<String> = None;
    let mut docker_bin: Option<PathBuf> = None;
    let mut docker_rec: Option<PathBuf> = None;
    let mut docker_lig: Option<PathBuf> = None;
    let mut box_path: Option<PathBuf> = None;
    let mut docker_args: Vec<String> = Vec::new();
    let mut save_poses: Option<PathBuf> = None;

    let mut receptor: Option<PathBuf> = None;
    let mut ligand_ref: Option<PathBuf> = None;
    let mut top_k: Option<usize> = Some(5); // rescore Top-5 docked poses by default!
    let mut msas: Vec<String> = Vec::new();
    let mut auto_msa = false;
    let mut msa_cache: Option<PathBuf> = None;
    let mut case_id: Option<String> = None;
    let mut weights: Option<PathBuf> = None;
    let mut output_json: Option<PathBuf> = None;
    let mut output_csv: Option<PathBuf> = None;
    let mut fcfg = FeaturizeConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--docker" => {
                i += 1;
                driver = Some(args.get(i).ok_or("missing --docker")?.clone());
            }
            "--docker-bin" => {
                i += 1;
                docker_bin = Some(PathBuf::from(args.get(i).ok_or("missing --docker-bin")?));
            }
            "--docker-receptor" => {
                i += 1;
                docker_rec = Some(PathBuf::from(args.get(i).ok_or("missing --docker-receptor")?));
            }
            "--docker-ligand" => {
                i += 1;
                docker_lig = Some(PathBuf::from(args.get(i).ok_or("missing --docker-ligand")?));
            }
            "--box" => {
                i += 1;
                box_path = Some(PathBuf::from(args.get(i).ok_or("missing --box")?));
            }
            "--docker-arg" => {
                i += 1;
                docker_args.push(args.get(i).ok_or("missing --docker-arg")?.clone());
            }
            "--save-poses" => {
                i += 1;
                save_poses = Some(PathBuf::from(args.get(i).ok_or("missing --save-poses")?));
            }
            "--receptor" => {
                i += 1;
                receptor = Some(PathBuf::from(args.get(i).ok_or("missing --receptor")?));
            }
            "--ligand-ref" => {
                i += 1;
                ligand_ref = Some(PathBuf::from(args.get(i).ok_or("missing --ligand-ref")?));
            }
            "--top-k" => {
                i += 1;
                top_k = parse_top_k(args.get(i).ok_or("missing --top-k")?)?;
            }
            "--msa" => {
                i += 1;
                msas.push(args.get(i).ok_or("missing --msa")?.clone());
            }
            "--auto-msa" => auto_msa = true,
            "--msa-cache" => {
                i += 1;
                msa_cache = Some(PathBuf::from(args.get(i).ok_or("missing --msa-cache")?));
            }
            "--case-id" => {
                i += 1;
                case_id = Some(args.get(i).ok_or("missing --case-id")?.clone());
            }
            "--weights" => {
                i += 1;
                weights = Some(PathBuf::from(args.get(i).ok_or("missing --weights")?));
            }
            "--seed" => {
                i += 1;
                fcfg.seed = args
                    .get(i)
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--ignore-hetatm" => fcfg.ignore_hetatm = true,
            "--no-augment" => fcfg.no_augment = true,
            "--output" => {
                i += 1;
                output_json = Some(PathBuf::from(args.get(i).ok_or("missing --output")?));
            }
            "--output-csv" => {
                i += 1;
                output_csv = Some(PathBuf::from(args.get(i).ok_or("missing --output-csv")?));
            }
            other => return Err(format!("unknown run-docker flag '{other}'")),
        }
        i += 1;
    }

    let drv = driver.ok_or("missing --docker <preset_or_cmd_template>")?;
    let rec_pdb = receptor.ok_or("missing --receptor <rec.pdb>")?;
    let d_rec = docker_rec.clone().unwrap_or_else(|| rec_pdb.clone());
    let d_lig = docker_lig
        .clone()
        .or_else(|| ligand_ref.clone())
        .ok_or("provide --docker-ligand <file> or --ligand-ref <lig.sdf>")?;

    let outcome = run_external_docker(&DockerRunSpec {
        driver_or_template: &drv,
        docker_bin: docker_bin.as_deref(),
        receptor_for_docker: &d_rec,
        ligand_for_docker: &d_lig,
        pocket_box: box_path.as_deref(),
        extra_args: &docker_args,
        out_poses_path: save_poses.as_deref(),
    })?;

    let cid = case_id.unwrap_or_else(|| {
        d_lig
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("docker_case")
            .to_string()
    });

    let sess = AffinityScorerSession::load(weights.as_deref())?;
    let results = sess.score_universal_file(
        &cid,
        &rec_pdb,
        &outcome.poses_path,
        ligand_ref.as_deref(),
        None,
        top_k,
        &msas,
        auto_msa,
        msa_cache.as_deref(),
        &fcfg,
    )?;

    let best = results
        .iter()
        .find(|r| r.affinity_rank == 1)
        .unwrap_or(&results[0]);
    let hybrid = compute_hybrid_consensus(&results, None);
    let summary = serde_json::json!({
        "case_id": cid,
        "docker_command": outcome.command_line,
        "docker_elapsed_s": outcome.elapsed_s,
        "poses_file": outcome.poses_path.display().to_string(),
        "device": sess.engine.ctx.device_name,
        "n_poses_scored": results.len(),
        "best_pose_input_rank": best.pose_rank_input,
        "best_ranking_score": best.ranking_score,
        "best_affinity_pred_value": best.affinity_pred_value,
        "best_binder_probability": best.binder_probability,
        "hybrid_s_rank": hybrid.hybrid_s_rank,
        "hybrid_pk": hybrid.hybrid_pk,
        "hybrid_consensus": hybrid,
        "poses": results,
    });

    let pretty = serde_json::to_string_pretty(&summary).unwrap();
    if let Some(op) = output_json {
        if let Some(p) = op.parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
        }
        fs::write(&op, &pretty).map_err(|e| e.to_string())?;
    }
    if let Some(cp) = output_csv {
        write_csv_results(&cp, &results)?;
    }
    println!("{pretty}");
    Ok(())
}

fn cmd_batch(args: &[String]) -> Result<(), String> {
    let mut manifest: Option<PathBuf> = None;
    let mut weights: Option<PathBuf> = None;
    let mut out_jsonl: Option<PathBuf> = None;
    let mut auto_msa = false;
    let mut msa_cache: Option<PathBuf> = None;
    let mut fcfg = FeaturizeConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights = Some(PathBuf::from(args.get(i).ok_or("missing --weights")?));
            }
            "--output-jsonl" => {
                i += 1;
                out_jsonl = Some(PathBuf::from(args.get(i).ok_or("missing --output-jsonl")?));
            }
            "--seed" => {
                i += 1;
                fcfg.seed = args
                    .get(i)
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--ignore-hetatm" => fcfg.ignore_hetatm = true,
            "--no-augment" => fcfg.no_augment = true,
            "--auto-msa" => auto_msa = true,
            "--msa-cache" => {
                i += 1;
                msa_cache = Some(PathBuf::from(args.get(i).ok_or("missing --msa-cache")?));
            }
            flag if flag.starts_with('-') => return Err(format!("unknown batch flag '{flag}'")),
            pos => {
                if manifest.is_some() {
                    return Err("expected single <manifest.json>".into());
                }
                manifest = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let mp = manifest.ok_or("missing <manifest.json>")?;
    let jobs: Vec<UniversalBatchJob> =
        serde_json::from_slice(&fs::read(&mp).map_err(|e| format!("read {}: {e}", mp.display()))?)
            .map_err(|e| format!("parse {}: {e}", mp.display()))?;
    if jobs.is_empty() {
        return Err("batch manifest is empty".into());
    }

    let sess = AffinityScorerSession::load(weights.as_deref())?;
    let mut writer = if let Some(ref op) = out_jsonl {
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
        let res = sess.score_universal_file(
            &job.case,
            Path::new(&job.receptor),
            Path::new(&job.ligand),
            job.ligand_ref.as_deref().map(Path::new),
            job.ligand_resname.as_deref(),
            Some(job.top_k.unwrap_or(1)),
            &job.msa,
            auto_msa,
            msa_cache.as_deref(),
            &fcfg,
        )?;
        let best = res.iter().find(|r| r.affinity_rank == 1).unwrap_or(&res[0]);
        let hybrid = compute_hybrid_consensus(&res, None);
        let line = serde_json::to_string(&serde_json::json!({
            "case": job.case,
            "n_poses_scored": res.len(),
            "best_pose_input_rank": best.pose_rank_input,
            "ranking_score": best.ranking_score,
            "affinity_pred_value": best.affinity_pred_value,
            "binder_probability": best.binder_probability,
            "hybrid_s_rank": hybrid.hybrid_s_rank,
            "hybrid_pk": hybrid.hybrid_pk,
            "hybrid_consensus": hybrid,
            "format": best.pose_meta.format,
            "topology_source": best.pose_meta.topology_source,
            "msa_source": best.msa_source,
            "poses": res,
        }))
        .unwrap();
        println!("{line}");
        if let Some(ref mut w) = writer {
            writeln!(w, "{line}").map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn cmd_pack_self(args: &[String]) -> Result<(), String> {
    if args.len() != 3 {
        return Err(
            "usage: kite-affinity pack-self <base_binary> <weights.kaff|.kaff2> <output_binary>"
                .into(),
        );
    }
    let base = Path::new(&args[0]);
    let wpath = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    let wbytes = fs::read(wpath).map_err(|e| format!("read {}: {e}", wpath.display()))?;
    // Sanity-verify KAFF header before packing
    let _ = KaffStore::from_bytes(wbytes.clone())?;
    let rep = bundle::pack_multi_sections(base, &[("KAFF", wbytes)], out)?;
    println!("{}", serde_json::to_string_pretty(&rep).unwrap());
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let res = match args[0].as_str() {
        "score" | "rescore" => cmd_score(&args[1..]),
        "run-docker" => cmd_run_docker(&args[1..]),
        "score-batch" => cmd_batch(&args[1..]),
        "doctor" => cmd_doctor(&args[1..]),
        "pack-self" => cmd_pack_self(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'\n\n{}", usage())),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("kite-affinity error: {e}");
            ExitCode::FAILURE
        }
    }
}

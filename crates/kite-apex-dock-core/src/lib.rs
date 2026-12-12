#![recursion_limit = "256"]
#[cfg(feature = "embedded-cnn")]
mod batch;
#[cfg(feature = "embedded-cnn")]
mod calibration;
#[cfg(feature = "embedded-cnn")]
mod citations;
#[cfg(feature = "embedded-cnn")]
mod cnn;
#[cfg(feature = "embedded-cnn")]
mod complex;
#[cfg(feature = "cuda-cnn")]
mod cuda;
#[cfg(feature = "embedded-cnn")]
pub mod dock;
#[cfg(feature = "embedded-cnn")]
mod doctor;
#[cfg(feature = "embedded-cnn")]
mod ga_symmetry;
#[cfg(feature = "embedded-cnn")]
mod gnina_original;
mod parity;
#[cfg(feature = "embedded-cnn")]
mod pocket;
pub mod profile;
#[cfg(feature = "embedded-cnn")]
mod progress;
#[cfg(feature = "embedded-cnn")]
mod raw;
#[cfg(any(feature = "embedded-cnn", test))]
mod resources;
#[cfg(feature = "embedded-cnn")]
mod score_layout;
mod splash;

pub use dock::{ExtraEngineOutput, ExtraGeneratedPose, ExtraGeneratorFn};
use kite3_search::engine::KITE3Engine;
use kite3_search::io::write_poses_to_sdf_with_affinity;
use kite_affinity_core::{
    bundle, compute_gated_hybrid_consensus, compute_hybrid_consensus, featurizer::FeaturizeConfig,
    kaff::KaffStore, AffinityMode, AffinityScorerSession, PoseAffinityResult,
};
use std::ffi::{OsStr, OsString};
use std::io::{self, IsTerminal, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};

pub struct UnifiedCliConfig<'a> {
    pub bin_name: &'static str,
    pub product_title: &'static str,
    pub allow_apex_plus: bool,
    pub extra_generator: Option<ExtraGeneratorFn<'a>>,
}

fn parse_top_k_str(val: &str) -> Result<Option<usize>, String> {
    if val.eq_ignore_ascii_case("all") {
        return Ok(None);
    }
    let k: usize = val
        .parse()
        .map_err(|_| format!("invalid top-k '{val}'; expected positive integer or 'all'"))?;
    if k == 0 {
        return Err("top-k must be >= 1".into());
    }
    Ok(Some(k))
}

fn write_affinity_csv(path: &Path, rows: &[PoseAffinityResult]) -> Result<(), String> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
    }
    let mut f = fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    writeln!(
        f,
        "case_id,boltz2_affinity_rank,input_pose_rank,rmsd_to_anchor_A,pose_title,cnn_score,s_rank,y_hat_log10_uM,p_bind,head1,head2,prob1,prob2,n_tokens,n_msa,msa_source,featurize_ms,gpu_s"
    )
    .map_err(|e| e.to_string())?;
    let mut ordered: Vec<&PoseAffinityResult> = rows.iter().collect();
    ordered.sort_by_key(|r| r.affinity_rank);
    for r in ordered {
        let cnn_val = r
            .pose_meta
            .native_docker_score
            .map(|v| format!("{v:.6}"))
            .unwrap_or_default();
        let clean_title = r.pose_meta.title.replace(',', ";");
        writeln!(
            f,
            "{},{},{},{:.3},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{:.2},{:.4}",
            r.case_id,
            r.affinity_rank,
            r.pose_rank_input,
            r.rmsd_to_anchor_a,
            clean_title,
            cnn_val,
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

#[derive(Default)]
struct DockAffinityOpts {
    enabled: bool,
    mode: AffinityMode,
    top_k: Option<usize>,
    top_k_explicit: bool,
    msas: Vec<String>,
    auto_msa: bool,
    msa_cache: Option<PathBuf>,
    weights: Option<PathBuf>,
    fcfg: FeaturizeConfig,
}

fn split_dock_and_affinity_args(
    raw_args: &[OsString],
    force_affinity: bool,
) -> Result<(Vec<OsString>, DockAffinityOpts), String> {
    let mut dock_args = Vec::with_capacity(raw_args.len());
    let mut aff = DockAffinityOpts {
        enabled: force_affinity,
        mode: AffinityMode::Hybrid,
        top_k: Some(3),
        top_k_explicit: false,
        fcfg: FeaturizeConfig::default(),
        ..DockAffinityOpts::default()
    };
    let mut i = 0;
    while i < raw_args.len() {
        let s = raw_args[i].to_str();
        match s {
            Some("--affinity" | "--affinity-hybrid") => {
                aff.enabled = true;
            }
            Some("--affinity-standard") => {
                aff.enabled = true;
                aff.mode = AffinityMode::Standard;
                if !aff.top_k_explicit {
                    aff.top_k = Some(1);
                }
            }
            Some("--affinity-mode") => {
                aff.enabled = true;
                i += 1;
                let v = raw_args
                    .get(i)
                    .and_then(|x| x.to_str())
                    .ok_or("missing value for --affinity-mode")?;
                aff.mode = AffinityMode::parse(v)?;
                if !aff.top_k_explicit {
                    aff.top_k = match aff.mode {
                        AffinityMode::Hybrid => Some(3),
                        AffinityMode::Standard => Some(1),
                    };
                }
            }
            Some("--affinity-top-k") => {
                aff.enabled = true;
                aff.top_k_explicit = true;
                i += 1;
                let v = raw_args
                    .get(i)
                    .and_then(|x| x.to_str())
                    .ok_or("missing value for --affinity-top-k")?;
                aff.top_k = parse_top_k_str(v)?;
            }
            Some("--msa") => {
                aff.enabled = true;
                i += 1;
                let v = raw_args
                    .get(i)
                    .and_then(|x| x.to_str())
                    .ok_or("missing path for --msa")?;
                aff.msas.push(v.to_string());
            }
            Some("--auto-msa") => {
                aff.enabled = true;
                aff.auto_msa = true;
            }
            Some("--msa-cache") => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or("missing directory for --msa-cache")?;
                aff.msa_cache = Some(PathBuf::from(v));
            }
            Some("--weights") => {
                i += 1;
                let v = raw_args.get(i).ok_or("missing path for --weights")?;
                aff.weights = Some(PathBuf::from(v));
            }
            Some("--affinity-seed") => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .and_then(|x| x.to_str())
                    .ok_or("missing integer for --affinity-seed")?;
                aff.fcfg.seed = v.parse().map_err(|_| "invalid --affinity-seed")?;
            }
            Some("--ignore-hetatm") => {
                aff.fcfg.ignore_hetatm = true;
            }
            Some("--no-augment") => {
                aff.fcfg.no_augment = true;
            }
            _ => {
                dock_args.push(raw_args[i].clone());
            }
        }
        i += 1;
    }
    Ok((dock_args, aff))
}

fn score_dock_output_with_session(
    sess: &AffinityScorerSession,
    receptor: &Path,
    ligand_ref: &Path,
    output_dir: &Path,
    aff: &DockAffinityOpts,
) -> Result<serde_json::Value, String> {
    let poses_file = if aff.mode == AffinityMode::Hybrid
        && output_dir.join("hybrid_candidates.sdf").is_file()
    {
        output_dir.join("hybrid_candidates.sdf")
    } else {
        output_dir.join("poses.sdf")
    };
    if !poses_file.is_file() {
        return Err(format!(
            "docking finished but {} was not found for Boltz-2 Affinity scoring",
            poses_file.display()
        ));
    }
    let case_id = output_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dock_case");

    let run_json_path = output_dir.join("run.json");
    let run_json_val: Option<serde_json::Value> = fs::read(&run_json_path)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    let cnn_top1_pk_prior: Option<f32> = run_json_val
        .as_ref()
        .and_then(|v| v.get("top1_cnn_affinity_pk")?.as_f64())
        .map(|v| v as f32);
    let anchor_cnn_score: Option<f32> = if aff.mode == AffinityMode::Hybrid {
        run_json_val
            .as_ref()
            .and_then(|v| v.get("physical_anchor")?.get("cnn_score")?.as_f64())
            .map(|v| v as f32)
    } else {
        None
    };

    let results = sess.score_universal_file(
        case_id,
        receptor,
        &poses_file,
        Some(ligand_ref),
        None,
        aff.top_k,
        &aff.msas,
        aff.auto_msa,
        aff.msa_cache.as_deref(),
        &aff.fcfg,
    )?;

    let best = results
        .iter()
        .find(|r| r.affinity_rank == 1)
        .unwrap_or(&results[0]);
    let slot1 = results
        .iter()
        .find(|r| r.pose_rank_input == 1)
        .unwrap_or(&results[0]);
    let hybrid = compute_gated_hybrid_consensus(&results, cnn_top1_pk_prior, anchor_cnn_score);
    let (free_b, total_b) = sess.engine.ctx.mem_info()?;

    let csv_path = output_dir.join("affinity_results.csv");
    write_affinity_csv(&csv_path, &results)?;

    let summary_val = serde_json::json!({
        "status": "complete",
        "case_id": case_id,
        "affinity_mode": aff.mode.as_str(),
        "poses_source_file": poses_file.file_name().and_then(|s| s.to_str()).unwrap_or("poses.sdf"),
        "gpu_device": sess.engine.ctx.device_name,
        "payload_mb": (sess.payload_bytes as f64) / 1e6,
        "cold_ready_s": sess.cold_ready_s,
        "vram_used_mib": ((total_b - free_b) as f64) / (1024.0 * 1024.0),
        "n_poses_scored": results.len(),
        "msa_source": best.msa_source,
        "n_tokens": best.n_tokens,
        "n_msa": best.n_msa,
        "cnn_top1_pose": {
            "cnn_rank": slot1.pose_rank_input,
            "title": slot1.pose_meta.title,
            "s_rank": slot1.ranking_score,
            "y_hat_log10_uM": slot1.affinity_pred_value,
            "p_bind": slot1.binder_probability,
        },
        "best_affinity_pose": {
            "cnn_rank": best.pose_rank_input,
            "title": best.pose_meta.title,
            "rmsd_to_anchor_a": best.rmsd_to_anchor_a,
            "boltz2_affinity_rank": best.affinity_rank,
            "s_rank": best.ranking_score,
            "y_hat_log10_uM": best.affinity_pred_value,
            "p_bind": best.binder_probability,
        },
        "hybrid_s_rank": hybrid.hybrid_s_rank,
        "hybrid_boltz_pk": hybrid.hybrid_boltz_pk,
        "hybrid_pk": hybrid.hybrid_pk,
        "hybrid_consensus": hybrid,
        "poses": results,
    });

    fs::write(
        output_dir.join("affinity_summary.json"),
        serde_json::to_vec_pretty(&summary_val).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    if let Ok(raw_bytes) = fs::read(&run_json_path) {
        if let Ok(mut run_obj) = serde_json::from_slice::<serde_json::Value>(&raw_bytes) {
            run_obj["boltz2_affinity"] = summary_val.clone();
            if let Ok(updated) = serde_json::to_vec_pretty(&run_obj) {
                let _ = fs::write(&run_json_path, updated);
            }
        }
    }

    println!(
        "Boltz-2 Affinity [{}] ({})  |  hybrid_s_rank {:+.4} (hybrid_pK {:.3})  |  anchor {:+.4}  |  max {:+.4} (input #{})  |  MSA: {}",
        aff.mode.as_str(),
        sess.engine.ctx.device_name,
        summary_val["hybrid_s_rank"].as_f64().unwrap_or(0.0),
        summary_val["hybrid_pk"].as_f64().unwrap_or(0.0),
        slot1.ranking_score,
        best.ranking_score,
        best.pose_rank_input,
        best.msa_source,
    );
    Ok(summary_val)
}

fn run_post_dock_affinity(
    receptor: &Path,
    ligand_ref: &Path,
    output_dir: &Path,
    aff: &DockAffinityOpts,
) -> Result<(), String> {
    let sess = AffinityScorerSession::load(aff.weights.as_deref())?;
    let _ = score_dock_output_with_session(&sess, receptor, ligand_ref, output_dir, aff)?;
    Ok(())
}

fn cmd_rescore_batch(args: &[OsString]) -> Result<(), String> {
    let s_args: Vec<String> = args
        .iter()
        .map(|a| a.to_str().ok_or("arguments must be UTF-8").map(str::to_owned))
        .collect::<Result<_, _>>()?;
    let mut manifest: Option<PathBuf> = None;
    let mut mode = AffinityMode::Hybrid;
    let mut top_k: Option<usize> = Some(3);
    let mut weights: Option<PathBuf> = None;
    let mut out_jsonl: Option<PathBuf> = None;
    let mut fcfg = FeaturizeConfig::default();

    let mut i = 0;
    while i < s_args.len() {
        match s_args[i].as_str() {
            "--affinity-mode" | "--mode" => {
                i += 1;
                mode = AffinityMode::parse(s_args.get(i).ok_or("missing --affinity-mode")?)?;
            }
            "--top-k" | "--affinity-top-k" => {
                i += 1;
                top_k = parse_top_k_str(s_args.get(i).ok_or("missing --top-k")?)?;
            }
            "--weights" => {
                i += 1;
                weights = Some(PathBuf::from(s_args.get(i).ok_or("missing --weights")?));
            }
            "--seed" | "--affinity-seed" => {
                i += 1;
                fcfg.seed = s_args
                    .get(i)
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--ignore-hetatm" => fcfg.ignore_hetatm = true,
            "--no-augment" => fcfg.no_augment = true,
            "--output-jsonl" => {
                i += 1;
                out_jsonl = Some(PathBuf::from(s_args.get(i).ok_or("missing --output-jsonl")?));
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown rescore-batch flag '{flag}'"))
            }
            pos => {
                if manifest.is_some() {
                    return Err("expected single <manifest.json>".into());
                }
                manifest = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let mp = manifest.ok_or("missing <manifest.json> for rescore-batch")?;
    let items: Vec<serde_json::Value> = serde_json::from_slice(
        &fs::read(&mp).map_err(|e| format!("read {}: {e}", mp.display()))?,
    )
    .map_err(|e| format!("parse {}: {e}", mp.display()))?;
    if items.is_empty() {
        return Err("rescore-batch manifest is empty".into());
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

    for item in &items {
        let rec = Path::new(
            item.get("receptor")
                .and_then(|v| v.as_str())
                .ok_or("manifest item missing 'receptor'")?,
        );
        let lig_ref = Path::new(
            item.get("ligand_ref")
                .and_then(|v| v.as_str())
                .ok_or("manifest item missing 'ligand_ref'")?,
        );
        let dock_dir = Path::new(
            item.get("dock_dir")
                .and_then(|v| v.as_str())
                .ok_or("manifest item missing 'dock_dir'")?,
        );
        let msas: Vec<String> = item
            .get("msa")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let item_top_k = item
            .get("top_k")
            .and_then(|v| v.as_u64())
            .map(|k| k as usize)
            .or(top_k);
        let aff = DockAffinityOpts {
            enabled: true,
            mode,
            top_k: item_top_k,
            top_k_explicit: true,
            msas,
            auto_msa: false,
            msa_cache: None,
            weights: weights.clone(),
            fcfg: FeaturizeConfig {
                max_msa_seqs: fcfg.max_msa_seqs,
                max_tokens: fcfg.max_tokens,
                max_tokens_protein: fcfg.max_tokens_protein,
                max_atoms: fcfg.max_atoms,
                neighborhood_size: fcfg.neighborhood_size,
                seed: fcfg.seed,
                no_augment: fcfg.no_augment,
                ignore_hetatm: fcfg.ignore_hetatm,
            },
        };
        let summary_val = score_dock_output_with_session(&sess, rec, lig_ref, dock_dir, &aff)?;
        if let Some(ref mut w) = writer {
            let line = serde_json::to_string(&summary_val).map_err(|e| e.to_string())?;
            writeln!(w, "{line}").map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn cmd_rescore(args: &[OsString]) -> Result<(), String> {
    let s_args: Vec<String> = args
        .iter()
        .map(|a| a.to_str().ok_or("arguments must be UTF-8").map(str::to_owned))
        .collect::<Result<_, _>>()?;
    let mut receptor: Option<PathBuf> = None;
    let mut poses: Option<PathBuf> = None;
    let mut ligand_ref: Option<PathBuf> = None;
    let mut ligand_resname: Option<String> = None;
    let mut top_k: Option<usize> = Some(1);
    let mut msas: Vec<String> = Vec::new();
    let mut auto_msa = false;
    let mut msa_cache: Option<PathBuf> = None;
    let mut case_id: Option<String> = None;
    let mut weights: Option<PathBuf> = None;
    let mut output_json: Option<PathBuf> = None;
    let mut output_csv: Option<PathBuf> = None;
    let mut fcfg = FeaturizeConfig::default();

    let mut i = 0;
    while i < s_args.len() {
        match s_args[i].as_str() {
            "--receptor" => {
                i += 1;
                receptor = Some(PathBuf::from(s_args.get(i).ok_or("missing --receptor")?));
            }
            "--poses" | "--ligand" => {
                i += 1;
                poses = Some(PathBuf::from(s_args.get(i).ok_or("missing --poses/--ligand")?));
            }
            "--ligand-ref" => {
                i += 1;
                ligand_ref = Some(PathBuf::from(s_args.get(i).ok_or("missing --ligand-ref")?));
            }
            "--ligand-resname" => {
                i += 1;
                ligand_resname = Some(s_args.get(i).ok_or("missing --ligand-resname")?.clone());
            }
            "--top-k" => {
                i += 1;
                top_k = parse_top_k_str(s_args.get(i).ok_or("missing --top-k")?)?;
            }
            "--msa" => {
                i += 1;
                msas.push(s_args.get(i).ok_or("missing --msa")?.clone());
            }
            "--auto-msa" => auto_msa = true,
            "--msa-cache" => {
                i += 1;
                msa_cache = Some(PathBuf::from(s_args.get(i).ok_or("missing --msa-cache")?));
            }
            "--case-id" => {
                i += 1;
                case_id = Some(s_args.get(i).ok_or("missing --case-id")?.clone());
            }
            "--weights" => {
                i += 1;
                weights = Some(PathBuf::from(s_args.get(i).ok_or("missing --weights")?));
            }
            "--seed" => {
                i += 1;
                fcfg.seed = s_args
                    .get(i)
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--no-augment" => fcfg.no_augment = true,
            "--ignore-hetatm" => fcfg.ignore_hetatm = true,
            "--output" => {
                i += 1;
                output_json = Some(PathBuf::from(s_args.get(i).ok_or("missing --output")?));
            }
            "--output-csv" => {
                i += 1;
                output_csv = Some(PathBuf::from(s_args.get(i).ok_or("missing --output-csv")?));
            }
            other => return Err(format!("unknown rescore option '{other}'")),
        }
        i += 1;
    }

    let rec = receptor.ok_or("missing --receptor <rec.pdb>")?;
    let pos = poses.ok_or("missing --poses <poses.sdf|.pdbqt|.mol2|.pdb>")?;
    let cid = case_id.unwrap_or_else(|| {
        pos.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("case")
            .to_string()
    });
    let sess = AffinityScorerSession::load(weights.as_deref())?;
    let results = sess.score_universal_file(
        &cid,
        &rec,
        &pos,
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
    let summary = serde_json::json!({
        "case_id": cid,
        "device": sess.engine.ctx.device_name,
        "n_poses_scored": results.len(),
        "best_pose_input_rank": best.pose_rank_input,
        "best_ranking_score": best.ranking_score,
        "best_affinity_pred_value": best.affinity_pred_value,
        "best_binder_probability": best.binder_probability,
        "hybrid_s_rank": hybrid.hybrid_s_rank,
        "hybrid_boltz_pk": hybrid.hybrid_boltz_pk,
        "hybrid_pk": hybrid.hybrid_pk,
        "hybrid_consensus": hybrid,
        "msa_source": best.msa_source,
        "poses": results,
    });
    let pretty = serde_json::to_string_pretty(&summary).unwrap();
    if let Some(op) = output_json {
        fs::write(&op, &pretty).map_err(|e| e.to_string())?;
    }
    if let Some(cp) = output_csv {
        write_affinity_csv(&cp, &results)?;
    }
    println!("{pretty}");
    Ok(())
}

fn cmd_unified_doctor(
    bin_name: &str,
    allow_apex_plus: bool,
    args: &[OsString],
) -> Result<(), String> {
    let mut weights: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].to_str() {
            Some("--weights") => {
                i += 1;
                weights = Some(PathBuf::from(args.get(i).ok_or("missing --weights")?));
            }
            Some("--json") => {}
            other => return Err(format!("unknown doctor option {:?}", other)),
        }
        i += 1;
    }

    // 1. Verify embedded 3-model GNINA ONNX CNNs
    let mut cnn_models = cnn::Ensemble::load().map_err(|e| format!("CNN load failed: {e:#}"))?;
    cnn_models
        .smoke_test()
        .map_err(|e| format!("CNN smoke test failed: {e:#}"))?;

    // 2. Verify embedded / external KAFF weights + CUDA PTX engine
    let (store, payload_bytes) = KaffStore::load_from_path_or_self(weights.as_deref())?;
    let has_aff = store.has_key("affinity_module1.z_linear.weight");
    let has_diff = store.has_key("structure_module.score_model.a_norm.weight");
    drop(store);
    let sess = AffinityScorerSession::load(weights.as_deref())?;
    let (free_b, total_b) = sess.engine.ctx.mem_info()?;

    let rep = serde_json::json!({
        "status": "ok",
        "binary": bin_name,
        "version": env!("CARGO_PKG_VERSION"),
        "apex_plus_enabled": allow_apex_plus,
        "embedded_gnina_cnn": {
            "status": "passed (3 embedded ONNX models)",
            "backend": cnn_models.device(),
        },
        "boltz2_gpu_engine": {
            "device": sess.engine.ctx.device_name,
            "payload_mb": (payload_bytes as f64) / 1e6,
            "has_affinity_heads": has_aff,
            "has_structure_diffusion": has_diff,
            "cold_ready_s": sess.cold_ready_s,
            "vram_used_mib": ((total_b - free_b) as f64) / (1024.0 * 1024.0),
            "vram_total_mib": (total_b as f64) / (1024.0 * 1024.0),
        }
    });
    println!("{}", serde_json::to_string_pretty(&rep).unwrap());
    Ok(())
}

fn cmd_pack_self(args: &[OsString]) -> Result<(), String> {
    if args.len() != 3 {
        return Err("usage: pack-self <base_binary> <weights.kaff|.kaff2> <output_binary>".into());
    }
    let base = Path::new(&args[0]);
    let wpath = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    let wbytes = fs::read(wpath).map_err(|e| format!("read {}: {e}", wpath.display()))?;
    let _ = KaffStore::from_bytes(wbytes.clone())?;
    let rep = bundle::pack_multi_sections(base, &[("KAFF", wbytes)], out)?;
    println!("{}", serde_json::to_string_pretty(&rep).unwrap());
    Ok(())
}

fn print_help(bin_name: &str, title: &str, allow_plus: bool) {
    let modes = if allow_plus {
        "hop|cruise|soar|apex|apex+"
    } else {
        "hop|cruise|soar|apex"
    };
    println!(
        "{title} ({bin_name} {})
Unified Single-File Docking + Boltz-2 GPU Affinity Engine (Zero Python / Zero External Models)

Primary Commands:
  {bin_name} dock [--mode {modes}] [--output-poses N|all]
             [--affinity] [--affinity-mode hybrid|standard] [--affinity-top-k 3|1|N|all]
             [--msa <[CHAIN:]aln.a3m[.gz]> ... | --auto-msa] [--ignore-hetatm] [--no-augment]
             RECEPTOR.pdb LIGAND.sdf POCKET(.txt|.json) NEW_OUTPUT_DIR
      Run fresh docking and score poses in-process on GPU with Boltz-2 Affinity.
      Defaults to `--affinity-mode hybrid --affinity-top-k 3` (Physically-Anchored 2.0A Basin Consensus
      over `hybrid_candidates.sdf`); pass `--affinity-mode standard` for CNN-only pose selection.

  {bin_name} dock-affinity [--mode {modes}] [options...] RECEPTOR.pdb LIGAND.sdf POCKET NEW_OUTPUT_DIR
      Shortcut for `dock --affinity`.

  {bin_name} rescore --receptor <rec.pdb> --poses <poses.sdf|.pdbqt|.mol2|.pdb>
                [--ligand-ref <lig.sdf>] [--top-k 1|N|all] [--msa <aln.a3m> | --auto-msa]
                [--output <out.json>] [--output-csv <out.csv>]
      Universal multi-format Boltz-2 GPU Affinity rescoring for any external or saved pose file.

  {bin_name} profiles
      List all available docking profiles and pose generators.

  {bin_name} doctor [--weights <override.kaff2>] [--json]
      Verify the 3 embedded GNINA ONNX CNNs, CUDA driver/cuBLAS 12, and embedded Boltz-2 weights.

  {bin_name} pack-self <base_exe> <weights.kaff|.kaff2> <output_exe>
      Pack standalone single-file executable with embedded KAFF section.
",
        env!("CARGO_PKG_VERSION")
    );
}

pub fn main_entry(mut cfg: UnifiedCliConfig<'_>) -> ExitCode {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    match run_inner(args, &mut cfg) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(message) => {
            eprintln!("{}: {message}", cfg.bin_name);
            ExitCode::FAILURE
        }
    }
}

fn run_inner(args: Vec<OsString>, cfg: &mut UnifiedCliConfig<'_>) -> Result<bool, String> {
    let command = args.first().and_then(|arg| arg.to_str());
    match (command, &args[..]) {
        (None, []) => {
            if io::stdout().is_terminal() {
                let _ = splash::print();
            }
            print_help(cfg.bin_name, cfg.product_title, cfg.allow_apex_plus);
        }
        (Some("-h" | "--help" | "help"), [_]) => {
            print_help(cfg.bin_name, cfg.product_title, cfg.allow_apex_plus);
        }
        (Some("-V" | "--version"), [_]) => {
            println!("{} {} ({})", cfg.bin_name, env!("CARGO_PKG_VERSION"), cfg.product_title);
        }
        (Some("profiles"), [_]) => {
            let list: &[profile::Profile] = if cfg.allow_apex_plus {
                &profile::Profile::ALL_WITH_PLUS
            } else {
                &profile::Profile::ALL
            };
            for p in list {
                println!("{:<7} {:<44} {}", p.name(), p.label(), p.engines().join(" + "));
            }
        }
        (Some("cite"), args) => {
            let mode = match args {
                [_] => profile::Profile::default(),
                [_, flag, mode] if flag == "--mode" => {
                    profile::Profile::parse_ext(mode, cfg.allow_apex_plus)?
                }
                _ => return Err(format!("usage: {} cite [--mode ...]", cfg.bin_name)),
            };
            let engines = mode.engines();
            print!("{}", citations::format(&citations::for_dock(engines)));
        }
        (Some("doctor"), [_, tail @ ..]) => {
            cmd_unified_doctor(cfg.bin_name, cfg.allow_apex_plus, tail)?;
        }
        (Some("pack-self"), [_, tail @ ..]) => {
            cmd_pack_self(tail)?;
        }
        (Some("rescore" | "score-affinity"), [_, tail @ ..]) => {
            cmd_rescore(tail)?;
        }
        (Some("rescore-batch"), [_, tail @ ..]) => {
            cmd_rescore_batch(tail)?;
        }
        (Some("batch"), [_, flag]) if flag == "-h" || flag == "--help" => batch::help(),
        (Some("batch"), [_, arguments @ ..]) => batch::run(arguments)?,
        (Some("dock-native"), [_, receptor, ligand, bounds, output]) => {
            dock_native(
                Path::new(receptor),
                Path::new(ligand),
                Path::new(bounds),
                Path::new(output),
            )?;
        }
        (Some(cmd @ ("dock" | "dock-affinity")), [_, flag])
            if flag == "-h" || flag == "--help" =>
        {
            let _ = cmd;
            print_help(cfg.bin_name, cfg.product_title, cfg.allow_apex_plus);
        }
        (Some(cmd @ ("dock" | "dock-affinity")), [_, arguments @ ..]) => {
            let force_aff = cmd == "dock-affinity";
            let (dock_only_args, aff_opts) = split_dock_and_affinity_args(arguments, force_aff)?;
            let (inputs, profile, prepared, parsed) =
                parse_dock_args(&dock_only_args, cfg.allow_apex_plus)?;
            let mut options = parsed.options;
            if let Some(file) = parsed
                .calibration
                .filter(|_| !parsed.resources_explicit || !parsed.device_explicit)
            {
                let (resources, device) = calibration::load(Path::new(file), profile, &prepared)?;
                if !parsed.resources_explicit {
                    options.percentage = resources;
                }
                if !parsed.device_explicit {
                    options.device = device;
                }
            }
            let rec_path = Path::new(inputs[0]);
            let lig_path = Path::new(inputs[1]);
            let box_path = Path::new(inputs[2]);
            let out_path = Path::new(inputs[3]);
            let extra = if profile == profile::Profile::ApexPlus {
                cfg.extra_generator.take()
            } else {
                None
            };
            dock::run_with_extra(
                rec_path,
                lig_path,
                box_path,
                out_path,
                profile,
                options,
                prepared.ga_receptor.map(Path::new),
                prepared
                    .vina_pdbqt
                    .map(|[rec, lig]| [Path::new(rec), Path::new(lig)]),
                prepared
                    .reference_ligands
                    .map(|[gnina, ga]| [Path::new(gnina), Path::new(ga)]),
                extra,
            )?;
            if aff_opts.enabled {
                run_post_dock_affinity(rec_path, lig_path, out_path, &aff_opts)?;
            }
        }
        (Some("calibrate"), [_, arguments @ ..]) => {
            let (inputs, profile, prepared, parsed) =
                parse_dock_args(arguments, cfg.allow_apex_plus)?;
            if parsed.calibration.is_some()
                || parsed.resources_explicit
                || parsed.device_explicit
                || parsed.poses_explicit
            {
                return Err("calibrate selects trial settings automatically.".into());
            }
            calibration::run(inputs, profile, &prepared)?;
        }
        (Some("gnina-original"), [_, arguments @ ..]) => {
            let (pdb, tail) = match arguments {
                [flag, value, tail @ ..] if flag.to_str() == Some("--cnn-receptor-pdb") => {
                    (Some(Path::new(value)), tail)
                }
                tail => (None, tail),
            };
            let [receptor_pdbqt, ligand, bounds, output] = tail else {
                return Err("usage: gnina-original [--cnn-receptor-pdb RECEPTOR.pdb] RECEPTOR.pdbqt LIGAND.sdf BOX.json NEW_OUTPUT_DIR".into());
            };
            gnina_original::run(
                Path::new(receptor_pdbqt),
                pdb,
                Path::new(ligand),
                Path::new(bounds),
                Path::new(output),
            )?;
        }
        (Some(command @ ("score" | "score-cnn" | "score-reference")), [_, receptor, ligand, tail @ ..])
            if tail.len() <= 1 =>
        {
            let case_id = match tail.first() {
                Some(value) => value.to_str().ok_or("CASE_ID must be UTF-8")?,
                None => "input",
            };
            let receptor_text = raw::read_text(Path::new(receptor))?;
            let receptor = if Path::new(receptor)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("pdbqt"))
            {
                raw::receptor_atoms_pdbqt(&receptor_text)?
            } else {
                raw::receptor_atoms(&receptor_text)?
            };
            let scores = raw::score(
                &receptor,
                &raw::read_text(Path::new(ligand))?,
                case_id,
                command == "score-reference",
            )?;
            print_json(&scores)?;
        }
        (Some("type-raw"), [_, receptor, ligand]) => {
            let receptor = raw::read_text(Path::new(receptor))?;
            let ligand = raw::read_text(Path::new(ligand))?;
            print_json(&raw::typing_report(&receptor, &ligand)?)?;
        }
        (Some("verify-scores"), [_, reference, candidate, tolerance]) => {
            let tolerance = tolerance
                .to_str()
                .and_then(|value| value.parse().ok())
                .ok_or("ABS_TOLERANCE must be a decimal number")?;
            let reference = parity::read(Path::new(reference))?;
            let candidate = parity::read(Path::new(candidate))?;
            let report = parity::compare(&reference, &candidate, tolerance)?;
            print_json(&report)?;
            return Ok(report.passed);
        }
        (Some("score-grid"), [_, case_id, first, remaining @ ..]) => {
            let case_id = case_id.to_str().ok_or("CASE_ID must be UTF-8")?;
            let paths: Vec<_> = std::iter::once(first)
                .chain(remaining)
                .map(PathBuf::from)
                .collect();
            let scores = cnn::score_files(case_id, &paths).map_err(|e| format!("{e:#}"))?;
            print_json(&scores)?;
        }
        (Some("score-typed"), [_, path]) => {
            let scores = cnn::score_typed(Path::new(path)).map_err(|e| format!("{e:#}"))?;
            print_json(&scores)?;
        }
        _ => {
            return Err(format!(
                "invalid command or arguments; run `{} --help`",
                cfg.bin_name
            ))
        }
    }
    Ok(true)
}

fn print_json(value: &impl serde::Serialize) -> Result<(), String> {
    serde_json::to_writer_pretty(io::stdout().lock(), value).map_err(|e| e.to_string())?;
    println!();
    Ok(())
}

pub(crate) fn require_new_output(output: &Path) -> Result<(), String> {
    if output.try_exists().map_err(|e| e.to_string())? {
        return Err(format!(
            "output directory already exists: {}",
            output.display()
        ));
    }
    Ok(())
}

pub(crate) fn write_output(
    output: &Path,
    write: impl FnOnce(&Path, &Path) -> Result<(), String>,
) -> Result<(), String> {
    fs::create_dir(output).map_err(|e| format!("{}: {e}", output.display()))?;
    let poses = output.join("poses.sdf");
    let run = output.join("run.json");
    if let Err(error) = write(&poses, &run) {
        let _ = fs::remove_file(output.join("CITATIONS.txt"));
        for name in ["complex_top1.pdb", "results.txt", "results.csv", "hybrid_candidates.sdf"] {
            let _ = fs::remove_file(output.join(name));
        }
        let _ = fs::remove_file(&run);
        let _ = fs::remove_file(&poses);
        let _ = fs::remove_dir(output);
        return Err(error);
    }
    Ok(())
}

fn dock_native(receptor: &Path, ligand: &Path, bounds: &Path, output: &Path) -> Result<(), String> {
    require_new_output(output)?;
    env::set_var("KITE3_GRID_BACKEND", "cpu");
    let engine = KITE3Engine::new(None, None, None, true, true, false);
    let start = std::time::Instant::now();
    let (result, _, topology) = engine.dock_from_files(receptor, ligand, bounds, 12.0)?;
    if result.poses.is_empty() {
        return Err("native search produced no valid poses".into());
    }
    let record = serde_json::json!({
        "status": "complete",
        "operation": "dock-native",
        "engine": "core_branch_v1",
        "device": "cpu",
        "ranking": "kite3-physical",
        "pose_count": result.poses.len(),
        "ligand_torsions": result.num_rotatable_bonds,
        "elapsed_seconds": start.elapsed().as_secs_f64(),
    });
    write_output(output, |poses, run| {
        write_poses_to_sdf_with_affinity(
            poses,
            &topology,
            &result.poses,
            &result.energies,
            Some(&result.rerank_scores),
            Some(&result.pose_affinity_dg_kcal),
            Some(&result.pose_congeneric_dg_kcal),
        )?;
        let json = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
        fs::write(run, json).map_err(|e| e.to_string())
    })?;
    println!("{} poses written to {}", result.poses.len(), output.display());
    Ok(())
}

#[derive(Debug, Default)]
pub(crate) struct PreparedInputs<'a> {
    pub(crate) ga_receptor: Option<&'a OsStr>,
    pub(crate) vina_pdbqt: Option<[&'a OsStr; 2]>,
    pub(crate) reference_ligands: Option<[&'a OsStr; 2]>,
}

#[derive(Debug)]
struct DockOptions<'a> {
    options: resources::Options,
    resources_explicit: bool,
    device_explicit: bool,
    poses_explicit: bool,
    calibration: Option<&'a OsStr>,
}

fn parse_dock_args(
    arguments: &[OsString],
    allow_plus: bool,
) -> Result<([&OsStr; 4], profile::Profile, PreparedInputs<'_>, DockOptions<'_>), String> {
    let mut mode: Option<profile::Profile> = None;
    let mut output_poses = None;
    let mut resource_percentage = None;
    let mut device = None;
    let mut calibration = None;
    let mut prepared = PreparedInputs::default();
    let path_after = |index| {
        arguments
            .get(index)
            .map(OsString::as_os_str)
            .filter(|value| !value.is_empty() && !value.as_encoded_bytes().starts_with(b"--"))
    };
    let mut positional: Vec<&OsStr> = Vec::with_capacity(4);
    let mut positional_only = false;
    let mut idx = 0;

    while idx < arguments.len() {
        let arg = arguments[idx].as_os_str();
        if !positional_only {
            if arg == "--" {
                positional_only = true;
                idx += 1;
                continue;
            }
            if arg == "--ga-receptor-pdbqt" {
                if prepared.ga_receptor.is_some() {
                    return Err("--ga-receptor-pdbqt specified more than once".into());
                }
                prepared.ga_receptor =
                    Some(path_after(idx + 1).ok_or("missing PDBQT path for --ga-receptor-pdbqt")?);
                idx += 2;
                continue;
            }
            if arg == "--vina-pdbqt" {
                if prepared.vina_pdbqt.is_some() {
                    return Err("--vina-pdbqt specified more than once".into());
                }
                let receptor =
                    path_after(idx + 1).ok_or("missing receptor path for --vina-pdbqt")?;
                let ligand = path_after(idx + 2).ok_or("missing ligand path for --vina-pdbqt")?;
                prepared.vina_pdbqt = Some([receptor, ligand]);
                idx += 3;
                continue;
            }
            if arg == "--reference-ligands" {
                if prepared.reference_ligands.is_some() {
                    return Err("--reference-ligands specified more than once".into());
                }
                let gnina = path_after(idx + 1)
                    .ok_or("missing GNINA SDF path for --reference-ligands")?;
                let ga = path_after(idx + 2)
                    .ok_or("missing KITE-GA SDF path for --reference-ligands")?;
                prepared.reference_ligands = Some([gnina, ga]);
                idx += 3;
                continue;
            }
            if let Some(flag) = ["--resources", "--device"].into_iter().find(|flag| {
                arg == OsStr::new(flag)
                    || arg
                        .as_encoded_bytes()
                        .strip_prefix(flag.as_bytes())
                        .is_some_and(|suffix| suffix.starts_with(b"="))
            }) {
                let value = if arg == OsStr::new(flag) {
                    let value =
                        path_after(idx + 1).ok_or_else(|| format!("missing value for {flag}"))?;
                    idx += 2;
                    value
                } else {
                    idx += 1;
                    let value = arg
                        .to_str()
                        .ok_or_else(|| format!("invalid UTF-8 for {flag}"))?;
                    OsStr::new(&value[flag.len() + 1..])
                };
                match flag {
                    "--resources" if resource_percentage.is_none() => {
                        resource_percentage = Some(resources::parse_percentage(value)?);
                    }
                    "--device" if device.is_none() => {
                        device = Some(resources::Device::parse(value)?)
                    }
                    _ => return Err(format!("{flag} specified more than once")),
                }
                continue;
            }
            if arg == "--calibration" {
                if calibration.is_some() {
                    return Err("--calibration specified more than once".into());
                }
                calibration = Some(path_after(idx + 1).ok_or("missing file for --calibration")?);
                idx += 2;
                continue;
            }
            if arg == "--output-poses" || arg.as_encoded_bytes().starts_with(b"--output-poses=") {
                if output_poses.is_some() {
                    return Err("--output-poses specified more than once".into());
                }
                let value = if arg == "--output-poses" {
                    let value = path_after(idx + 1)
                        .ok_or("missing value for --output-poses; use a positive integer or all")?;
                    idx += 2;
                    value
                } else {
                    idx += 1;
                    let value = arg.to_str().ok_or("invalid UTF-8 for --output-poses")?;
                    OsStr::new(&value["--output-poses=".len()..])
                };
                output_poses = Some(profile::OutputPoses::parse(value)?);
                continue;
            }
            if arg == "--mode" {
                if mode.is_some() {
                    return Err("--mode specified more than once".into());
                }
                let value = arguments
                    .get(idx + 1)
                    .ok_or("missing value for --mode")?;
                mode = Some(profile::Profile::parse_ext(value, allow_plus)?);
                idx += 2;
                continue;
            }
            if let Some(s) = arg.to_str() {
                if let Some(val) = s.strip_prefix("--mode=") {
                    if mode.is_some() {
                        return Err("--mode specified more than once".into());
                    }
                    mode = Some(profile::Profile::parse_ext(OsStr::new(val), allow_plus)?);
                    idx += 1;
                    continue;
                }
                if s.starts_with('-') && s.len() > 1 {
                    return Err(format!("unknown dock option {:?}", arg));
                }
            }
        }
        positional.push(arg);
        idx += 1;
    }

    let inputs: [&OsStr; 4] = positional
        .try_into()
        .map_err(|_| "expected 4 positional arguments: RECEPTOR.pdb LIGAND.sdf POCKET NEW_OUTPUT_DIR".to_string())?;
    let profile = mode.unwrap_or_default();
    if prepared.reference_ligands.is_some()
        && (prepared.vina_pdbqt.is_none() || prepared.ga_receptor.is_none())
    {
        return Err("--reference-ligands requires --vina-pdbqt and --ga-receptor-pdbqt".into());
    }
    let defaults = resources::Options::default();
    let options = resources::Options {
        output_poses: output_poses.unwrap_or(defaults.output_poses),
        percentage: resource_percentage.unwrap_or(defaults.percentage),
        device: device.unwrap_or(defaults.device),
    };
    Ok((
        inputs,
        profile,
        prepared,
        DockOptions {
            options,
            resources_explicit: resource_percentage.is_some(),
            device_explicit: device.is_some(),
            poses_explicit: output_poses.is_some(),
            calibration,
        },
    ))
}

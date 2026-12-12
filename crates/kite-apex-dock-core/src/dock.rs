use crate::{citations, cnn::Ensemble, complex, parity, profile::Profile, progress::Progress, raw, resources::{self, Device, Options}};
use kite3_search::{
    engine::{EnsembleMode, NativeTraceJobMeta, SelectorMode},
    io::MoleculeTopology,
    native_s03_parity_and_validator::{
        sha256_file_hex, FrozenS03PilotConfig, RealPreNmsUnionCandidate,
    },
    optimizer::OptimizerConfig,
};
use std::{env, fmt::Write as _, fs, path::Path, time::Instant};

const DEFAULT_SEED: u32 = 20261201;
const KITE3_WALKERS: usize = 192;
const KITE3_STEPS: usize = 50;
const KITE3_CYCLES: usize = 3;
const KITE3_LBFGS_TOP_K: usize = 16;
const KITE3_BRANCH_MODE: &str = "single";
const KITE3_S03_BETA: f64 = 0.0;
const KITE3_TOR_PRIOR_ALPHA: f64 = -3.0;
const KITE3_ECLIPSED_ROTOR_BETA: f64 = 6.0;
const KITE3_ECLIPSED_ROTOR_TAU: f64 = 1.0;
const KITE_GA_RUNS: usize = 10;
const VINA_MAX_POSES: usize = 10;
const VINA_WORKERS: usize = 8;

pub struct ExtraGeneratedPose {
    pub engine_rank: usize,
    pub native_score: f64,
    pub coords_orig_order: Vec<[f64; 3]>,
}

pub struct ExtraEngineOutput {
    pub engine_name: &'static str,
    pub poses: Vec<ExtraGeneratedPose>,
    pub diagnostics: serde_json::Value,
    pub elapsed_seconds: f64,
}

pub type ExtraGeneratorFn<'a> =
    &'a mut dyn FnMut(&Path, &Path, &Path, u32) -> Result<ExtraEngineOutput, String>;

pub(crate) fn run(
    receptor: &Path,
    ligand: &Path,
    bounds: &Path,
    output: &Path,
    profile: Profile,
    options: Options,
    ga_receptor_pdbqt: Option<&Path>,
    vina_pdbqt: Option<[&Path; 2]>,
    reference_ligands: Option<[&Path; 2]>,
) -> Result<(), String> {
    run_with_extra(
        receptor,
        ligand,
        bounds,
        output,
        profile,
        options,
        ga_receptor_pdbqt,
        vina_pdbqt,
        reference_ligands,
        None,
    )
}

pub fn run_with_extra(
    receptor: &Path,
    ligand: &Path,
    bounds: &Path,
    output: &Path,
    profile: Profile,
    options: Options,
    ga_receptor_pdbqt: Option<&Path>,
    vina_pdbqt: Option<[&Path; 2]>,
    reference_ligands: Option<[&Path; 2]>,
    extra_generator: Option<ExtraGeneratorFn<'_>>,
) -> Result<(), String> {
    let orig_bounds = bounds;
    let text_pocket = bounds.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("txt"))
        .then(|| crate::pocket::TextBox::open(bounds))
        .transpose()?;
    let bounds = text_pocket.as_ref().map_or(bounds, |pocket| pocket.path.as_path());
    run_engine_pool(receptor, ligand, bounds, orig_bounds, output, profile, options, ga_receptor_pdbqt, vina_pdbqt, reference_ligands, extra_generator)?;
    if let Some(pocket) = text_pocket {
        pocket.save(output)?;
    }
    Ok(())
}

#[cfg(feature = "benchmark-controls")]
fn benchmark_settings(profile: Profile) -> Result<(Vec<&'static str>, u32), String> {
    let mut engines = profile.engines().to_vec();
    if let Some(value) = non_empty_env("KITE3_BENCH_ENGINES") {
        let requested: Vec<_> = value.split(',').collect();
        engines = Profile::ENGINES
            .iter()
            .copied()
            .filter(|name| requested.contains(name))
            .collect();
        if engines.len() != requested.len() || engines.is_empty() {
            return Err("KITE3_BENCH_ENGINES must list distinct supported engine IDs".into());
        }
    }
    let seed = non_empty_env("KITE3_BENCH_SEED")
        .map(|value| value.parse::<u32>().map_err(|_| "invalid KITE3_BENCH_SEED".to_string()))
        .transpose()?
        .unwrap_or(DEFAULT_SEED);
    Ok((engines, seed))
}

struct PoolPose {
    pool_index: usize,
    source_engine: &'static str,
    engine_rank: usize,
    native_score: f64,
    kite3_rerank_score: Option<f64>,
    molblock: String,
}

fn ensure_nonempty_engine<T>(engine_name: &str, items: &[T]) -> Result<(), String> {
    if items.is_empty() {
        return Err(format!("apex engine {engine_name} produced no valid poses"));
    }
    Ok(())
}

fn non_empty_env(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.trim().is_empty())
}

fn build_kite3_trace_meta(
    receptor: &Path,
    ligand: &Path,
    bounds: &Path,
    seed_id: u64,
    selector_mode: SelectorMode,
) -> NativeTraceJobMeta {
    let inferred_complex_id = non_empty_env("KITE3_TRACE_COMPLEX_ID").unwrap_or_else(|| {
        let p1 = ligand.parent();
        let name1 = p1.and_then(|p| p.file_name()).and_then(|s| s.to_str());
        if name1 == Some("docking_girdileri") {
            p1.and_then(|p| p.parent())
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("UNKNOWN_COMPLEX")
                .to_string()
        } else {
            name1.unwrap_or("UNKNOWN_COMPLEX").to_string()
        }
    });
    let lig_path_str = ligand.to_string_lossy();
    let inferred_panel = non_empty_env("KITE3_TRACE_PANEL").unwrap_or_else(|| {
        if lig_path_str.contains("prepared_pb1") {
            "val62".to_string()
        } else if lig_path_str.contains("bench_f") {
            "bench_f_32".to_string()
        } else {
            "custom".to_string()
        }
    });
    let job_id = non_empty_env("KITE3_TRACE_JOB_ID").unwrap_or_else(|| {
        format!(
            "S03P12_{inferred_complex_id}_s{seed_id}_{}",
            selector_mode.as_str()
        )
    });
    let run_id = non_empty_env("KITE3_TRACE_RUN_ID").unwrap_or_else(|| {
        job_id
            .trim_end_matches("_B0_STRATEGY_B_TRACE")
            .trim_end_matches("_S03_NATIVE_TRACE")
            .trim_end_matches("_TOR_PRIOR_ALPHA_MINUS3_TRACE")
            .trim_end_matches("_R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE")
            .to_string()
    });
    let receptor_sha256 = sha256_file_hex(receptor).unwrap_or_else(|_| "0".repeat(64));
    let ligand_sha256 = sha256_file_hex(ligand).unwrap_or_else(|_| "0".repeat(64));
    let box_sha256 = sha256_file_hex(bounds).unwrap_or_else(|_| "0".repeat(64));
    let binary_sha256 = env::current_exe()
        .ok()
        .and_then(|p| sha256_file_hex(&p).ok())
        .unwrap_or_else(|| "0".repeat(64));
    NativeTraceJobMeta {
        job_id,
        run_id,
        complex_id: inferred_complex_id,
        panel: inferred_panel,
        seed_id,
        receptor_sha256,
        ligand_sha256,
        box_sha256,
        binary_sha256,
        ..NativeTraceJobMeta::default()
    }
}

fn ordered_kite3_pre_nms_candidates(
    candidates: &[RealPreNmsUnionCandidate],
) -> Vec<&RealPreNmsUnionCandidate> {
    let mut ordered: Vec<&RealPreNmsUnionCandidate> = candidates.iter().collect();
    ordered.sort_by_key(|c| c.pre_nms_union_idx);
    ordered
}

fn f32_coords_to_f64(coords: &[[f32; 3]]) -> Vec<[f64; 3]> {
    coords
        .iter()
        .map(|&[x, y, z]| [x as f64, y as f64, z as f64])
        .collect()
}

fn search_qvina2(
    receptor: &Path,
    ligand: &Path,
    bounds: &Path,
    ligand_sdf: &str,
    prepared: Option<[&Path; 2]>,
    seed: u32,
    workers: usize,
) -> Result<(Vec<apex_vina::qvina::Pose>, serde_json::Value), String> {
    let bounds = apex_vina::box_json::load_box_json(bounds)?;
    let (rec, lig, movable, torsions) = if let Some([rec, lig]) = prepared {
        let rec = apex_vina::qvina_pdbqt::receptor(&raw::read_text(rec)?, &bounds)?;
        let (lig, movable, torsions) = apex_vina::qvina_pdbqt::ligand(&raw::read_text(lig)?, ligand_sdf)?;
        (rec, lig, movable, torsions)
    } else {
        let rec = apex_vina::prep::load_receptor_pocket(receptor, Some(&bounds))?;
        let lig = apex_vina::prep::load_ligand_sdf(ligand)?;
        let movable = lig.num_sdf_atoms;
        let torsions = lig.num_active_torsions as f64;
        (rec, lig, movable, torsions)
    };
    let (poses, diagnostics) = apex_vina::qvina::search(
        &rec, &lig, &bounds, movable, torsions, seed, 8, workers, VINA_MAX_POSES,
    );
    let diagnostics = serde_json::from_str(&diagnostics).map_err(|e| e.to_string())?;
    Ok((poses, diagnostics))
}

enum GninaPool {
    Prepared(crate::gnina_original::Pool),
    Raw(gnina_cpu::Output),
}

fn search_gnina(
    receptor: &Path,
    ligand: &Path,
    bounds: &Path,
    vina_pdbqt: Option<[&Path; 2]>,
    reference_ligands: Option<[&Path; 2]>,
    seed: u32,
    workers: usize,
) -> Result<GninaPool, String> {
    if let Some([query, _]) = reference_ligands {
        let [rec, _] = vina_pdbqt.ok_or("reference GNINA requires prepared receptor PDBQT")?;
        crate::gnina_original::pipeline_with_seed(rec, None, query, bounds, seed, workers)
            .map(GninaPool::Prepared)
    } else {
        gnina_cpu::search_with_workers(
            vina_pdbqt.map_or(receptor, |[rec, _]| rec),
            ligand,
            bounds,
            seed,
            VINA_MAX_POSES,
            workers,
        )
        .map(GninaPool::Raw)
    }
}

fn run_engine_pool(
    receptor: &Path,
    ligand: &Path,
    bounds: &Path,
    orig_bounds: &Path,
    output: &Path,
    profile: Profile,
    options: Options,
    ga_receptor_pdbqt: Option<&Path>,
    vina_pdbqt: Option<[&Path; 2]>,
    reference_ligands: Option<[&Path; 2]>,
    mut extra_generator: Option<ExtraGeneratorFn<'_>>,
) -> Result<(), String> {
    #[cfg(feature = "benchmark-controls")]
    let (engines, seed) = benchmark_settings(profile)?;
    #[cfg(not(feature = "benchmark-controls"))]
    let (engines, seed) = (profile.engines(), DEFAULT_SEED);

    crate::require_new_output(output)?;
    if engines.contains(&"kite_ga") {
        apex_ga::validate_mmff94_data()?;
    }
    #[cfg(feature = "benchmark-controls")]
    let pool_only = non_empty_env("KITE3_BENCH_POOL_ONLY").as_deref() == Some("1");
    #[cfg(not(feature = "benchmark-controls"))]
    let pool_only = false;
    let workers = resources::configure_cpu(options.percentage)?;
    let mut progress = Progress::new(engines.len() + 4);
    let start = Instant::now();

    progress.show("Preparing inputs");
    let mut cuda_preload_seconds = 0.0;
    let cuda_models = if options.device == Device::Cuda && !pool_only {
        let preload = Instant::now();
        let models = Ensemble::load_for(Device::Cuda)
            .map_err(|e| format!("CUDA initialization failed: {e:#}. Use --device cpu or --device auto."))?;
        cuda_preload_seconds = preload.elapsed().as_secs_f64();
        Some(models)
    } else {
        None
    };
    let receptor_input = raw::read_text(receptor)?;
    let ligand_input = raw::read_text(ligand)?;
    let template = PoseTemplate::new(&ligand_input)?;
    let receptor_atoms = raw::receptor_atoms(&receptor_input)?;
    let identity_order: Vec<usize> = (0..template.atom_count()).collect();

    progress.done();
    let search_start = Instant::now();
    let mut pool = Vec::new();

    let mut search_budget = std::collections::BTreeMap::new();
    let mut kite3_topology = None;
    let mut ligand_torsions = None;

    if engines.contains(&"kite3") {
        progress.show("KITE3 search");
        // 1. KITE3 physical search (`core_branch_v1`, Strategy-B / R8 / single, 192 / 50 / 3)
        env::set_var("KITE3_GRID_BACKEND", "cpu");
        env::set_var("KITE3_BRANCH_MODE", KITE3_BRANCH_MODE);
        kite3_search::seeder::set_cli_seed(u64::from(seed));
        kite3_search::track2::seeder::set_cli_seed(u64::from(seed));
        kite3_search::seeder::set_ablation_mode(0);
        let kite3_seed = u64::from(seed);
        let mut kite3_config = OptimizerConfig::default();
        kite3_config.num_walkers = KITE3_WALKERS;
        kite3_config.adadelta_steps = KITE3_STEPS;
        kite3_config.bpmc_cycles = KITE3_CYCLES;
        kite3_config.lbfgs_top_k = KITE3_LBFGS_TOP_K;
        let kite3_steps = kite3_config.adadelta_steps;
        let kite3_cycles = kite3_config.bpmc_cycles;
        let kite3_cluster_rmsd = kite3_config.rmsd_cluster_cutoff;
        let kite3_selector_mode = SelectorMode::R8TorMinus3EclipsedBrakeTrace;
        let mut kite3_s03_cfg = FrozenS03PilotConfig::default();
        kite3_s03_cfg.beta_score_units = KITE3_S03_BETA;
        kite3_s03_cfg.tor_prior_alpha_score_units = KITE3_TOR_PRIOR_ALPHA;
        kite3_s03_cfg.eclipsed_rotor_beta_score_units = KITE3_ECLIPSED_ROTOR_BETA;
        kite3_s03_cfg.eclipsed_rotor_tau_unit = KITE3_ECLIPSED_ROTOR_TAU;
        let kite3_trace_meta = build_kite3_trace_meta(
            receptor,
            ligand,
            bounds,
            kite3_seed,
            kite3_selector_mode,
        );
        let t_kite3 = Instant::now();
        let kite3_engine = crate::KITE3Engine::new(None, Some(kite3_config), None, true, true, false)
            .with_c1_late_union(true)
            .with_ensemble_mode(EnsembleMode::StrategyB)
            .with_selector_mode(kite3_selector_mode, kite3_s03_cfg, kite3_trace_meta);
        let (kite3_res, _, kite3_topo) = kite3_engine
            .dock_from_files(receptor, ligand, bounds, 12.0)
            .map_err(|e| format!("apex engine kite3 failed: {e}"))?;
        let kite3_seconds = t_kite3.elapsed().as_secs_f64();
        let kite3_archive = kite3_res
            .pre_nms_trace_archive
            .as_ref()
            .ok_or_else(|| "apex engine kite3 did not emit pre_nms_trace_archive".to_string())?;
        let kite3_candidates = ordered_kite3_pre_nms_candidates(&kite3_archive.pre_nms_candidates);
        ensure_nonempty_engine("kite3", &kite3_candidates)?;
        let kite3_pose_count = kite3_candidates.len();
        let kite3_map = template.original_order(&kite3_topo)?;
        let mut kite3_pool_index_map = Vec::with_capacity(kite3_pose_count);
        let mut kite3_pool_sdf = String::new();
        for (idx, cand) in kite3_candidates.iter().enumerate() {
            let pool_index = pool.len() + 1;
            let engine_rank = idx + 1;
            let title = format!("APEX_Pose_{pool_index}_kite3_{engine_rank}");
            let molblock =
                template.render_with_title(&title, pool_index, &kite3_map, &cand.heavy_coords)?;
            let branch_id_json = serde_json::to_value(&cand.branch_id).map_err(|e| e.to_string())?;
            let native_score = cand.score_components.traj_energy_kcal_mol;
            let selector_score = cand.score_components.total_selector_score_units;
            kite3_pool_sdf.push_str(&molblock);
            writeln!(
                kite3_pool_sdf,
                ">  <KITE3_POOL_INDEX>\n{pool_index}\n\n>  <KITE3_PRE_NMS_UNION_IDX>\n{}\n\n>  <KITE3_POSE_ID>\n{}\n\n>  <KITE3_BRANCH_ID>\n{}\n\n>  <KITE3_START_GROUP_ID>\n{}\n\n>  <KITE3_WALKER_ID>\n{}\n\n>  <KITE3_TRAJECTORY_ID>\n{}\n\n>  <KITE3_SCORE>\n{native_score:.4}\n\n>  <KITE3_RERANK_SCORE>\n{selector_score:.4}\n\n$$$$",
                cand.pre_nms_union_idx,
                cand.pose_id,
                branch_id_json.as_str().unwrap_or("UNKNOWN_BRANCH"),
                cand.start_group_id,
                cand.walker_id,
                cand.trajectory_id,
            )
            .unwrap();
            kite3_pool_index_map.push(serde_json::json!({
                "pool_index": pool_index,
                "engine_rank": engine_rank,
                "pre_nms_union_idx": cand.pre_nms_union_idx,
                "pose_id": cand.pose_id,
                "branch_id": branch_id_json,
                "start_group_id": cand.start_group_id,
                "walker_id": cand.walker_id,
                "trajectory_id": cand.trajectory_id,
                "traj_energy_kcal_mol": native_score,
                "b0_total_score_units": cand.score_components.b0_total_score_units,
                "total_selector_score_units": selector_score,
            }));
            pool.push(PoolPose {
                pool_index,
                source_engine: "kite3",
                engine_rank,
                native_score,
                kite3_rerank_score: Some(selector_score),
                molblock,
            });
        }
        if let Some(dump_dir) = non_empty_env("KITE3_APEX_DUMP_DIR") {
            let dump_path = Path::new(&dump_dir);
            fs::create_dir_all(dump_path).map_err(|e| e.to_string())?;
            let trace_bytes =
                serde_json::to_vec_pretty(kite3_archive).map_err(|e| e.to_string())?;
            fs::write(dump_path.join("kite3_trace.json"), trace_bytes)
                .map_err(|e| e.to_string())?;
            fs::write(dump_path.join("kite3_pool_poses.sdf"), &kite3_pool_sdf)
                .map_err(|e| e.to_string())?;
            let map_bytes =
                serde_json::to_vec_pretty(&kite3_pool_index_map).map_err(|e| e.to_string())?;
            fs::write(dump_path.join("kite3_pool_index_map.json"), map_bytes)
                .map_err(|e| e.to_string())?;
        }
        search_budget.insert("kite3", serde_json::json!({
            "implementation": "core_branch_v1",
            "seed": kite3_seed,
            "ensemble_mode": kite3_res.ensemble_mode.as_str(),
            "selector_mode": kite3_res.selector_mode.as_str(),
            "branch_mode": KITE3_BRANCH_MODE,
            "pose_count": kite3_pose_count,
            "pool_stage": "pre_nms_trace_archive_source_order",
            "elapsed_seconds": kite3_seconds,
            "trace_digests": {
                "receptor_sha256": kite3_archive.receptor_sha256,
                "ligand_sha256": kite3_archive.ligand_sha256,
                "box_sha256": kite3_archive.box_sha256,
                "ligand_topology_sha256": kite3_archive.ligand_topology_sha256,
                "atom_map_sha256": kite3_archive.atom_map_sha256,
                "pre_selector_union_pool_sha256": kite3_archive.pre_selector_union_pool_sha256,
                "main_weights_sha256": kite3_archive.main_weights_sha256,
                "track2_weights_sha256": kite3_archive.track2_weights_sha256,
                "source_tree_sha256": kite3_archive.source_tree_sha256
            },
            "pool_index_map": kite3_pool_index_map,
            "settings": {
                "walkers": kite3_res.num_walkers,
                "adadelta_steps": kite3_steps,
                "cycles": kite3_cycles,
                "lbfgs_top_k": KITE3_LBFGS_TOP_K,
                "rmsd_cluster_cutoff_A": kite3_cluster_rmsd,
                "ensemble_mode": kite3_res.ensemble_mode.as_str(),
                "selector_mode": kite3_res.selector_mode.as_str(),
                "branch_mode": KITE3_BRANCH_MODE,
                "c1_late_union": true,
                "s03_beta_score_units": KITE3_S03_BETA,
                "tor_prior_alpha_score_units": KITE3_TOR_PRIOR_ALPHA,
                "eclipsed_rotor_beta_score_units": KITE3_ECLIPSED_ROTOR_BETA,
                "eclipsed_rotor_tau_unit": KITE3_ECLIPSED_ROTOR_TAU,
                "dual_track": kite3_res.dual_track_enabled,
                "pool_reranker": true,
                "pocket_margin_A": 12.0,
                "start_group_count": kite3_archive.start_groups.len(),
                "union_dedup_dropped_count": kite3_archive.union_dedup_dropped_count,
                "quarantined_candidate_count": kite3_archive.quarantined_candidates.len()
            }
        }));
        ligand_torsions = Some(kite3_res.num_rotatable_bonds);
        kite3_topology = Some(kite3_topo);
        progress.done();
    }

    let engine_workers = workers.min(VINA_WORKERS);
    let run_qvina = || {
        let started = Instant::now();
        let (poses, diag) =
            search_qvina2(receptor, ligand, bounds, &ligand_input, vina_pdbqt, seed, engine_workers)
                .map_err(|e| format!("apex engine qvina2 failed: {e}"))?;
        Ok::<_, String>((poses, diag, started.elapsed().as_secs_f64()))
    };
    let run_gnina = || {
        let started = Instant::now();
        let result =
            search_gnina(receptor, ligand, bounds, vina_pdbqt, reference_ligands, seed, engine_workers)
                .map_err(|e| format!("apex engine gnina failed: {e}"))?;
        Ok::<_, String>((result, started.elapsed().as_secs_f64()))
    };

    // Each engine retains its full worker allocation. Pool insertion stays in engine order.
    let parallel_search = workers >= 2 * VINA_WORKERS
        && engines.contains(&"qvina2")
        && engines.contains(&"gnina");
    let (qvina_ready, gnina_ready) = if parallel_search {
        progress.show("QuickVina 2 and GNINA search in parallel");
        let (qvina, gnina) = std::thread::scope(|scope| {
            let qvina = scope.spawn(run_qvina);
            let gnina = run_gnina();
            let qvina = qvina.join().map_err(|_| "QuickVina 2 search worker panicked")?;
            Ok::<_, String>((qvina?, gnina?))
        })?;
        (Some(qvina), Some(gnina))
    } else {
        (None, None)
    };

    if engines.contains(&"qvina2") {
        if !parallel_search {
            progress.show("QuickVina 2 search");
        }
        let (qvina2_poses, qvina2_diag, qvina2_seconds) = qvina_ready.map_or_else(run_qvina, Ok)?;
        ensure_nonempty_engine("qvina2", &qvina2_poses)?;
        for (idx, pose) in qvina2_poses.iter().enumerate() {
            let pool_index = pool.len() + 1;
            let title = format!("APEX_Pose_{pool_index}_qvina2_{}", idx + 1);
            let molblock = template.render_with_title(&title, pool_index, &identity_order, &pose.coordinates)?;
            pool.push(PoolPose {
                pool_index,
                source_engine: "qvina2",
                engine_rank: idx + 1,
                native_score: pose.native_score,
                kite3_rerank_score: None,
                molblock,
            });
        }
        search_budget.insert("qvina2", serde_json::json!({
            "implementation": "apex_vina::qvina::search",
            "upstream_ref": "QVina_2.1@0d064d4760f231ca8acec22e3cea63daa25879de",
            "input_preparation": if vina_pdbqt.is_some() { "prepared_pdbqt" } else { "rust_raw" },
            "seed": seed,
            "pose_count": qvina2_poses.len(),
            "elapsed_seconds": qvina2_seconds,
            "settings": qvina2_diag
        }));
        progress.done();
    }

    if engines.contains(&"gnina") {
        if !parallel_search {
            progress.show("GNINA search and refinement");
        }
        let gnina_begin = pool.len();
        let (gnina_pool, gnina_seconds) = gnina_ready.map_or_else(run_gnina, Ok)?;
        let mut preselection = None;
        let gnina_diag = match gnina_pool {
            GninaPool::Prepared(original) => {
                preselection = Some(serde_json::json!({
                    "elapsed_seconds": original.cnn_seconds,
                    "pose_workers": original.cnn_pose_workers,
                    "candidate_count": original.refined.len(),
                }));
                for (idx, &selected) in original.selected.iter().enumerate() {
                    let pose = &original.refined[selected];
                    let pool_index = pool.len() + 1;
                    let title = format!("APEX_Pose_{pool_index}_gnina_{}", idx + 1);
                    let mut molblock = crate::gnina_original::molblock(&original.template, &pose.coordinates, &title, &[]);
                    molblock.truncate(molblock.len() - "$$$$\n".len());
                    pool.push(PoolPose {
                        pool_index,
                        source_engine: "gnina",
                        engine_rank: idx + 1,
                        native_score: pose.energy.into(),
                        kite3_rerank_score: None,
                        molblock,
                    });
                }
                original.diagnostics
            }
            GninaPool::Raw(gnina) => {
                for (idx, pose) in gnina.ordered.iter().enumerate() {
                    let pool_index = pool.len() + 1;
                    let title = format!("APEX_Pose_{pool_index}_gnina_{}", idx + 1);
                    let coords64 = f32_coords_to_f64(&pose.coordinates);
                    let molblock = template.render_with_title(&title, pool_index, &identity_order, &coords64)?;
                    pool.push(PoolPose {
                        pool_index,
                        source_engine: "gnina",
                        engine_rank: idx + 1,
                        native_score: pose.minimized_affinity,
                        kite3_rerank_score: None,
                        molblock,
                    });
                }
                serde_json::from_str(&gnina.diagnostics)
                    .map_err(|e| format!("apex engine gnina diagnostics: {e}"))?
            }
        };
        let gnina_count = pool.len() - gnina_begin;
        ensure_nonempty_engine("gnina", &pool[gnina_begin..])?;
        search_budget.insert("gnina", serde_json::json!({
            "implementation": if reference_ligands.is_some() { "gnina_original::pipeline" } else { "gnina_cpu::search" },
            "upstream_ref": "gnina-v1.3.3@6fe1ce2bb9c35c8067de9f49bb9169857dfbad70",
            "receptor_preparation": if vina_pdbqt.is_some() { "prepared_pdbqt" } else { "rust_raw" },
            "seed": seed,
            "pose_count": gnina_count,
            "elapsed_seconds": gnina_seconds,
            "cnn_preselection": preselection,
            "settings": gnina_diag
        }));
        progress.done();
    }

    if engines.contains(&"kite_ga") {
        progress.show("KITE-GA search");
        // 4. KITE-GA physical search (`apex_ga`, Jones 1997 island GA + grid ChemPLP + Nelder-Mead polish)
        let ga_settings = apex_ga::GaSettings {
            n_runs: KITE_GA_RUNS,
            threads: resources::ga_workers(workers, KITE_GA_RUNS),
            ..apex_ga::GaSettings::default()
        };
        let t_ga = Instant::now();
        let ga_query = reference_ligands.map(|[_, ga]| raw::read_text(ga)).transpose()?;
        let standalone_topology;
        let topology = match &kite3_topology {
            Some(topology) => topology,
            None => {
                standalone_topology = kite3_search::io::load_ligand_from_sdf(ligand)?;
                &standalone_topology
            }
        };
        let symmetry_maps = crate::ga_symmetry::ligand_maps(&ligand_input, topology, ga_query.as_deref())
            .map_err(|e| format!("apex engine kite_ga could not map ligand symmetry: {e}"))?;
        let ga_report = match &ga_query {
            Some(query) => {
                let rec = ga_receptor_pdbqt.ok_or("reference KITE-GA requires prepared receptor PDBQT")?;
                let [_, ligand_tree] = vina_pdbqt.ok_or("reference KITE-GA requires prepared ligand PDBQT")?;
                apex_ga::search_archived_mmff94(
                    &raw::read_text(rec)?, query, &raw::read_text(ligand_tree)?,
                    &apex_ga::parse_box_json(&raw::read_text(bounds)?)?,
                    u64::from(seed), &ga_settings, &symmetry_maps,
                )
            }
            None => apex_ga::search_mmff94_files(
                ga_receptor_pdbqt.unwrap_or(receptor), ligand, bounds, u64::from(seed), &ga_settings,
                ga_receptor_pdbqt.is_some(), &symmetry_maps,
            ),
        }.map_err(|e| format!("apex engine kite_ga failed: {e}"))?;
        let kite_ga_seconds = t_ga.elapsed().as_secs_f64();
        ensure_nonempty_engine("kite_ga", &ga_report.poses)?;
        let ga_template = ga_query.as_deref().map(|sdf| PoseTemplate::parse(sdf, true)).transpose()?;
        let ga_template = ga_template.as_ref().unwrap_or(&template);
        let ga_order: Vec<_> = (0..ga_template.atom_count()).collect();
        for (idx, pose) in ga_report.poses.iter().enumerate() {
            let pool_index = pool.len() + 1;
            let title = format!("APEX_Pose_{pool_index}_kite_ga_{}", idx + 1);
            let molblock = ga_template.render_with_title(&title, pool_index, &ga_order, &pose.coordinates)?;
            pool.push(PoolPose {
                pool_index,
                source_engine: "kite_ga",
                engine_rank: idx + 1,
                native_score: pose.native_score,
                kite3_rerank_score: None,
                molblock,
            });
        }
        search_budget.insert("kite_ga", serde_json::json!({
            "implementation": "apex_ga::motor_a_chemplp_mmff94",
            "receptor_preparation": if ga_receptor_pdbqt.is_some() { "archived_pdbqt" } else { "raw_pdb" },
            "symmetry_maps": symmetry_maps,
            "seed": u64::from(seed),
            "pose_count": ga_report.poses.len(),
            "elapsed_seconds": kite_ga_seconds,
            "grid_seconds": ga_report.grid_seconds,
            "ga_seconds": ga_report.ga_seconds,
            "candidate_count": ga_report.candidate_count,
            "settings": {
                "n_runs": ga_settings.n_runs,
                "n_islands": ga_settings.n_islands,
                "pop": ga_settings.pop,
                "n_ops": ga_settings.n_ops,
                "p_cross": ga_settings.p_cross,
                "p_mut": ga_settings.p_mut,
                "p_migr": ga_settings.p_migr,
                "sel_pressure": ga_settings.sel_pressure,
                "niche_rmsd_A": ga_settings.niche_rmsd,
                "n_keep": ga_settings.n_keep,
                "polish_evals": ga_settings.polish_evals,
                "threads": ga_settings.threads,
                "cluster_rmsd_A": ga_settings.cluster_rmsd,
                "max_poses": ga_settings.max_poses
            }
        }));
        progress.done();
    }

    if engines.contains(&"kite2") {
        let Some(gen_fn) = extra_generator.as_mut() else {
            return Err("mode apex+ requires in-process Boltz-2 diffusion (use kite-apex-plus-aff)".into());
        };
        progress.show("Boltz-2 RePaint diffusion (kite2)");
        match gen_fn(receptor, ligand, orig_bounds, seed) {
            Ok(ext) => {
                let raw_valid_count = ext.poses.len();
                let mut accepted_count = 0usize;
                let mut dropped_cnn_typing = Vec::new();
                for p in &ext.poses {
                    let next_pool_index = pool.len() + 1;
                    let title = format!("APEX_Pose_{next_pool_index}_{}_{}", ext.engine_name, p.engine_rank);
                    let molblock =
                        template.render_with_title(&title, next_pool_index, &identity_order, &p.coords_orig_order)?;
                    match raw::validate_pose_molblock(&molblock, reference_ligands.is_some()) {
                        Ok(()) => {
                            pool.push(PoolPose {
                                pool_index: next_pool_index,
                                source_engine: ext.engine_name,
                                engine_rank: p.engine_rank,
                                native_score: p.native_score,
                                kite3_rerank_score: None,
                                molblock,
                            });
                            accepted_count += 1;
                        }
                        Err(reason) => {
                            eprintln!(
                                "Warning: dropping kite2 pose #{} failing CNN protonation/typing ({reason})",
                                p.engine_rank
                            );
                            dropped_cnn_typing.push(serde_json::json!({
                                "engine_rank": p.engine_rank,
                                "reason": reason,
                            }));
                        }
                    }
                }
                if accepted_count == 0 {
                    if pool.is_empty() {
                        ensure_nonempty_engine(ext.engine_name, &[] as &[u8])?;
                    } else {
                        eprintln!(
                            "Warning: kite2 produced 0 usable poses (raw_valid={}, dropped_typing={}); falling back to {}-pose physical pool",
                            raw_valid_count,
                            dropped_cnn_typing.len(),
                            pool.len()
                        );
                    }
                }
                search_budget.insert(ext.engine_name, serde_json::json!({
                    "implementation": "boltz2_repaint_atom_diffusion_pure_rust_ptx",
                    "seed": u64::from(seed),
                    "pose_count": accepted_count,
                    "raw_valid_pose_count": raw_valid_count,
                    "dropped_cnn_typing_count": dropped_cnn_typing.len(),
                    "dropped_cnn_typing": dropped_cnn_typing,
                    "fallback_to_physical_pool": accepted_count == 0,
                    "elapsed_seconds": ext.elapsed_seconds,
                    "diagnostics": ext.diagnostics,
                }));
            }
            Err(err) => {
                let fatal_hw = pool.is_empty()
                    || err.contains("CUDA")
                    || err.contains("weights")
                    || err.contains("KAFF")
                    || err.contains("KITEPK");
                if fatal_hw {
                    return Err(err);
                }
                eprintln!(
                    "Warning: kite2 diffusion skipped ({err}); falling back to {}-pose physical pool",
                    pool.len()
                );
                search_budget.insert("kite2", serde_json::json!({
                    "implementation": "boltz2_repaint_atom_diffusion_pure_rust_ptx",
                    "seed": u64::from(seed),
                    "pose_count": 0,
                    "raw_valid_pose_count": 0,
                    "fallback_to_physical_pool": true,
                    "skip_reason": err,
                }));
            }
        }
        progress.done();
    }

    let search_seconds = search_start.elapsed().as_secs_f64();

    let cnn_start = Instant::now();
    let combined_sdf = pool
        .iter()
        .map(|p| p.molblock.as_str())
        .collect::<Vec<_>>()
        .join("$$$$\n")
        + "$$$$\n";

    #[cfg(feature = "benchmark-controls")]
    if pool_only {
        let sources: Vec<_> = pool.iter().map(|pose| pose.source_engine).collect();
        let record = serde_json::json!({
            "status": "complete",
            "operation": "benchmark-pool",
            "profile": profile.name(),
            "seed": seed,
            "engines_executed": engines,
            "parallel_qvina2_gnina": parallel_search,
            "pose_count": pool.len(),
            "pose_sources": sources,
            "search_seconds": search_seconds,
        });
        return crate::write_output(output, |poses, run| {
            fs::write(poses, &combined_sdf).map_err(|e| e.to_string())?;
            fs::write(run, serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())
        });
    }

    // All selected engines use the same final three-CNN ranking.
    progress.show("Scoring poses with three CNNs");
    let score_pool = |models: &mut Ensemble| {
        raw::score_with_progress(
            &receptor_atoms, &combined_sdf, "dock", reference_ligands.is_some(),
            models, workers, |done, total| progress.poses(done, total),
        )
    };
    let (mut models, mut cuda_fallback) = match cuda_models {
        Some(ready) => ready,
        None => {
            let ready = Ensemble::load_for(options.device).map_err(|e| format!("{e:#}"))?;
            if let Some(reason) = &ready.1 {
                eprintln!("CUDA unavailable. Scoring the complete pool on CPU. {reason}");
            }
            ready
        }
    };
    let cnn_batch = match score_pool(&mut models) {
        Err(error) if options.device == Device::Auto && models.device() == "cuda" => {
            eprintln!("CUDA scoring failed. Recomputing the complete pool on CPU. {error}");
            cuda_fallback = Some(error);
            drop(models);
            models = Ensemble::load().map_err(|e| format!("{e:#}"))?;
            score_pool(&mut models)?
        }
        result => result?,
    };
    let cnn_device = models.device();
    drop(models);
    progress.done();
    progress.show("Ranking poses");
    let cnn_seconds = cuda_preload_seconds + cnn_start.elapsed().as_secs_f64();
    let scores = &cnn_batch.cases[0].poses;
    if scores.len() != pool.len() {
        return Err(format!(
            "pose count changed during CNN scoring: pool={} scored={}",
            pool.len(),
            scores.len()
        ));
    }

    let mut order: Vec<usize> = (0..pool.len()).collect();
    order.sort_by(|&i, &j| {
        parity::ensemble(&scores[j])
            .total_cmp(&parity::ensemble(&scores[i]))
            .then_with(|| i.cmp(&j))
    });

    let &top1_index = order.first().ok_or("no ranked docking poses")?;
    let scored_pose_count = order.len();
    let exported_pose_count = options.output_poses.count(scored_pose_count);
    let exported = &order[..exported_pose_count];

    let mut sdf = String::new();
    let mut text_rows = String::new();
    let affinity_columns = parity::MODELS.map(|model| format!("cnn_affinity_{model}_pk"));
    let mut csv = format!(
        "rank,engine,engine_rank,cnn_score,{},cnn_affinity_pk,{}\n",
        parity::MODELS.join(","), affinity_columns.join(",")
    );
    let mut ranked_poses_json = Vec::with_capacity(exported_pose_count);
    for (rank_idx, &i) in exported.iter().enumerate() {
        let entry = &pool[i];
        let cnn_rank = rank_idx + 1;
        let ens = parity::ensemble(&scores[i]);
        let engine = entry.source_engine;
        let engine_rank = entry.engine_rank;
        let [dense, dense_pt, crossdock] = scores[i].scores;
        let affinities = scores[i].affinities_pk.ok_or("CNN affinity missing from docking result")?;
        let mean_affinity = (affinities.iter().map(|&value| f64::from(value)).sum::<f64>() / 3.0) as f32;
        let [aff_dense, aff_dense_pt, aff_crossdock] = affinities;
        writeln!(text_rows, "{cnn_rank:>4}  {engine:<10}  {engine_rank:>11}  {ens:>9.4}  {mean_affinity:>9.3}").unwrap();
        writeln!(csv, "{cnn_rank},{engine},{engine_rank},{ens},{dense},{dense_pt},{crossdock},{mean_affinity},{aff_dense},{aff_dense_pt},{aff_crossdock}").unwrap();
        sdf.push_str(&entry.molblock);
        writeln!(
            sdf,
            ">  <KITE3_SOURCE_ENGINE>\n{}\n\n>  <KITE3_ENGINE_RANK>\n{}\n\n>  <KITE3_NATIVE_SCORE>\n{:.5}\n\n>  <KITE3_NATIVE_RANK>\n{}\n\n>  <KITE3_SCORE>\n{:.4}\n",
            entry.source_engine,
            entry.engine_rank,
            entry.native_score,
            entry.pool_index,
            entry.native_score,
        )
        .unwrap();
        if let Some(rr) = entry.kite3_rerank_score {
            writeln!(sdf, ">  <KITE3_RERANK_SCORE>\n{rr:.4}\n").unwrap();
        }
        writeln!(
            sdf,
            ">  <KITE3_CNN_RANK>\n{cnn_rank}\n\n>  <CNNscore>\n{ens}\n\n>  <CNNaffinity>\n{mean_affinity}\n"
        )
        .unwrap();
        for (model, score) in parity::MODELS.iter().zip(scores[i].scores) {
            writeln!(sdf, ">  <CNNscore_{model}>\n{score}\n").unwrap();
        }
        sdf.push_str("$$$$\n");

        ranked_poses_json.push(serde_json::json!({
            "cnn_rank": cnn_rank,
            "pool_index": entry.pool_index,
            "source_engine": entry.source_engine,
            "engine_rank": entry.engine_rank,
            "native_score": entry.native_score,
            "cnn_score": ens,
            "cnn_affinity_pk": mean_affinity,
            "model_affinities_pk": {
                parity::MODELS[0]: aff_dense,
                parity::MODELS[1]: aff_dense_pt,
                parity::MODELS[2]: aff_crossdock,
            },
            "model_scores": {
                parity::MODELS[0]: scores[i].scores[0],
                parity::MODELS[1]: scores[i].scores[1],
                parity::MODELS[2]: scores[i].scores[2],
            }
        }));
    }

    // Retain source order and original pool indices, including for full-pool exports.
    let mut exported_sources = exported.to_vec();
    exported_sources.sort_unstable();
    let pool_sources_json: Vec<_> = exported_sources
        .iter()
        .map(|&i| {
            let p = &pool[i];
            serde_json::json!({
                "pool_index": p.pool_index,
                "source_engine": p.source_engine,
                "engine_rank": p.engine_rank,
                "native_score": p.native_score,
            })
        })
        .collect();

    let engine_names_for_counts: &[&str] = if engines.contains(&"kite2") {
        &Profile::ENGINES_PLUS
    } else {
        &Profile::ENGINES
    };
    let pose_counts: std::collections::BTreeMap<_, _> = engine_names_for_counts
        .iter()
        .map(|&name| (name, pool.iter().filter(|pose| pose.source_engine == name).count()))
        .collect();
    let top1 = &pool[top1_index];
    let top1_score = parity::ensemble(&scores[top1_index]);
    let top1_affinity = ranked_poses_json[0]["cnn_affinity_pk"].as_f64().ok_or("Top1 affinity missing")?;

    // Build Physically-Anchored Hybrid Candidate Pool (`hybrid_candidates.sdf`, up to 8 distinct poses):
    //   Slot 1 (`physical_anchor`): lowest physical ΔG `qvina2` pose (fallback: lowest ΔG `gnina`, then `kite3 #1`, then `top1_index`)
    //   Slot 2 (`cnn_top1`): highest 3-CNN ensemble pose distinct (>= 0.15 Å heavy-atom RMSD) from Slot 1
    //   Slot 3 (`diffusion_or_alt_champion`): highest 3-CNN `kite2` diffusion pose (in `apex+`) or diverse engine champion (>= 0.15 Å)
    //   Slots 4..8: next distinct 3-CNN ranked poses (>= 0.15 Å)
    let mut cnn_rank_of_pool = vec![0usize; pool.len()];
    for (rk0, &pidx) in order.iter().enumerate() {
        cnn_rank_of_pool[pidx] = rk0 + 1;
    }
    let pool_heavy_coords: Vec<Vec<[f64; 3]>> = pool
        .iter()
        .map(|p| molblock_heavy_coords(&p.molblock))
        .collect();

    let phys_anchor_idx = pool
        .iter()
        .enumerate()
        .filter(|(_, p)| p.source_engine == "qvina2")
        .min_by(|(_, a), (_, b)| {
            a.native_score
                .total_cmp(&b.native_score)
                .then_with(|| a.engine_rank.cmp(&b.engine_rank))
        })
        .or_else(|| {
            pool.iter()
                .enumerate()
                .filter(|(_, p)| p.source_engine == "gnina")
                .min_by(|(_, a), (_, b)| {
                    a.native_score
                        .total_cmp(&b.native_score)
                        .then_with(|| a.engine_rank.cmp(&b.engine_rank))
                })
        })
        .or_else(|| {
            pool.iter()
                .enumerate()
                .find(|(_, p)| p.source_engine == "kite3" && p.engine_rank == 1)
        })
        .map(|(idx, _)| idx)
        .unwrap_or(top1_index);

    let phys_anchor_cnn_score = parity::ensemble(&scores[phys_anchor_idx]);
    let anchor_gate_passed =
        phys_anchor_cnn_score >= kite_affinity_core::HYBRID_ANCHOR_MIN_CNN_SCORE;

    let mut v1_picks: Vec<(usize, &'static str)> = vec![(phys_anchor_idx, "physical_anchor")];
    let is_distinct = |cand: usize, picks: &[(usize, &'static str)]| -> bool {
        picks.iter().all(|&(prev, _)| {
            prev != cand
                && coords_rmsd_f64(&pool_heavy_coords[prev], &pool_heavy_coords[cand]) >= 0.15
        })
    };

    if let Some(&cnn_idx) = order.iter().find(|&&idx| is_distinct(idx, &v1_picks)) {
        v1_picks.push((cnn_idx, "cnn_top1"));
    }

    let mut added_slot3 = false;
    if engines.contains(&"kite2")
        && !v1_picks
            .iter()
            .any(|&(idx, _)| pool[idx].source_engine == "kite2")
    {
        if let Some(&k2_idx) = order
            .iter()
            .find(|&&idx| pool[idx].source_engine == "kite2" && is_distinct(idx, &v1_picks))
        {
            v1_picks.push((k2_idx, "kite2_diffusion_champion"));
            added_slot3 = true;
        }
    }
    if !added_slot3 {
        if let Some(&div_idx) = order.iter().find(|&&idx| {
            is_distinct(idx, &v1_picks)
                && !v1_picks
                    .iter()
                    .any(|&(p, _)| pool[p].source_engine == pool[idx].source_engine)
                && (top1_score - parity::ensemble(&scores[idx])) <= 0.08
        }) {
            v1_picks.push((div_idx, "diverse_engine_champion"));
            added_slot3 = true;
        }
    }
    if !added_slot3 {
        if let Some(&nxt) = order.iter().find(|&&idx| is_distinct(idx, &v1_picks)) {
            v1_picks.push((nxt, "cnn_next_distinct"));
        }
    }
    for &idx in &order {
        if v1_picks.len() >= 8 {
            break;
        }
        if is_distinct(idx, &v1_picks) {
            v1_picks.push((idx, "cnn_pool_extension"));
        }
    }

    // Symmetric Dual-Gated Hybrid v2 (`hybrid_candidates.sdf`):
    // - Uses a single calibrated GNINA plausibility gate (`HYBRID_ANCHOR_MIN_CNN_SCORE = 0.50`) for BOTH
    //   the physical anchor (`qvina2#1`) and optional generative diffusion poses (`kite2#1`).
    // - When `CNNscore(qvina2#1) >= 0.50` (`anchor_gate_passed == true`), uses physical-basin pool (`qvina2#1`,
    //   `cnn_top1`, and `kite2_diffusion_champion` if `CNNscore(kite2#1) >= 0.50`, else diverse physical/CNN champion).
    // - When `CNNscore(qvina2#1) < 0.50`, switches to multi-engine `CNN Top-K` rescue (`order[0..2]` +
    //   `cnn_rescue_kite2_champion` only if `CNNscore(kite2#1) >= 0.50`, else `order[2]`).
    let gate_min = kite_affinity_core::HYBRID_ANCHOR_MIN_CNN_SCORE;
    let kite2_passes_gate = |idx: usize| -> bool {
        pool[idx].source_engine == "kite2" && parity::ensemble(&scores[idx]) >= gate_min
    };
    let non_rejected_kite2 = |idx: usize| -> bool {
        pool[idx].source_engine != "kite2" || parity::ensemble(&scores[idx]) >= gate_min
    };
    let best_kite2_pool_idx = order
        .iter()
        .copied()
        .find(|&idx| pool[idx].source_engine == "kite2");

    let hybrid_picks: Vec<(usize, &'static str)> = if anchor_gate_passed {
        if !engines.contains(&"kite2") {
            v1_picks.clone()
        } else {
            let mut gp: Vec<(usize, &'static str)> = vec![(phys_anchor_idx, "physical_anchor")];
            if let Some(&cnn_idx) = order
                .iter()
                .find(|&&idx| non_rejected_kite2(idx) && is_distinct(idx, &gp))
                .or_else(|| order.iter().find(|&&idx| is_distinct(idx, &gp)))
            {
                gp.push((cnn_idx, "cnn_top1"));
            }
            let mut slot3_ok = false;
            if !gp.iter().any(|&(idx, _)| pool[idx].source_engine == "kite2") {
                if let Some(&k2_idx) = order
                    .iter()
                    .find(|&&idx| kite2_passes_gate(idx) && is_distinct(idx, &gp))
                {
                    gp.push((k2_idx, "kite2_diffusion_champion"));
                    slot3_ok = true;
                }
            }
            if !slot3_ok {
                if let Some(&div_idx) = order.iter().find(|&&idx| {
                    non_rejected_kite2(idx)
                        && is_distinct(idx, &gp)
                        && !gp
                            .iter()
                            .any(|&(p, _)| pool[p].source_engine == pool[idx].source_engine)
                        && (top1_score - parity::ensemble(&scores[idx])) <= 0.08
                }) {
                    gp.push((div_idx, "diverse_engine_champion"));
                    slot3_ok = true;
                }
            }
            if !slot3_ok {
                if let Some(&nxt) = order
                    .iter()
                    .find(|&&idx| non_rejected_kite2(idx) && is_distinct(idx, &gp))
                    .or_else(|| order.iter().find(|&&idx| is_distinct(idx, &gp)))
                {
                    gp.push((nxt, "cnn_next_distinct"));
                }
            }
            for &idx in &order {
                if gp.len() >= 8 {
                    break;
                }
                if non_rejected_kite2(idx) && is_distinct(idx, &gp) {
                    gp.push((idx, "cnn_pool_extension"));
                }
            }
            gp
        }
    } else {
        let mut rescue: Vec<(usize, &'static str)> = Vec::with_capacity(8);
        for &idx in &order {
            if rescue.len() >= 2 {
                break;
            }
            if non_rejected_kite2(idx) {
                let role = if rescue.is_empty() {
                    "cnn_rescue_top1"
                } else {
                    "cnn_rescue_top2"
                };
                rescue.push((idx, role));
            }
        }
        let mut slot3_filled = false;
        if engines.contains(&"kite2")
            && !rescue
                .iter()
                .any(|&(idx, _)| pool[idx].source_engine == "kite2")
        {
            if let Some(&k2_idx) = order.iter().find(|&&idx| {
                kite2_passes_gate(idx) && !rescue.iter().any(|&(p, _)| p == idx)
            }) {
                rescue.push((k2_idx, "cnn_rescue_kite2_champion"));
                slot3_filled = true;
            }
        }
        if !slot3_filled {
            if let Some(&i2) = order
                .iter()
                .find(|&&idx| non_rejected_kite2(idx) && !rescue.iter().any(|&(p, _)| p == idx))
                .or_else(|| order.iter().find(|&&idx| !rescue.iter().any(|&(p, _)| p == idx)))
            {
                rescue.push((i2, "cnn_rescue_top3"));
            }
        }
        for &idx in &order {
            if rescue.len() >= 8 {
                break;
            }
            if non_rejected_kite2(idx) && !rescue.iter().any(|&(p, _)| p == idx) {
                rescue.push((idx, "cnn_rescue_extension"));
            }
        }
        rescue
    };

    let render_candidate_list =
        |picks: &[(usize, &'static str)], ref_anchor_idx: usize| -> Result<(String, Vec<serde_json::Value>), String> {
            let mut out_sdf = String::new();
            let mut out_json = Vec::with_capacity(picks.len());
            for (slot0, &(pidx, role)) in picks.iter().enumerate() {
                let slot = slot0 + 1;
                let entry = &pool[pidx];
                let cnn_rank = cnn_rank_of_pool[pidx];
                let ens = parity::ensemble(&scores[pidx]);
                let affinities = scores[pidx]
                    .affinities_pk
                    .ok_or("CNN affinity missing from docking result")?;
                let mean_aff =
                    (affinities.iter().map(|&v| f64::from(v)).sum::<f64>() / 3.0) as f32;
                let rmsd_anchor = if pidx == ref_anchor_idx {
                    0.0
                } else {
                    coords_rmsd_f64(&pool_heavy_coords[ref_anchor_idx], &pool_heavy_coords[pidx])
                };

                let custom_title = format!(
                    "HYBRID_Slot_{slot}_{role}_{}_{}_cnnRank{}",
                    entry.source_engine, entry.engine_rank, cnn_rank
                );
                if let Some(nl) = entry.molblock.find('\n') {
                    out_sdf.push_str(&custom_title);
                    out_sdf.push_str(&entry.molblock[nl..]);
                } else {
                    out_sdf.push_str(&entry.molblock);
                }
                writeln!(
                    out_sdf,
                    ">  <KITE3_HYBRID_SLOT>\n{slot}\n\n>  <KITE3_HYBRID_ROLE>\n{role}\n\n>  <KITE3_RMSD_TO_ANCHOR_A>\n{rmsd_anchor:.4}\n\n>  <KITE3_SOURCE_ENGINE>\n{}\n\n>  <KITE3_ENGINE_RANK>\n{}\n\n>  <KITE3_NATIVE_SCORE>\n{:.5}\n\n>  <KITE3_CNN_RANK>\n{cnn_rank}\n\n>  <CNNscore>\n{ens}\n\n>  <CNNaffinity>\n{mean_aff}\n",
                    entry.source_engine,
                    entry.engine_rank,
                    entry.native_score,
                )
                .unwrap();
                out_sdf.push_str("$$$$\n");

                out_json.push(serde_json::json!({
                    "hybrid_slot": slot,
                    "role": role,
                    "pool_index": entry.pool_index,
                    "source_engine": entry.source_engine,
                    "engine_rank": entry.engine_rank,
                    "native_score": entry.native_score,
                    "cnn_rank": cnn_rank,
                    "cnn_score": ens,
                    "cnn_affinity_pk": mean_aff,
                    "rmsd_to_physical_anchor_a": rmsd_anchor,
                }));
            }
            Ok((out_sdf, out_json))
        };

    let (hybrid_v1_sdf, v1_candidates_json) = render_candidate_list(&v1_picks, phys_anchor_idx)?;
    let (hybrid_sdf, hybrid_candidates_json) =
        render_candidate_list(&hybrid_picks, hybrid_picks[0].0)?;
    let mut phys_anchor_json = v1_candidates_json[0].clone();
    phys_anchor_json["anchor_gate_min_cnn"] =
        serde_json::json!(kite_affinity_core::HYBRID_ANCHOR_MIN_CNN_SCORE);
    phys_anchor_json["anchor_gate_passed"] = serde_json::json!(anchor_gate_passed);
    phys_anchor_json["selector_regime"] = serde_json::json!(if anchor_gate_passed {
        "physical_basin_consensus"
    } else {
        "cnn_top_k_multi_engine_rescue"
    });
    if engines.contains(&"kite2") {
        let k2_cnn = best_kite2_pool_idx.map(|idx| parity::ensemble(&scores[idx]));
        let k2_rk = best_kite2_pool_idx.map(|idx| cnn_rank_of_pool[idx]);
        phys_anchor_json["kite2_best_cnn_score"] = serde_json::json!(k2_cnn);
        phys_anchor_json["kite2_best_cnn_rank"] = serde_json::json!(k2_rk);
        phys_anchor_json["kite2_gate_passed"] =
            serde_json::json!(k2_cnn.map_or(false, |sc| sc >= gate_min));
    }

    progress.done();
    progress.show("Writing results and citations");
    let references = citations::for_dock(&engines);
    let please_cite = citations::format(&references);
    let complex_pdb = complex::render(&receptor_input, &top1.molblock)?;
    crate::write_output(output, |poses_path, run_path| {
        fs::write(output.join("complex_top1.pdb"), &complex_pdb).map_err(|e| e.to_string())?;
        fs::write(output.join("CITATIONS.txt"), &please_cite).map_err(|e| e.to_string())?;
        fs::write(poses_path, &sdf).map_err(|e| e.to_string())?;
        fs::write(output.join("hybrid_candidates.sdf"), &hybrid_sdf).map_err(|e| e.to_string())?;
        fs::write(output.join("hybrid_v1_unconditional.sdf"), &hybrid_v1_sdf).map_err(|e| e.to_string())?;
        let elapsed_seconds = start.elapsed().as_secs_f64();
        let report = format!(
            "KITE Apex docking results\n\nMode        {}\nScored      {scored_pose_count} poses\nExported    {exported_pose_count} poses\nCPU budget  {workers} workers ({resource_percentage}%)\nFinal CNN   {cnn_device}\nTime        {elapsed_seconds:.1} s\nTop1        {} #{} (CNN {:.4}, affinity {top1_affinity:.3} pK)\nComplex     complex_top1.pdb\n\n{:>4}  {:<10}  {:>11}  {:>9}  {:>9}\n{}\n{text_rows}",
            profile.name(), top1.source_engine, top1.engine_rank, top1_score,
            "Rank", "Engine", "Engine rank", "CNN score", "Aff. (pK)", "-".repeat(51), resource_percentage = options.percentage
        );
        fs::write(output.join("results.txt"), report).map_err(|e| e.to_string())?;
        fs::write(output.join("results.csv"), &csv).map_err(|e| e.to_string())?;
        let record = serde_json::json!({
            "status": "complete",
            "operation": "dock",
            "citations": references,
            "citation_file": "CITATIONS.txt",
            "complex_file": "complex_top1.pdb",
            "results_text": "results.txt",
            "results_csv": "results.csv",
            "profile": profile.name(),
            "search_budget": search_budget,
            "engines_executed": engines,
            "parallel_qvina2_gnina": parallel_search,
            "seed": seed,
            "pool_pose_counts_by_engine": pose_counts,
            "pool_sources": pool_sources_json,
            "device": "cpu",
            "cnn_device": cnn_device,
            "cnn_device_requested": options.device.name(),
            "cuda_fallback_reason": cuda_fallback,
            "cnn_cpu_pose_workers": if cnn_device == "cpu" { raw::cpu_pose_workers(workers, scored_pose_count) } else { 0 },
            "cpu_workers": workers,
            "cpu_resource_percentage": options.percentage,
            "ranking": "mean-gnina-cnn-pose-score",
            "ranking_settings": {
                "models": parity::MODELS,
                "aggregation": "arithmetic_mean",
                "tie_break": "pool_index_ascending",
                "pool_deduplication_across_engines": "none",
                "voxel_grid": "28x48x48x48_0.5A_rust_dev"
            },
            "atom_typing": "rust-dev",
            "models": parity::MODELS,
            "pose_count": exported_pose_count,
            "scored_pose_count": scored_pose_count,
            "exported_pose_count": exported_pose_count,
            "ligand_torsions": ligand_torsions,
            "top1_native_rank": top1.pool_index,
            "top1_source_engine": top1.source_engine,
            "top1_engine_rank": top1.engine_rank,
            "top1_cnn_affinity_pk": top1_affinity,
            "physical_anchor": phys_anchor_json,
            "hybrid_candidates_file": "hybrid_candidates.sdf",
            "hybrid_v1_unconditional_file": "hybrid_v1_unconditional.sdf",
            "hybrid_candidates": hybrid_candidates_json,
            "hybrid_v1_candidates": v1_candidates_json,
            "ranked_poses": ranked_poses_json,
            "search_seconds": search_seconds,
            "cnn_seconds": cnn_seconds,
            "cuda_preload_seconds": cuda_preload_seconds,
            "elapsed_seconds": elapsed_seconds,
        });
        let json = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
        fs::write(run_path, json).map_err(|e| e.to_string())
    })?;
    progress.done();
    progress.show("Complete");
    println!("Scored {scored_pose_count} poses on {cnn_device}, exported {exported_pose_count} to {}", output.display());
    println!(
        "Top1 ({} #{})  |  CNN score {top1_score:.4}  |  Predicted CNN affinity {top1_affinity:.3} pK",
        top1.source_engine, top1.engine_rank
    );
    print!("\n{please_cite}");
    Ok(())
}

fn molblock_heavy_coords(mb: &str) -> Vec<[f64; 3]> {
    let lines: Vec<&str> = mb.lines().collect();
    let Some(v2k_idx) = lines.iter().position(|l| l.contains("V2000")) else {
        return Vec::new();
    };
    let Some(n_atoms) = lines[v2k_idx]
        .get(..3)
        .and_then(|s| s.trim().parse::<usize>().ok())
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(n_atoms);
    for line in lines.iter().skip(v2k_idx + 1).take(n_atoms) {
        if line.len() < 34 {
            continue;
        }
        let sym = line[31..34].trim();
        if matches!(sym, "H" | "D" | "T") {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (
            line[0..10].trim().parse::<f64>(),
            line[10..20].trim().parse::<f64>(),
            line[20..30].trim().parse::<f64>(),
        ) else {
            continue;
        };
        out.push([x, y, z]);
    }
    out
}

fn coords_rmsd_f64(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 99.9;
    }
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(pa, pb)| {
            let dx = pa[0] - pb[0];
            let dy = pa[1] - pb[1];
            let dz = pa[2] - pb[2];
            dx * dx + dy * dy + dz * dz
        })
        .sum();
    (sum_sq / (a.len() as f64)).sqrt()
}

struct PoseTemplate<'a> {
    lines: Vec<&'a str>,
    elements: Vec<&'a str>,
    mol_end: usize,
}

impl<'a> PoseTemplate<'a> {
    fn new(sdf: &'a str) -> Result<Self, String> {
        Self::parse(sdf, false)
    }

    fn parse(sdf: &'a str, keep_hydrogens: bool) -> Result<Self, String> {
        let all: Vec<_> = sdf.lines().collect();
        let record_end = all
            .iter()
            .position(|line| *line == "$$$$")
            .unwrap_or(all.len());
        if all[record_end.saturating_add(1).min(all.len())..]
            .iter()
            .any(|line| !line.trim().is_empty())
        {
            return Err("dock expects one ligand record".into());
        }
        let lines = all[..record_end].to_vec();
        let count_line = lines
            .get(3)
            .filter(|line| line.contains("V2000"))
            .ok_or("dock requires an SDF V2000 ligand")?;
        let count = count_line
            .get(..3)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&count| count > 0)
            .ok_or("invalid SDF atom count")?;
        let atoms = lines.get(4..4 + count).ok_or("truncated SDF atom block")?;
        let elements = atoms
            .iter()
            .map(|line| line.get(31..34).map(str::trim).ok_or("short SDF atom line"))
            .collect::<Result<Vec<_>, _>>()?;
        if !keep_hydrogens && elements.iter().any(|sym| matches!(*sym, "H" | "D" | "T")) {
            return Err("dock currently requires a heavy-atom SDF ligand".into());
        }
        let mol_end = lines
            .iter()
            .position(|line| line.trim_end() == "M  END")
            .filter(|&i| i >= 4 + count)
            .ok_or("SDF ligand lacks M  END")?;
        Ok(Self {
            lines,
            elements,
            mol_end,
        })
    }

    fn atom_count(&self) -> usize {
        self.elements.len()
    }

    fn original_order(&self, topology: &MoleculeTopology) -> Result<Vec<usize>, String> {
        let mut order = vec![usize::MAX; self.elements.len()];
        if topology.orig_atom_indices.len() != order.len() {
            return Err("native search atom count does not match the ligand SDF".into());
        }
        for (canonical, &original) in topology.orig_atom_indices.iter().enumerate() {
            let index = order
                .get_mut(original)
                .filter(|&&mut index| index == usize::MAX)
                .ok_or("native search did not return a bijective ligand atom map")?;
            *index = canonical;
        }
        Ok(order)
    }

    fn render(
        &self,
        native_rank: usize,
        order: &[usize],
        coords: &[[f64; 3]],
    ) -> Result<String, String> {
        let title = format!("KITE3_Pose_{native_rank}");
        self.render_with_title(&title, native_rank, order, coords)
    }

    fn render_with_title(
        &self,
        title: &str,
        pose_label: usize,
        order: &[usize],
        coords: &[[f64; 3]],
    ) -> Result<String, String> {
        if coords.len() != self.elements.len() || order.len() != self.elements.len() {
            return Err(format!(
                "pose {pose_label} has an invalid atom count (got {}, expected {})",
                coords.len(),
                self.elements.len()
            ));
        }
        let mut sdf = format!("{title}\n  KITE3_RS          3D\n\n{}\n", self.lines[3]);
        for (line, &i) in self.lines[4..4 + order.len()].iter().zip(order) {
            let [x, y, z] = coords[i];
            let xyz = format!("{x:10.4}{y:10.4}{z:10.4}");
            if xyz.len() != 30 || !coords[i].iter().all(|value| value.is_finite()) {
                return Err(format!(
                    "pose {pose_label} has coordinates outside the SDF range"
                ));
            }
            writeln!(sdf, "{xyz}{}", &line[30..]).unwrap();
        }
        for line in &self.lines[4 + order.len()..=self.mol_end] {
            writeln!(sdf, "{line}").unwrap();
        }
        Ok(sdf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_pose_coordinates_preserve_the_original_molblock() {
        let sdf = concat!(
            "Ligand\n  Test\n\n",
            "  2  1  0  0  0  0  0  0  0  0999 V2000\n",
            "    0.0000    0.0000    0.0000 N   0  0  1  0  0  0\n",
            "    1.5000    0.0000    0.0000 C   0  0  0  0  0  0\n",
            "  1  2  1  1  0  0  0\nM  CHG  1   1   1\nM  END\n",
            ">  <INPUT_SCORE>\n0.2\n\n$$$$\n",
        );
        let pose = PoseTemplate::new(sdf)
            .unwrap()
            .render(2, &[1, 0], &[[3.0, 0.0, 0.0], [4.5, 0.0, 0.0]])
            .unwrap();
        let lines: Vec<_> = pose.lines().collect();
        assert_eq!(&lines[4][..10], "    4.5000");
        assert_eq!(&lines[5][..10], "    3.0000");
        assert_eq!(&lines[4][30..], &sdf.lines().nth(4).unwrap()[30..]);
        assert_eq!(
            &lines[6..],
            &["  1  2  1  1  0  0  0", "M  CHG  1   1   1", "M  END"]
        );
    }

    #[test]
    fn empty_engine_arm_is_rejected_loudly() {
        let empty: Vec<u8> = Vec::new();
        let err = ensure_nonempty_engine("qvina2", &empty).unwrap_err();
        assert!(err.contains("qvina2"));
        assert!(ensure_nonempty_engine("qvina2", &[1u8]).is_ok());
    }

    #[test]
    fn validate_pose_molblock_accepts_clean_geometry_and_rejects_collinear_unprotonatable_angle() {
        let clean = concat!(
            "CleanPose\n  KITE3_RS          3D\n\n",
            "  3  2  0  0  0  0  0  0  0  0999 V2000\n",
            "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0\n",
            "    1.4500    0.0000    0.0000 N   0  0  0  0  0  0\n",
            "    2.2000    1.2500    0.0000 C   0  0  0  0  0  0\n",
            "  1  2  1  0  0  0  0\n",
            "  2  3  1  0  0  0  0\n",
            "M  END\n",
        );
        assert!(raw::validate_pose_molblock(clean, false).is_ok());

        // 180-degree collinear C1 - NH - C2 reproduces the P002813 `cannot place hydrogen on atom` edge case
        let collinear_nh = concat!(
            "CollinearNH\n  KITE3_RS          3D\n\n",
            "  3  2  0  0  0  0  0  0  0  0999 V2000\n",
            "   -1.4500    0.0000    0.0000 C   0  0  0  0  0  0\n",
            "    0.0000    0.0000    0.0000 N   0  0  0  0  0  0\n",
            "    1.4500    0.0000    0.0000 C   0  0  0  0  0  0\n",
            "  1  2  1  0  0  0  0\n",
            "  2  3  1  0  0  0  0\n",
            "M  END\n",
        );
        let err = raw::validate_pose_molblock(collinear_nh, false).unwrap_err();
        assert!(err.contains("cannot place hydrogen on atom"), "unexpected error: {err}");
    }
}

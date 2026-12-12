//! Prototype 3 (`kite-apex-plus-aff`): Single-File Unified KITE Apex+ (4 Physical Engines +
//! In-Process Pure-Rust/PTX Boltz-2 RePaint AtomDiffusion + 3 GNINA ONNX CNNs + Boltz-2 Affinity)
//! (`~559 MB` single-file Q8_G32 executable sharing the deduplicated Boltz-2 Trunk).

mod p4;

use kite_apex_dock_core::{
    main_entry, ExtraEngineOutput, ExtraGeneratedPose, UnifiedCliConfig,
};
use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const EMBEDDED_PHASE4_PTX: &str = include_str!("../cuda/kernels_phase4.ptx");

fn find_weights_override_from_env() -> Option<PathBuf> {
    let args: Vec<String> = env::args().collect();
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == "--weights" {
            return Some(PathBuf::from(&args[i + 1]));
        }
    }
    None
}

fn run_standalone_apex_support(args: &[String]) -> ExitCode {
    let mut receptor: Option<PathBuf> = None;
    let mut box_path: Option<PathBuf> = None;
    let mut ligand: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut weights_path: Option<PathBuf> = None;
    let mut seed: u64 = 20261201;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--receptor" => {
                i += 1;
                receptor = args.get(i).map(PathBuf::from);
            }
            "--box" => {
                i += 1;
                box_path = args.get(i).map(PathBuf::from);
            }
            "--ligand" | "--ligands" => {
                i += 1;
                ligand = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_dir = args.get(i).map(PathBuf::from);
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    seed = v;
                } else {
                    eprintln!("KITE2: invalid --seed");
                    return ExitCode::from(2);
                }
            }
            "--weights" => {
                i += 1;
                weights_path = args.get(i).map(PathBuf::from);
            }
            other => {
                eprintln!("KITE2: unknown argument {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let (Some(rec), Some(bx), Some(lig), Some(out)) = (receptor, box_path, ligand, out_dir) else {
        eprintln!("KITE2: --receptor, --box, --ligand, and --out are required");
        return ExitCode::from(2);
    };
    let code = p4::apex_support::run_apex_support_cli(
        EMBEDDED_PHASE4_PTX,
        weights_path.as_deref(),
        &rec,
        &bx,
        &lig,
        &out,
        seed,
    );
    if code == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(code as u8)
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.first().map(String::as_str) == Some("apex-support") {
        return run_standalone_apex_support(&raw_args[1..]);
    }

    let weights_override = find_weights_override_from_env();
    let mut generator = |receptor: &Path,
                         ligand: &Path,
                         bounds: &Path,
                         seed: u32|
     -> Result<ExtraEngineOutput, String> {
        let (valid_poses, diag, elapsed_s) = p4::apex_support::generate_in_process_poses(
            EMBEDDED_PHASE4_PTX,
            weights_override.as_deref(),
            receptor,
            bounds,
            ligand,
            u64::from(seed),
        )?;
        let poses = valid_poses
            .into_iter()
            .enumerate()
            .map(|(rank_idx, (_sample_id, coords64))| ExtraGeneratedPose {
                engine_rank: rank_idx + 1,
                native_score: 0.0,
                coords_orig_order: coords64,
            })
            .collect();
        Ok(ExtraEngineOutput {
            engine_name: "kite2",
            poses,
            diagnostics: diag,
            elapsed_seconds: elapsed_s,
        })
    };

    main_entry(UnifiedCliConfig {
        bin_name: "kite-apex-plus-aff",
        product_title: "KITE Apex+ + Affinity (Prototype 3: 4 Physical + Boltz-2 Diffusion + 3 CNNs + Boltz-2 Affinity)",
        allow_apex_plus: true,
        extra_generator: Some(&mut generator),
    })
}

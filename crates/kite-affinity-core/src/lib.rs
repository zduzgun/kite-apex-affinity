pub mod auto_msa;
pub mod bundle;
pub mod canonical_aa;
pub mod canonical_ccd;
pub mod cuda_api;
pub mod docker_bridge;
pub mod engine;
pub mod featurizer;
pub mod init_stage;
pub mod kaff;
pub mod pose_io;
pub mod prng;

pub const EMBEDDED_PTX: &str = include_str!("../../../cuda/kernels.ptx");

/// Crystallographic heavy-atom same-mode binding basin radius (Å) around the Physical Anchor pose.
pub const HYBRID_BASIN_CUTOFF_A: f32 = 2.0;
/// Single-pose Boltz-2 uncertainty deadzone (log10 uM units, ~0.68 kcal/mol) before allowing an
/// out-of-basin (`> 2.0 Å`) alternative mode to contribute damped rescue credit.
pub const HYBRID_DISTANT_DEADZONE: f32 = 0.50;
/// Published GNINA 3D-CNN binary plausibility threshold (`P(RMSD <= 2.0 Å) >= 0.50`).
/// When the lowest-energy `qvina2 #1` pose scores below 0.50, `qvina2` failed to locate a plausible
/// binding mode and Gated-Hybrid v2 falls back to multi-engine (`kite_ga`/`kite3`/`gnina`/`kite2`) CNN Top-K.
pub const HYBRID_ANCHOR_MIN_CNN_SCORE: f32 = 0.50;
/// Out-of-sample validated 3-CNN affinity pK prior weight (`α = 0.12`, verified across 648 held-out
/// SP_Bench-711 series / 11,806 ligand–series pairs).
pub const HYBRID_CNN_PRIOR_ALPHA: f32 = 0.12;

use engine::Boltz2GpuEngine;
use featurizer::{
    featurize_prepared, prepare_receptor, FeaturizeConfig, ParsedLigand, PreparedReceptor,
};
use kaff::KaffStore;
use pose_io::{load_poses_universal, DockedPoseRecord, PoseMeta};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AffinityMode {
    Standard,
    Hybrid,
}

impl Default for AffinityMode {
    fn default() -> Self {
        Self::Hybrid
    }
}

impl AffinityMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "standard" | "cnn" | "max" => Ok(Self::Standard),
            "hybrid" | "physical-anchor" | "anchored" | "basin" => Ok(Self::Hybrid),
            other => Err(format!(
                "invalid --affinity-mode '{other}'; expected 'standard' or 'hybrid'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Hybrid => "hybrid",
        }
    }
}

/// Computes canonical heavy-atom 3D RMSD (Å) between two parsed ligand poses.
/// Matches atoms by Weisfeiler-Lehman canonical `name` (`C1`, `O2`, ...), falling back to index.
pub fn heavy_atom_rmsd(a: &ParsedLigand, b: &ParsedLigand) -> f32 {
    if a.atoms.is_empty() || a.atoms.len() != b.atoms.len() {
        return 99.9;
    }
    let map_b: HashMap<&str, [f32; 3]> =
        b.atoms.iter().map(|at| (at.name.as_str(), at.coords)).collect();
    let mut sum_sq = 0.0f64;
    let mut matched = 0usize;
    if map_b.len() == b.atoms.len()
        && a.atoms
            .iter()
            .all(|at| map_b.contains_key(at.name.as_str()))
    {
        for at in &a.atoms {
            let pb = map_b[at.name.as_str()];
            let dx = (at.coords[0] - pb[0]) as f64;
            let dy = (at.coords[1] - pb[1]) as f64;
            let dz = (at.coords[2] - pb[2]) as f64;
            sum_sq += dx * dx + dy * dy + dz * dz;
            matched += 1;
        }
    } else {
        for (pa, pb) in a.atoms.iter().zip(b.atoms.iter()) {
            let dx = (pa.coords[0] - pb.coords[0]) as f64;
            let dy = (pa.coords[1] - pb.coords[1]) as f64;
            let dz = (pa.coords[2] - pb.coords[2]) as f64;
            sum_sq += dx * dx + dy * dy + dz * dz;
            matched += 1;
        }
    }
    if matched == 0 {
        return 99.9;
    }
    (sum_sq / (matched as f64)).sqrt() as f32
}

#[derive(Clone, Debug, Serialize)]
pub struct PoseAffinityResult {
    pub case_id: String,
    pub pose_rank_input: usize,
    pub affinity_rank: usize,
    pub rmsd_to_anchor_a: f32,
    pub pose_meta: PoseMeta,
    pub n_atoms: usize,
    pub n_tokens: usize,
    pub n_msa: usize,
    pub msa_source: String,
    pub head1: f32,
    pub head2: f32,
    pub affinity_pred_value: f32,
    pub ranking_score: f32,
    pub prob1: f32,
    pub prob2: f32,
    pub binder_probability: f32,
    pub featurize_ms: f64,
    pub gpu_s: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct HybridConsensusSummary {
    pub selector_regime: &'static str,
    pub anchor_cnn_score: Option<f32>,
    pub anchor_gate_min_cnn: f32,
    pub anchor_gate_passed: bool,
    pub basin_cutoff_a: f32,
    pub distant_deadzone_log10: f32,
    pub anchor_input_rank: usize,
    pub anchor_title: String,
    pub anchor_s_rank: f32,
    pub anchor_p_bind: f32,
    pub basin_best_input_rank: usize,
    pub basin_best_title: String,
    pub basin_max_s_rank: f32,
    pub basin_mean_s_rank: f32,
    pub n_poses_in_basin: usize,
    pub max_distant_s_rank: Option<f32>,
    pub distant_rescue_credit: f32,
    pub naive_top_k_max_s_rank: f32,
    pub decoy_inflation_suppressed: f32,
    /// Primary 100% pure Boltz-2 Gated-Hybrid ranking score (`-log10 uM` scale):
    /// - When `anchor_gate_passed` (`CNNscore(qvina2#1) >= 0.50` or external Vina):
    ///   `0.5 * (s_anchor + s_basin_max) + 0.5 * max(0, s_distant_max - s_basin_max - 0.50)`.
    /// - When `!anchor_gate_passed` (`CNNscore(qvina2#1) < 0.50`):
    ///   multi-engine `CNN Top-K` rescue (`naive_top_k_max_s_rank`).
    pub hybrid_s_rank: f32,
    pub hybrid_y_hat_log10_um: f32,
    /// Pure Boltz-2 thermodynamic pK (`6.0 + hybrid_s_rank`, immune to CNN anti-correlation).
    pub hybrid_boltz_pk: f32,
    /// Optional prior-blended pK (`0.88*(6+hybrid_s_rank) + 0.12*cnn_top1_pk`).
    pub hybrid_pk: f32,
    pub cnn_top1_pk_prior: Option<f32>,
}

/// Backwards-compatible wrapper around `compute_gated_hybrid_consensus` when no CNN anchor score is supplied.
pub fn compute_hybrid_consensus(
    results: &[PoseAffinityResult],
    cnn_top1_pk_prior: Option<f32>,
) -> HybridConsensusSummary {
    compute_gated_hybrid_consensus(results, cnn_top1_pk_prior, None)
}

/// Computes the Confidence-Gated Physically-Anchored Hybrid Consensus summary (`Gated-Hybrid v2`).
pub fn compute_gated_hybrid_consensus(
    results: &[PoseAffinityResult],
    cnn_top1_pk_prior: Option<f32>,
    anchor_cnn_score: Option<f32>,
) -> HybridConsensusSummary {
    let anchor = results
        .iter()
        .find(|r| r.pose_rank_input == 1)
        .unwrap_or(&results[0]);

    let anchor_gate_passed = match anchor_cnn_score {
        Some(cnn_s) if cnn_s.is_finite() => cnn_s >= HYBRID_ANCHOR_MIN_CNN_SCORE,
        _ => !anchor.pose_meta.title.contains("_cnn_rescue_"),
    };
    let selector_regime = if anchor_gate_passed {
        "physical_basin_consensus"
    } else {
        "cnn_top_k_multi_engine_rescue"
    };

    let mut basin_best = anchor;
    let mut n_in_basin = 0usize;
    let mut max_distant: Option<f32> = None;
    let mut naive_max = anchor.ranking_score;

    for r in results {
        if r.ranking_score > naive_max {
            naive_max = r.ranking_score;
        }
        if r.rmsd_to_anchor_a <= HYBRID_BASIN_CUTOFF_A {
            n_in_basin += 1;
            if r.ranking_score > basin_best.ranking_score {
                basin_best = r;
            }
        } else {
            max_distant = Some(match max_distant {
                Some(cur) => cur.max(r.ranking_score),
                None => r.ranking_score,
            });
        }
    }

    let basin_mean = 0.5 * (anchor.ranking_score + basin_best.ranking_score);
    let distant_rescue = match max_distant {
        Some(sd) => 0.5 * (sd - basin_best.ranking_score - HYBRID_DISTANT_DEADZONE).max(0.0),
        None => 0.0,
    };
    let hybrid_s_rank = if anchor_gate_passed {
        basin_mean + distant_rescue
    } else {
        naive_max
    };
    let boltz_pk = 6.0 + hybrid_s_rank;
    let hybrid_pk = match cnn_top1_pk_prior {
        Some(cnn_pk) if cnn_pk.is_finite() => {
            (1.0 - HYBRID_CNN_PRIOR_ALPHA) * boltz_pk + HYBRID_CNN_PRIOR_ALPHA * cnn_pk
        }
        _ => boltz_pk,
    };

    HybridConsensusSummary {
        selector_regime,
        anchor_cnn_score,
        anchor_gate_min_cnn: HYBRID_ANCHOR_MIN_CNN_SCORE,
        anchor_gate_passed,
        basin_cutoff_a: HYBRID_BASIN_CUTOFF_A,
        distant_deadzone_log10: HYBRID_DISTANT_DEADZONE,
        anchor_input_rank: anchor.pose_rank_input,
        anchor_title: anchor.pose_meta.title.clone(),
        anchor_s_rank: anchor.ranking_score,
        anchor_p_bind: anchor.binder_probability,
        basin_best_input_rank: basin_best.pose_rank_input,
        basin_best_title: basin_best.pose_meta.title.clone(),
        basin_max_s_rank: basin_best.ranking_score,
        basin_mean_s_rank: basin_mean,
        n_poses_in_basin: n_in_basin.max(1),
        max_distant_s_rank: max_distant,
        distant_rescue_credit: if anchor_gate_passed { distant_rescue } else { 0.0 },
        naive_top_k_max_s_rank: naive_max,
        decoy_inflation_suppressed: (naive_max - hybrid_s_rank).max(0.0),
        hybrid_s_rank,
        hybrid_y_hat_log10_um: -hybrid_s_rank,
        hybrid_boltz_pk: boltz_pk,
        hybrid_pk,
        cnn_top1_pk_prior,
    }
}

/// High-level reusable session holding loaded GPU Boltz-2 Affinity weights in VRAM.
pub struct AffinityScorerSession {
    pub engine: Boltz2GpuEngine,
    pub payload_bytes: usize,
    pub unpack_s: f64,
    pub gpu_upload_s: f64,
    pub cold_ready_s: f64,
}

impl AffinityScorerSession {
    pub fn load(weights_path: Option<&Path>) -> Result<Self, String> {
        let t0 = Instant::now();
        let (store, payload_bytes) = KaffStore::load_from_path_or_self(weights_path)?;
        let unpack_s = t0.elapsed().as_secs_f64();
        let t_gpu = Instant::now();
        let engine = Boltz2GpuEngine::load(EMBEDDED_PTX, &store)?;
        let gpu_upload_s = t_gpu.elapsed().as_secs_f64();
        let cold_ready_s = t0.elapsed().as_secs_f64();
        Ok(Self {
            engine,
            payload_bytes,
            unpack_s,
            gpu_upload_s,
            cold_ready_s,
        })
    }

    pub fn score_parsed_poses(
        &self,
        case_id: &str,
        prep_rec: &PreparedReceptor,
        msa_source: &str,
        poses: &[DockedPoseRecord],
        fcfg: &FeaturizeConfig,
    ) -> Result<Vec<PoseAffinityResult>, String> {
        let mut results = Vec::with_capacity(poses.len());
        let anchor_lig = poses.first().map(|p| &p.ligand);
        for (idx, p) in poses.iter().enumerate() {
            let rmsd_a = match anchor_lig {
                Some(anc) if idx > 0 => heavy_atom_rmsd(anc, &p.ligand),
                _ => 0.0,
            };
            let t_f = Instant::now();
            let ci = featurize_prepared(prep_rec, &p.ligand, fcfg)
                .map_err(|e| format!("{case_id} pose #{}: {e}", idx + 1))?;
            let feat_ms = t_f.elapsed().as_secs_f64() * 1000.0;
            let out = self
                .engine
                .score_case(&ci, None)
                .map_err(|e| format!("{case_id} pose #{} GPU: {e}", idx + 1))?;
            let y_hat = 0.5 * (out.head1 + out.head2);
            let p_bind = 0.5 * (out.prob1 + out.prob2);
            results.push(PoseAffinityResult {
                case_id: case_id.to_string(),
                pose_rank_input: idx + 1,
                affinity_rank: 0,
                rmsd_to_anchor_a: rmsd_a,
                pose_meta: p.meta.clone(),
                n_atoms: ci.n_atoms,
                n_tokens: ci.n_tokens,
                n_msa: ci.n_msa,
                msa_source: msa_source.to_string(),
                head1: out.head1,
                head2: out.head2,
                affinity_pred_value: y_hat,
                ranking_score: -y_hat,
                prob1: out.prob1,
                prob2: out.prob2,
                binder_probability: p_bind,
                featurize_ms: feat_ms,
                gpu_s: out.total_s,
            });
        }
        // Assign 1-based `affinity_rank` ordered by `ranking_score` descending (higher = tighter)
        let mut order: Vec<usize> = (0..results.len()).collect();
        order.sort_by(|&a, &b| {
            results[b]
                .ranking_score
                .total_cmp(&results[a].ranking_score)
                .then_with(|| results[a].pose_rank_input.cmp(&results[b].pose_rank_input))
        });
        for (rk, &idx) in order.iter().enumerate() {
            results[idx].affinity_rank = rk + 1;
        }
        Ok(results)
    }

    pub fn score_universal_file(
        &self,
        case_id: &str,
        receptor_pdb: &Path,
        poses_path: &Path,
        ligand_ref: Option<&Path>,
        pdb_ligand_resname: Option<&str>,
        top_k: Option<usize>,
        explicit_msas: &[String],
        auto_msa: bool,
        msa_cache_dir: Option<&Path>,
        fcfg: &FeaturizeConfig,
    ) -> Result<Vec<PoseAffinityResult>, String> {
        let (msa_specs, msa_src) = auto_msa::resolve_msas_for_receptor(
            receptor_pdb,
            explicit_msas,
            auto_msa,
            msa_cache_dir,
            fcfg.ignore_hetatm,
        )?;
        let prep_rec = prepare_receptor(receptor_pdb, &msa_specs, fcfg)?;
        let poses =
            load_poses_universal(poses_path, ligand_ref, pdb_ligand_resname, top_k)?;
        self.score_parsed_poses(case_id, &prep_rec, msa_src, &poses, fcfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_pose(rank_in: usize, rmsd: f32, s_rank: f32, title: &str) -> PoseAffinityResult {
        PoseAffinityResult {
            case_id: "TEST".into(),
            pose_rank_input: rank_in,
            affinity_rank: rank_in,
            rmsd_to_anchor_a: rmsd,
            pose_meta: PoseMeta {
                pose_index: rank_in,
                title: title.into(),
                format: "sdf".into(),
                topology_source: "sdf".into(),
                native_docker_score: Some(-10.0),
                native_score_tag: Some("vina".into()),
            },
            n_atoms: 25,
            n_tokens: 180,
            n_msa: 1024,
            msa_source: "explicit_a3m".into(),
            head1: -s_rank,
            head2: -s_rank,
            affinity_pred_value: -s_rank,
            ranking_score: s_rank,
            prob1: 0.9,
            prob2: 0.9,
            binder_probability: 0.9,
            featurize_ms: 10.0,
            gpu_s: 5.0,
        }
    }

    #[test]
    fn test_hybrid_basin_consensus_accepts_local_refinement_and_suppresses_flipped_decoy() {
        // Case A: P001762-like weak binder where Pose #1 (Physical Anchor) has s=+0.67
        // and Pose #2 is a 9.31 Å flipped decoy with s=+1.03 (+0.36 < 0.50 deadzone).
        let poses_decoy = vec![
            mock_pose(1, 0.0, 0.67, "phys_anchor"),
            mock_pose(2, 9.31, 1.03, "flipped_decoy"),
            mock_pose(3, 2.44, 0.59, "alt"),
        ];
        let hyb_a = compute_hybrid_consensus(&poses_decoy, Some(7.45));
        assert!((hyb_a.hybrid_s_rank - 0.67).abs() < 1e-5);
        assert!((hyb_a.decoy_inflation_suppressed - 0.36).abs() < 1e-5);

        // Case B: P001961-like strong binder where Pose #2 (kite2/kite_ga) refines locally
        // at 0.35 Å (<= 2.0 Å basin) from +1.81 to +1.97.
        let poses_local = vec![
            mock_pose(1, 0.0, 1.81, "phys_anchor"),
            mock_pose(2, 0.35, 1.97, "kite2_refined"),
        ];
        let hyb_b = compute_hybrid_consensus(&poses_local, Some(8.05));
        assert!((hyb_b.basin_max_s_rank - 1.97).abs() < 1e-5);
        assert!((hyb_b.hybrid_s_rank - 1.89).abs() < 1e-5);

        // Case C: P001767-like genuine diffusion rescue where distant pose (> 2.0 Å) beats
        // physical anchor by +0.74 (> 0.50 deadzone): credit = 0.5 * (0.74 - 0.50) = +0.12.
        let poses_rescue = vec![
            mock_pose(1, 0.0, 0.22, "phys_anchor"),
            mock_pose(2, 3.10, 0.96, "kite2_rescue"),
        ];
        let hyb_c = compute_hybrid_consensus(&poses_rescue, None);
        assert!((hyb_c.distant_rescue_credit - 0.12).abs() < 1e-5);
        assert!((hyb_c.hybrid_s_rank - 0.34).abs() < 1e-5);
    }

    #[test]
    fn test_gated_hybrid_falls_back_to_multi_engine_cnn_top_k_when_anchor_fails_gate() {
        // 9CZW-like flexible pocket where qvina2 #1 failed (CNNscore = 0.25 < 0.50) and
        // kite_ga/kite3 CNN Top-3 found the true mode at s_rank = +2.85.
        let rescue_poses = vec![
            mock_pose(1, 0.0, 2.40, "HYBRID_Slot_1_cnn_rescue_top1_kite_ga_3"),
            mock_pose(2, 0.60, 2.85, "HYBRID_Slot_2_cnn_rescue_top2_kite3_5"),
            mock_pose(3, 3.20, 2.10, "HYBRID_Slot_3_cnn_rescue_top3_gnina_1"),
        ];
        let gated_low = compute_gated_hybrid_consensus(&rescue_poses, Some(7.0), Some(0.25));
        assert!(!gated_low.anchor_gate_passed);
        assert_eq!(gated_low.selector_regime, "cnn_top_k_multi_engine_rescue");
        assert!((gated_low.hybrid_s_rank - 2.85).abs() < 1e-5);
        assert!((gated_low.hybrid_boltz_pk - 8.85).abs() < 1e-5);

        // When anchor passes gate (CNNscore = 0.72 >= 0.50), physical basin rule applies:
        let anchored_poses = vec![
            mock_pose(1, 0.0, 0.67, "HYBRID_Slot_1_physical_anchor_qvina2_1"),
            mock_pose(2, 9.31, 1.03, "HYBRID_Slot_2_cnn_top1_gnina_1"),
        ];
        let gated_high = compute_gated_hybrid_consensus(&anchored_poses, Some(7.0), Some(0.72));
        assert!(gated_high.anchor_gate_passed);
        assert_eq!(gated_high.selector_regime, "physical_basin_consensus");
        assert!((gated_high.hybrid_s_rank - 0.67).abs() < 1e-5);
    }
}

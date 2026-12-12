//! Phase 4 Pure-Rust `kite2 apex-support` Engine:
//!   - Vina `config.txt` / JSON `box.json` pocket parser (`PocketBox`)
//!   - Crystal receptor `.pdb` + common CCD cofactor/ion + query `.sdf` builder
//!   - Seeded pure-Rust 3D Distance-Geometry ligand reference conformer (`ref_pos`, zero pose leakage)
//!   - Box-centered `pocket_crop` (`pocket_condition = true`) & `Boltz2Featurizer` (`S = 1`, `msa = empty`)
//!   - Exact `3x3` Jacobi-SVD Kabsch `weighted_rigid_align`
//!   - Fixed-receptor RePaint reverse-diffusion sampler (`kite_sample`: 10 samples, 30 steps, `2x5` batching)
//!   - All 7 closed-form analytical `physical` guidance potentials (`20` GD steps/step)
//!   - Pure-Rust `repair_pseudo_stereo` + ConnectTheDots 3D connectivity + R/S & E/Z stereo filter
//!   - Kekulé V2000 `poses.sdf` + `result.json` writer matching KITE2 exit codes (`0, 2, 3, 4, 5`).

use super::canonical_aa::CanonicalResidue;
use super::canonical_ccd::{lookup_ccd, BOLTZ_VDW_RADII, RCOV_RADII};
use super::diffusion::DiffusionScratch;
use super::engine::Boltz2GpuEngine;
use super::featurizer::{
    canonical_by_letter, canonical_symbol, encode_atom_name_one_hot, is_pdb_hydrogen,
    parse_ligand_sdf_ex, pdb_amino_acid_info, prot_letter_to_token_id, ParsedLigand,
};
use super::init_stage::CaseInputs;
use super::prng::DetRng;
use serde_json::json;
use std::collections::{HashMap, HashSet, VecDeque};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

const KITE2_VERSION: &str = "0.1.0-pure-rust-ptx";
const KITE2_CONFIG_SHA: &str = "afeab6e5b8c766d736e08f1ac35d7946a4610cc320aa8e8926e67d9e581ded42";

const NUM_TOKENS: usize = 33;
const TOKEN_GAP: i64 = 1;
const MOL_PROTEIN: i64 = 0;
const MOL_NONPOLYMER: i64 = 3;
const METHOD_XRAY: i64 = 1; // Boltz default when override_method is None (`x-ray diffraction`)
const ATOMS_PER_WINDOW: usize = 32;
const POCKET_MAX_DISTANCE: f32 = 6.0;

// Frozen `kite2_v1.json` + `Boltz2DiffusionParams` parameters
const CROP_NEIGHBORHOOD: usize = 10;
const CROP_MAX_TOKENS: usize = 256;
const CROP_MAX_TOKENS_PROTEIN: usize = 200;
const CROP_MAX_ATOMS: usize = 2048;
const RECYCLING_STEPS: usize = 1;
const SAMPLING_STEPS: usize = 30;
const DIFFUSION_SAMPLES: usize = 10;
const MAX_PARALLEL_SAMPLES: usize = 5;
const STEP_SCALE: f32 = 1.5;
const SIGMA_MIN: f64 = 0.0001;
const SIGMA_MAX: f64 = 160.0;
const SIGMA_DATA: f64 = 16.0;
const RHO: f64 = 7.0;
const GAMMA_0: f64 = 0.8;
const GAMMA_MIN: f64 = 1.0;
const NOISE_SCALE: f64 = 1.003;
const NUM_GD_STEPS: usize = 20;

#[derive(Debug, Clone)]
pub struct ApexSupportError {
    pub code: &'static str,
    pub message: String,
}

impl ApexSupportError {
    fn new(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            code,
            message: msg.into(),
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self.code {
            "E_NO_VALID_SAMPLE" => 3,
            "E_OOM" => 4,
            "E_INPUT_MISSING" | "E_BOX" | "E_LIGAND_PARSE" | "E_RECEPTOR_MAP"
            | "E_RES_NUMBERING" | "E_LIGAND_BUILD" | "E_CONFORMER" | "E_LIGAND_TOO_LARGE"
            | "E_CONFIG" | "E_CROP" => 2,
            _ => 5,
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Pocket Box Parser (Vina `config.txt` & JSON `box.json`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PocketBox {
    pub center: [f64; 3],
    pub size: [f64; 3],
    pub raw_config_text: String,
}

impl PocketBox {
    pub fn load(path: &Path) -> Result<Self, ApexSupportError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            ApexSupportError::new("E_INPUT_MISSING", format!("cannot read box {}: {e}", path.display()))
        })?;
        let trimmed = raw.trim_start_matches('\u{feff}').trim();
        if trimmed.starts_with('{') {
            let v: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                ApexSupportError::new("E_BOX", format!("{}: invalid JSON: {e}", path.display()))
            })?;
            let parse_arr3 = |key: &str| -> Result<[f64; 3], ApexSupportError> {
                let arr = v
                    .get(key)
                    .and_then(|x| x.as_array())
                    .ok_or_else(|| ApexSupportError::new("E_BOX", format!("missing {key}")))?;
                if arr.len() != 3 {
                    return Err(ApexSupportError::new("E_BOX", format!("{key} must have 3 numbers")));
                }
                Ok([
                    arr[0].as_f64().ok_or_else(|| ApexSupportError::new("E_BOX", "non-numeric box"))?,
                    arr[1].as_f64().ok_or_else(|| ApexSupportError::new("E_BOX", "non-numeric box"))?,
                    arr[2].as_f64().ok_or_else(|| ApexSupportError::new("E_BOX", "non-numeric box"))?,
                ])
            };
            let center = parse_arr3("center_A")?;
            let size = parse_arr3("size_A")?;
            Self::validate(center, size, path)?;
            let cfg_txt = format!(
                "center_x = {}\ncenter_y = {}\ncenter_z = {}\nsize_x = {}\nsize_y = {}\nsize_z = {}\n",
                center[0], center[1], center[2], size[0], size[1], size[2]
            );
            return Ok(Self {
                center,
                size,
                raw_config_text: cfg_txt,
            });
        }

        // Vina config.txt key = value format
        let mut map: HashMap<String, f64> = HashMap::new();
        let allowed = ["center_x", "center_y", "center_z", "size_x", "size_y", "size_z"];
        for (ln_no, line) in trimmed.lines().enumerate() {
            let clean = line.split('#').next().unwrap_or("").trim();
            if clean.is_empty() {
                continue;
            }
            let Some((k_raw, v_raw)) = clean.split_once('=') else {
                continue;
            };
            let key = k_raw.trim().to_ascii_lowercase();
            if !allowed.contains(&key.as_str()) {
                continue;
            }
            if map.contains_key(&key) {
                return Err(ApexSupportError::new(
                    "E_BOX",
                    format!("{}:{}: duplicate field {key}", path.display(), ln_no + 1),
                ));
            }
            let val_str = v_raw.trim().replace(',', ".");
            let val: f64 = val_str.parse().map_err(|_| {
                ApexSupportError::new(
                    "E_BOX",
                    format!("{}:{}: invalid number for {key}", path.display(), ln_no + 1),
                )
            })?;
            map.insert(key, val);
        }
        for req in &allowed {
            if !map.contains_key(*req) {
                return Err(ApexSupportError::new(
                    "E_BOX",
                    format!("{}: missing {req}", path.display()),
                ));
            }
        }
        let center = [map["center_x"], map["center_y"], map["center_z"]];
        let size = [map["size_x"], map["size_y"], map["size_z"]];
        Self::validate(center, size, path)?;
        Ok(Self {
            center,
            size,
            raw_config_text: raw,
        })
    }

    fn validate(center: [f64; 3], size: [f64; 3], path: &Path) -> Result<(), ApexSupportError> {
        if !center.iter().all(|x| x.is_finite()) || !size.iter().all(|x| x.is_finite() && *x > 0.0) {
            return Err(ApexSupportError::new(
                "E_BOX",
                format!("{}: centers must be finite and sizes positive", path.display()),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn distance(&self, p: [f64; 3]) -> f64 {
        let dx = ((p[0] - self.center[0]).abs() - 0.5 * self.size[0]).max(0.0);
        let dy = ((p[1] - self.center[1]).abs() - 0.5 * self.size[1]).max(0.0);
        let dz = ((p[2] - self.center[2]).abs() - 0.5 * self.size[2]).max(0.0);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

// ---------------------------------------------------------------------------
// 2. 3D Geometry, Dihedral & Exact 3x3 Jacobi-SVD Kabsch Alignment
// ---------------------------------------------------------------------------

/// Computes signed dihedral angle `phi(i, j, k, l)` in `[-pi, pi]` and optionally its
/// analytical gradient `[grad_i, grad_j, grad_k, grad_l]` matching `DihedralPotential` (`potentials.py:321-363`).
pub fn dihedral_and_grad(
    pi: [f32; 3],
    pj: [f32; 3],
    pk: [f32; 3],
    pl: [f32; 3],
) -> (f32, [[f32; 3]; 4]) {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm = |a: [f32; 3]| dot(a, a).sqrt();

    let r_ij = sub(pi, pj);
    let r_kj = sub(pk, pj);
    let r_kl = sub(pk, pl);

    let n_ijk = cross(r_ij, r_kj);
    let n_jkl = cross(r_kj, r_kl);

    let r_kj_norm = norm(r_kj);
    let n_ijk_norm = norm(n_ijk);
    let n_jkl_norm = norm(n_jkl);
    if r_kj_norm < 1e-8 || n_ijk_norm < 1e-8 || n_jkl_norm < 1e-8 {
        return (0.0, [[0.0; 3]; 4]);
    }

    let c_n = cross(n_ijk, n_jkl);
    let s_dot = dot(r_kj, c_n);
    let sign_phi = if s_dot > 0.0 {
        1.0f32
    } else if s_dot < 0.0 {
        -1.0f32
    } else {
        0.0f32
    };
    let cos_v = (dot(n_ijk, n_jkl) / (n_ijk_norm * n_jkl_norm)).clamp(-1.0 + 1e-7, 1.0 - 1e-7);
    let phi = sign_phi * cos_v.acos();

    let r_kj_sq = r_kj_norm * r_kj_norm;
    let a = dot(r_ij, r_kj) / r_kj_sq;
    let b = dot(r_kl, r_kj) / r_kj_sq;

    let sc_i = r_kj_norm / (n_ijk_norm * n_ijk_norm);
    let sc_l = -r_kj_norm / (n_jkl_norm * n_jkl_norm);
    let grad_i = [n_ijk[0] * sc_i, n_ijk[1] * sc_i, n_ijk[2] * sc_i];
    let grad_l = [n_jkl[0] * sc_l, n_jkl[1] * sc_l, n_jkl[2] * sc_l];
    let grad_j = [
        (a - 1.0) * grad_i[0] - b * grad_l[0],
        (a - 1.0) * grad_i[1] - b * grad_l[1],
        (a - 1.0) * grad_i[2] - b * grad_l[2],
    ];
    let grad_k = [
        (b - 1.0) * grad_l[0] - a * grad_i[0],
        (b - 1.0) * grad_l[1] - a * grad_i[1],
        (b - 1.0) * grad_l[2] - a * grad_i[2],
    ];
    (phi, [grad_i, grad_j, grad_k, grad_l])
}

fn svd_3x3_proper_rotation(cov: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    // Symmetric PSD matrix A = C^T C
    let mut ata = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            ata[i][j] = cov[0][i] * cov[0][j] + cov[1][i] * cov[1][j] + cov[2][i] * cov[2][j];
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    // 16 cyclic Jacobi sweeps -> machine precision on 3x3 symmetric matrix
    for _sweep in 0..16 {
        for &(p, q) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = ata[p][q];
            if apq.abs() < 1e-15 {
                continue;
            }
            let app = ata[p][p];
            let aqq = ata[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            ata[p][p] = app - t * apq;
            ata[q][q] = aqq + t * apq;
            ata[p][q] = 0.0;
            ata[q][p] = 0.0;
            for r in 0..3 {
                if r != p && r != q {
                    let arp = ata[r][p];
                    let arq = ata[r][q];
                    ata[r][p] = c * arp - s * arq;
                    ata[p][r] = ata[r][p];
                    ata[r][q] = s * arp + c * arq;
                    ata[q][r] = ata[r][q];
                }
            }
            for r in 0..3 {
                let vrp = v[r][p];
                let vrq = v[r][q];
                v[r][p] = c * vrp - s * vrq;
                v[r][q] = s * vrp + c * vrq;
            }
        }
    }

    // Sort eigenvalues/singular values descending
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| ata[b][b].total_cmp(&ata[a][a]));
    let sigmas = [
        ata[order[0]][order[0]].max(0.0).sqrt(),
        ata[order[1]][order[1]].max(0.0).sqrt(),
        ata[order[2]][order[2]].max(0.0).sqrt(),
    ];
    let mut vs = [[0.0f64; 3]; 3];
    for col in 0..3 {
        let src = order[col];
        for row in 0..3 {
            vs[row][col] = v[row][src];
        }
    }
    // Ensure det(V) == +1
    let det_v = vs[0][0] * (vs[1][1] * vs[2][2] - vs[1][2] * vs[2][1])
        - vs[0][1] * (vs[1][0] * vs[2][2] - vs[1][2] * vs[2][0])
        + vs[0][2] * (vs[1][0] * vs[2][1] - vs[1][1] * vs[2][0]);
    if det_v < 0.0 {
        for row in 0..3 {
            vs[row][2] = -vs[row][2];
        }
    }

    // Compute U columns u_k = C * v_k / sigma_k with orthonormal completion
    let mat_vec = |col: usize| -> [f64; 3] {
        [
            cov[0][0] * vs[0][col] + cov[0][1] * vs[1][col] + cov[0][2] * vs[2][col],
            cov[1][0] * vs[0][col] + cov[1][1] * vs[1][col] + cov[1][2] * vs[2][col],
            cov[2][0] * vs[0][col] + cov[2][1] * vs[1][col] + cov[2][2] * vs[2][col],
        ]
    };
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross3 = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let norm3 = |a: [f64; 3]| dot3(a, a).sqrt();

    let mut u0 = if sigmas[0] > 1e-12 {
        let w = mat_vec(0);
        let n = norm3(w).max(1e-15);
        [w[0] / n, w[1] / n, w[2] / n]
    } else {
        [1.0, 0.0, 0.0]
    };
    let mut u1 = if sigmas[1] > 1e-12 {
        let w = mat_vec(1);
        let proj = dot3(w, u0);
        let w2 = [w[0] - proj * u0[0], w[1] - proj * u0[1], w[2] - proj * u0[2]];
        let n = norm3(w2);
        if n > 1e-12 {
            [w2[0] / n, w2[1] / n, w2[2] / n]
        } else {
            [0.0, 1.0, 0.0]
        }
    } else {
        let cand = if u0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let proj = dot3(cand, u0);
        let w2 = [cand[0] - proj * u0[0], cand[1] - proj * u0[1], cand[2] - proj * u0[2]];
        let n = norm3(w2).max(1e-15);
        [w2[0] / n, w2[1] / n, w2[2] / n]
    };
    // Guard orthogonality of u0, u1
    {
        let n0 = norm3(u0).max(1e-15);
        u0 = [u0[0] / n0, u0[1] / n0, u0[2] / n0];
        let p = dot3(u1, u0);
        u1 = [u1[0] - p * u0[0], u1[1] - p * u0[1], u1[2] - p * u0[2]];
        let n1 = norm3(u1).max(1e-15);
        u1 = [u1[0] / n1, u1[1] / n1, u1[2] / n1];
    }
    let mut u2 = cross3(u0, u1);
    if sigmas[2] > 1e-12 {
        let w = mat_vec(2);
        if dot3(w, u2) < 0.0 {
            u2 = [-u2[0], -u2[1], -u2[2]];
        }
    }
    let u = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];

    // R0 = U * V^T; F[2,2] = sign(det(R0)) -> R = U * diag(1, 1, det_sign) * V^T
    let mut r0 = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r0[i][j] = u[i][0] * vs[j][0] + u[i][1] * vs[j][1] + u[i][2] * vs[j][2];
        }
    }
    let det_r0 = r0[0][0] * (r0[1][1] * r0[2][2] - r0[1][2] * r0[2][1])
        - r0[0][1] * (r0[1][0] * r0[2][2] - r0[1][2] * r0[2][0])
        + r0[0][2] * (r0[1][0] * r0[2][1] - r0[1][1] * r0[2][0]);
    let f2 = if det_r0 < 0.0 { -1.0 } else { 1.0 };

    let mut rot = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rot[i][j] = u[i][0] * vs[j][0] + u[i][1] * vs[j][1] + f2 * u[i][2] * vs[j][2];
        }
    }
    rot
}

/// Aligns ALL `n_atoms` points in `true_coords[n_atoms * 3]` onto `pred_coords[n_atoms * 3]`
/// fitting the rigid transformation ONLY on `mask[n_atoms]`, matching `weighted_rigid_align` (`loss_diffusionv2.py`).
pub fn weighted_rigid_align_masked(
    true_coords: &[f32],
    pred_coords: &[f32],
    mask: &[bool],
) -> Vec<f32> {
    let n = mask.len();
    let mut w_sum = 0.0f64;
    let mut tc = [0.0f64; 3];
    let mut pc = [0.0f64; 3];
    for i in 0..n {
        if mask[i] {
            w_sum += 1.0;
            for d in 0..3 {
                tc[d] += true_coords[i * 3 + d] as f64;
                pc[d] += pred_coords[i * 3 + d] as f64;
            }
        }
    }
    if w_sum < 1.0 {
        return true_coords.to_vec();
    }
    for d in 0..3 {
        tc[d] /= w_sum;
        pc[d] /= w_sum;
    }

    // cov[i, j] = sum_n w_n * (pred_n[i] - pc[i]) * (true_n[j] - tc[j])
    let mut cov = [[0.0f64; 3]; 3];
    for k in 0..n {
        if mask[k] {
            let dp = [
                pred_coords[k * 3] as f64 - pc[0],
                pred_coords[k * 3 + 1] as f64 - pc[1],
                pred_coords[k * 3 + 2] as f64 - pc[2],
            ];
            let dt = [
                true_coords[k * 3] as f64 - tc[0],
                true_coords[k * 3 + 1] as f64 - tc[1],
                true_coords[k * 3 + 2] as f64 - tc[2],
            ];
            for i in 0..3 {
                for j in 0..3 {
                    cov[i][j] += dp[i] * dt[j];
                }
            }
        }
    }

    let rot = svd_3x3_proper_rotation(cov);
    // aligned[n, j] = sum_i (true[n, i] - tc[i]) * rot[j, i] + pc[j]
    let mut out = vec![0.0f32; n * 3];
    for k in 0..n {
        let dt = [
            true_coords[k * 3] as f64 - tc[0],
            true_coords[k * 3 + 1] as f64 - tc[1],
            true_coords[k * 3 + 2] as f64 - tc[2],
        ];
        for j in 0..3 {
            let val = dt[0] * rot[j][0] + dt[1] * rot[j][1] + dt[2] * rot[j][2] + pc[j];
            out[k * 3 + j] = val as f32;
        }
    }
    out
}

pub fn kabsch_rmsd_masked(true_coords: &[f32], pred_coords: &[f32], mask: &[bool]) -> f32 {
    let aligned = weighted_rigid_align_masked(true_coords, pred_coords, mask);
    let mut sq_sum = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..mask.len() {
        if mask[i] {
            let dx = aligned[i * 3] as f64 - pred_coords[i * 3] as f64;
            let dy = aligned[i * 3 + 1] as f64 - pred_coords[i * 3 + 1] as f64;
            let dz = aligned[i * 3 + 2] as f64 - pred_coords[i * 3 + 2] as f64;
            sq_sum += dx * dx + dy * dy + dz * dz;
            cnt += 1;
        }
    }
    ((sq_sum / (cnt.max(1) as f64)).sqrt()) as f32
}

// ---------------------------------------------------------------------------
// 3. Ligand Stereochemistry, Distance-Geometry Reference Conformer & Constraints
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct BoundConstraint {
    i: usize,
    j: usize,
    lower: f32,
    upper: f32,
    is_bond: bool,
    is_angle: bool,
}

#[derive(Clone)]
struct ChiralConstraint {
    idxs: [usize; 4], // (n0, n1, n2, center)
    is_pos: bool,     // true => phi >= +buffer, false => phi <= -buffer
}

#[derive(Clone)]
struct StereoBondConstraint {
    idxs: [usize; 4], // (n_start, start, end, n_end)
    is_trans: bool,   // true => |phi| >= pi - buffer, false => |phi| <= buffer
}

#[derive(Clone)]
struct PlanarQuadConstraint {
    idxs: [usize; 4], // improper quadruple -> |phi| <= buffer
}

struct LigandChemistry {
    lig: ParsedLigand,
    bounds: Vec<BoundConstraint>,
    chiral: Vec<ChiralConstraint>,
    stereo_bonds: Vec<StereoBondConstraint>,
    planar_impropers: Vec<PlanarQuadConstraint>,
    pseudo_centers: Vec<(usize, [usize; 2])>, // (center_idx, [term_a, term_b])
    seeded_ref_pos: Vec<[f32; 3]>,
}

fn build_ligand_chemistry(lig: ParsedLigand, seed: u64) -> Result<LigandChemistry, ApexSupportError> {
    let n = lig.atoms.len();
    let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    for b in &lig.bonds {
        adj[b.u].push((b.v, b.bond_type));
        adj[b.v].push((b.u, b.bond_type));
    }

    // Verify single connected component (`KITE2/inputs.py:85`)
    if n > 1 {
        let mut vis = vec![false; n];
        let mut q = VecDeque::new();
        vis[0] = true;
        q.push_back(0);
        let mut seen = 1usize;
        while let Some(u) = q.pop_front() {
            for &(v, _) in &adj[u] {
                if !vis[v] {
                    vis[v] = true;
                    seen += 1;
                    q.push_back(v);
                }
            }
        }
        if seen != n {
            return Err(ApexSupportError::new(
                "E_LIGAND_PARSE",
                format!("ligand has disconnected fragments ({seen}/{n} connected)"),
            ));
        }
    }

    // Smallest ring size per atom/bond (BFS shortest cycle <= 7)
    let mut atom_min_ring = vec![0usize; n];
    let mut bond_in_ring = vec![false; lig.bonds.len()];
    for (bi, b) in lig.bonds.iter().enumerate() {
        let mut dist = vec![usize::MAX; n];
        let mut q = VecDeque::new();
        dist[b.u] = 0;
        q.push_back(b.u);
        while let Some(cur) = q.pop_front() {
            if dist[cur] >= 6 {
                continue;
            }
            for &(nxt, _) in &adj[cur] {
                if (cur == b.u && nxt == b.v) || (cur == b.v && nxt == b.u) {
                    continue;
                }
                if dist[nxt] == usize::MAX {
                    dist[nxt] = dist[cur] + 1;
                    q.push_back(nxt);
                }
            }
        }
        if dist[b.v] != usize::MAX {
            let rlen = dist[b.v] + 1;
            bond_in_ring[bi] = true;
            for &at in &[b.u, b.v] {
                if atom_min_ring[at] == 0 || rlen < atom_min_ring[at] {
                    atom_min_ring[at] = rlen;
                }
            }
        }
    }

    // Hybridization estimate: 1=sp, 2=sp2, 3=sp3
    let hyb: Vec<u8> = (0..n)
        .map(|i| {
            if adj[i].iter().any(|&(_, bt)| bt == 3)
                || adj[i].iter().filter(|&&(_, bt)| bt == 2).count() >= 2
            {
                1
            } else if adj[i].iter().any(|&(_, bt)| bt == 2 || bt == 4) {
                2
            } else {
                3
            }
        })
        .collect();

    // 1. Chiral constraints from 3D query coordinates + distinct canonical rank classes
    // Note: pass-0 topological symmetry check (without chiral break) to identify true stereocenters
    let mut sym_ranks: Vec<usize> = (0..n)
        .map(|i| {
            (lig.atoms[i].element as usize) * 64
                + (adj[i].len() + lig.tot_hs[i]) * 8
                + ((lig.atoms[i].charge + 4) as usize)
        })
        .collect();
    for _ in 0..8 {
        let mut keys: Vec<(usize, Vec<(u8, usize)>)> = Vec::with_capacity(n);
        for u in 0..n {
            let mut nb: Vec<(u8, usize)> = adj[u].iter().map(|&(v, bt)| (bt, sym_ranks[v])).collect();
            nb.sort_unstable();
            keys.push((sym_ranks[u], nb));
        }
        let mut uniq = keys.clone();
        uniq.sort();
        uniq.dedup();
        sym_ranks = keys.iter().map(|k| uniq.binary_search(k).unwrap()).collect();
    }

    let q_coords: Vec<[f32; 3]> = lig.atoms.iter().map(|a| a.coords).collect();
    let is_3d = q_coords.iter().any(|p| p[2].abs() > 1e-4);

    let mut chiral = Vec::new();
    for c in 0..n {
        let deg_h = adj[c].len();
        let tot_deg = deg_h + lig.tot_hs[c];
        if hyb[c] != 3 || tot_deg != 4 || !(deg_h == 3 || deg_h == 4) {
            continue;
        }
        let mut ncls: Vec<usize> = adj[c].iter().map(|&(v, _)| sym_ranks[v]).collect();
        ncls.sort_unstable();
        ncls.dedup();
        if ncls.len() != deg_h {
            continue; // symmetric substituents -> not stereogenic!
        }
        if !is_3d {
            continue;
        }
        // Order heavy neighbors by canonical rank descending (deterministic priority)
        let mut nbs: Vec<usize> = adj[c].iter().map(|&(v, _)| v).collect();
        nbs.sort_by(|&a, &b| lig.ranks[b].cmp(&lig.ranks[a]));

        let (phi0, _) = dihedral_and_grad(q_coords[nbs[0]], q_coords[nbs[1]], q_coords[nbs[2]], q_coords[c]);
        if phi0.abs() < 0.15 {
            continue;
        }
        let is_pos = phi0 > 0.0;
        chiral.push(ChiralConstraint {
            idxs: [nbs[0], nbs[1], nbs[2], c],
            is_pos,
        });
        if nbs.len() == 4 {
            for skip_idx in 0..3 {
                let mut cset = Vec::with_capacity(3);
                for (k, &nb) in nbs.iter().enumerate() {
                    if k != skip_idx {
                        cset.push(nb);
                    }
                }
                if skip_idx % 2 == 0 {
                    cset.reverse();
                }
                let idxs = [cset[0], cset[1], cset[2], c];
                let (phi_k, _) = dihedral_and_grad(
                    q_coords[idxs[0]],
                    q_coords[idxs[1]],
                    q_coords[idxs[2]],
                    q_coords[idxs[3]],
                );
                chiral.push(ChiralConstraint {
                    idxs,
                    is_pos: if phi_k.abs() > 0.05 { phi_k > 0.0 } else { is_pos },
                });
            }
        }
    }

    // Pseudo-stereo centers (`filters.py:63-77`): >= 2 degree-1 terminal O (8) or S (16) neighbors
    let mut pseudo_centers = Vec::new();
    for c in 0..n {
        for &term_z in &[8u8, 16u8] {
            let terms: Vec<usize> = adj[c]
                .iter()
                .map(|&(v, _)| v)
                .filter(|&v| lig.atoms[v].element == term_z && adj[v].len() == 1)
                .collect();
            if terms.len() >= 2 {
                pseudo_centers.push((c, [terms[0], terms[1]]));
                break;
            }
        }
    }

    // 2. Stereo double-bond constraints (non-ring double bonds with distinct substituents on both ends)
    let mut stereo_bonds = Vec::new();
    let mut planar_impropers = Vec::new();
    for (bi, b) in lig.bonds.iter().enumerate() {
        if b.bond_type != 2 {
            continue;
        }
        let mut u_nbs: Vec<usize> = adj[b.u]
            .iter()
            .map(|&(v, _)| v)
            .filter(|&v| v != b.v)
            .collect();
        let mut v_nbs: Vec<usize> = adj[b.v]
            .iter()
            .map(|&(v, _)| v)
            .filter(|&v| v != b.u)
            .collect();
        u_nbs.sort_by(|&a, &c| lig.ranks[c].cmp(&lig.ranks[a]));
        v_nbs.sort_by(|&a, &c| lig.ranks[c].cmp(&lig.ranks[a]));

        // Planar double bond improper dihedrals (`[C;X3;^2](*)(*)=[C;X3;^2](*)(*)`)
        if lig.atoms[b.u].element == 6
            && lig.atoms[b.v].element == 6
            && u_nbs.len() == 2
            && v_nbs.len() == 2
        {
            // match = [b.u(0), u_nbs[0](1), u_nbs[1](2), b.v(3), v_nbs[0](4), v_nbs[1](5)]
            // improper 1: [1, 2, 3, 0], improper 2: [4, 5, 0, 3]
            planar_impropers.push(PlanarQuadConstraint {
                idxs: [u_nbs[0], u_nbs[1], b.v, b.u],
            });
            planar_impropers.push(PlanarQuadConstraint {
                idxs: [v_nbs[0], v_nbs[1], b.u, b.v],
            });
        }

        if !bond_in_ring[bi] && !u_nbs.is_empty() && !v_nbs.is_empty() && is_3d {
            let u_diff = u_nbs.len() == 1 || sym_ranks[u_nbs[0]] != sym_ranks[u_nbs[1]];
            let v_diff = v_nbs.len() == 1 || sym_ranks[v_nbs[0]] != sym_ranks[v_nbs[1]];
            if u_diff && v_diff {
                let idxs0 = [u_nbs[0], b.u, b.v, v_nbs[0]];
                let (phi, _) = dihedral_and_grad(
                    q_coords[idxs0[0]],
                    q_coords[idxs0[1]],
                    q_coords[idxs0[2]],
                    q_coords[idxs0[3]],
                );
                let is_trans = phi.abs() > (0.5 * PI);
                stereo_bonds.push(StereoBondConstraint {
                    idxs: idxs0,
                    is_trans,
                });
                if u_nbs.len() == 2 && v_nbs.len() == 2 {
                    stereo_bonds.push(StereoBondConstraint {
                        idxs: [u_nbs[1], b.u, b.v, v_nbs[1]],
                        is_trans,
                    });
                }
            }
        }
    }

    // 3. Distance-Geometry internal bounds matrix (`PoseBustersPotential`) + Triangle Smoothing
    let mut lower = vec![vec![0.0f64; n]; n];
    let mut upper = vec![vec![1000.0f64; n]; n];
    let mut is_bond_mat = vec![vec![false; n]; n];
    let mut is_angle_mat = vec![vec![false; n]; n];
    let mut ideal_bond = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        upper[i][i] = 0.0;
    }

    for b in &lig.bonds {
        let ri = RCOV_RADII[lig.atoms[b.u].element as usize] as f64;
        let rj = RCOV_RADII[lig.atoms[b.v].element as usize] as f64;
        let corr = match b.bond_type {
            4 => -0.11,
            2 => -0.19,
            3 => -0.31,
            _ => {
                if hyb[b.u] == 2 && hyb[b.v] == 2 {
                    -0.06
                } else {
                    0.0
                }
            }
        };
        let d0 = (ri + rj + corr).max(1.05);
        ideal_bond[b.u][b.v] = d0;
        ideal_bond[b.v][b.u] = d0;
        is_bond_mat[b.u][b.v] = true;
        is_bond_mat[b.v][b.u] = true;
        lower[b.u][b.v] = d0 - 0.01;
        lower[b.v][b.u] = d0 - 0.01;
        upper[b.u][b.v] = d0 + 0.01;
        upper[b.v][b.u] = d0 + 0.01;
    }

    // 1-3 geminal angles
    for center in 0..n {
        let nbs = &adj[center];
        if nbs.len() < 2 {
            continue;
        }
        let theta_deg: f64 = match hyb[center] {
            1 => 180.0,
            2 => {
                if atom_min_ring[center] == 5 {
                    108.0
                } else {
                    120.0
                }
            }
            _ => match atom_min_ring[center] {
                3 => 60.0,
                4 => 90.0,
                5 => 104.0,
                _ => 109.47,
            },
        };
        let cos_t = (theta_deg.to_radians()).cos();
        for a_i in 0..nbs.len() {
            for b_i in (a_i + 1)..nbs.len() {
                let u = nbs[a_i].0;
                let v = nbs[b_i].0;
                if is_bond_mat[u][v] {
                    continue;
                }
                let d1 = ideal_bond[u][center];
                let d2 = ideal_bond[v][center];
                let d13 = (d1 * d1 + d2 * d2 - 2.0 * d1 * d2 * cos_t).max(0.5).sqrt();
                is_angle_mat[u][v] = true;
                is_angle_mat[v][u] = true;
                lower[u][v] = lower[u][v].max(d13 - 0.04);
                lower[v][u] = lower[u][v];
                upper[u][v] = upper[u][v].min(d13 + 0.04);
                upper[v][u] = upper[u][v];
            }
        }
    }

    // Shortest topological path length -> VDW lower bounds for >= 1-4 pairs
    let mut topo_dist = vec![vec![usize::MAX; n]; n];
    for s in 0..n {
        topo_dist[s][s] = 0;
        let mut q = VecDeque::new();
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            for &(v, _) in &adj[u] {
                if topo_dist[s][v] == usize::MAX {
                    topo_dist[s][v] = topo_dist[s][u] + 1;
                    q.push_back(v);
                }
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if !is_bond_mat[i][j] && !is_angle_mat[i][j] {
                let vi = BOLTZ_VDW_RADII[lig.atoms[i].element as usize] as f64;
                let vj = BOLTZ_VDW_RADII[lig.atoms[j].element as usize] as f64;
                let scale = if topo_dist[i][j] == 3 { 0.70 } else { 0.80 };
                let vdw_lb = scale * (vi + vj);
                lower[i][j] = lower[i][j].max(vdw_lb);
                lower[j][i] = lower[i][j];
            }
        }
    }

    // Floyd-Warshall upper & lower triangle smoothing
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let u_cand = upper[i][k] + upper[k][j];
                if u_cand < upper[i][j] {
                    upper[i][j] = u_cand;
                }
            }
        }
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let l1 = lower[i][k] - upper[k][j];
                let l2 = lower[k][j] - upper[i][k];
                let l_cand = l1.max(l2);
                if l_cand > lower[i][j] && l_cand < upper[i][j] - 0.02 {
                    lower[i][j] = l_cand;
                }
            }
        }
    }

    let mut bounds = Vec::with_capacity(n * (n.saturating_sub(1)) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let lb = lower[i][j] as f32;
            let ub = upper[i][j].max(lower[i][j] + 0.01) as f32;
            bounds.push(BoundConstraint {
                i,
                j,
                lower: lb,
                upper: ub,
                is_bond: is_bond_mat[i][j],
                is_angle: is_angle_mat[i][j],
            });
        }
    }

    // 4. Seeded 3D Distance-Geometry conformer (`seeded_ref_pos`, zero input-pose coordinate leakage!)
    let seeded_ref_pos = generate_seeded_dg_conformer(
        n,
        &bounds,
        &chiral,
        &stereo_bonds,
        &planar_impropers,
        seed,
    );

    Ok(LigandChemistry {
        lig,
        bounds,
        chiral,
        stereo_bonds,
        planar_impropers,
        pseudo_centers,
        seeded_ref_pos,
    })
}

fn generate_seeded_dg_conformer(
    n: usize,
    bounds: &[BoundConstraint],
    chiral: &[ChiralConstraint],
    stereo_bonds: &[StereoBondConstraint],
    planar: &[PlanarQuadConstraint],
    seed: u64,
) -> Vec<[f32; 3]> {
    if n == 1 {
        return vec![[0.0, 0.0, 0.0]];
    }
    let mut rng = DetRng::from_seed(seed ^ 0x4B49_5445_3243_4F4E);

    // Sample symmetric trial distance matrix within [lower, min(upper, 12.0)] + smooth
    let mut dmat = vec![vec![0.0f64; n]; n];
    for b in bounds {
        let hi = (b.upper as f64).min(b.lower as f64 + 8.0);
        let u = (rng.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        let d = (b.lower as f64) + u * (hi - b.lower as f64).max(0.0);
        dmat[b.i][b.j] = d;
        dmat[b.j][b.i] = d;
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                if dmat[i][k] + dmat[k][j] < dmat[i][j] {
                    dmat[i][j] = dmat[i][k] + dmat[k][j];
                }
            }
        }
    }

    // Metric matrix G[i, j] = 0.5 * (D0[i]^2 + D0[j]^2 - D[i,j]^2)
    let mut d0_sq = vec![0.0f64; n];
    let mut tot_sq = 0.0f64;
    for i in 0..n {
        let mut s = 0.0f64;
        for j in 0..n {
            s += dmat[i][j] * dmat[i][j];
        }
        d0_sq[i] = s / (n as f64);
        tot_sq += s;
    }
    let mean_sq = tot_sq / ((n * n) as f64);
    for i in 0..n {
        d0_sq[i] -= 0.5 * mean_sq;
    }
    let mut gmat = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            gmat[i * n + j] = 0.5 * (d0_sq[i] + d0_sq[j] - dmat[i][j] * dmat[i][j]);
        }
    }

    // Top-3 deflated power iterations for 3D metric embedding
    let mut coords = vec![[0.0f32; 3]; n];
    let mut eigvecs: Vec<Vec<f64>> = Vec::with_capacity(3);
    for dim in 0..3 {
        let mut v: Vec<f64> = (0..n).map(|_| rng.next_gaussian_f64()).collect();
        let mut lam = 1.0f64;
        for _it in 0..35 {
            let mut w = vec![0.0f64; n];
            for i in 0..n {
                let row = &gmat[i * n..(i + 1) * n];
                let mut s = 0.0f64;
                for j in 0..n {
                    s += row[j] * v[j];
                }
                w[i] = s;
            }
            for prev in &eigvecs {
                let dot: f64 = w.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for i in 0..n {
                    w[i] -= dot * prev[i];
                }
            }
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm < 1e-10 {
                break;
            }
            lam = norm;
            for i in 0..n {
                v[i] = w[i] / norm;
            }
        }
        let scale = lam.max(0.05).sqrt();
        for i in 0..n {
            coords[i][dim] = (v[i] * scale) as f32;
        }
        // Deflate G <- G - lam * v * v^T
        for i in 0..n {
            for j in 0..n {
                gmat[i * n + j] -= lam * v[i] * v[j];
            }
        }
        eigvecs.push(v);
    }

    // 300-step analytical distance-bounds + chiral + stereo + planarity refinement
    for step in 0..300 {
        let lr = if step < 150 { 0.08f32 } else { 0.03f32 };
        let mut grad = vec![[0.0f32; 3]; n];

        for b in bounds {
            let dx = coords[b.i][0] - coords[b.j][0];
            let dy = coords[b.i][1] - coords[b.j][1];
            let dz = coords[b.i][2] - coords[b.j][2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
            let w = if b.is_bond {
                4.0
            } else if b.is_angle {
                2.0
            } else {
                0.5
            };
            let err = if d < b.lower {
                d - b.lower
            } else if d > b.upper {
                d - b.upper
            } else {
                0.0
            };
            if err != 0.0 {
                let f = (w * err / d).clamp(-2.0, 2.0);
                grad[b.i][0] += f * dx;
                grad[b.i][1] += f * dy;
                grad[b.i][2] += f * dz;
                grad[b.j][0] -= f * dx;
                grad[b.j][1] -= f * dy;
                grad[b.j][2] -= f * dz;
            }
        }

        for c in chiral {
            let (phi, g4) = dihedral_and_grad(
                coords[c.idxs[0]],
                coords[c.idxs[1]],
                coords[c.idxs[2]],
                coords[c.idxs[3]],
            );
            let de = if c.is_pos && phi < 0.58 {
                -1.5f32
            } else if !c.is_pos && phi > -0.58 {
                1.5f32
            } else {
                0.0
            };
            if de != 0.0 {
                for k in 0..4 {
                    for d in 0..3 {
                        grad[c.idxs[k]][d] += (de * g4[k][d]).clamp(-2.0, 2.0);
                    }
                }
            }
        }

        for sb in stereo_bonds {
            let (phi, g4) = dihedral_and_grad(
                coords[sb.idxs[0]],
                coords[sb.idxs[1]],
                coords[sb.idxs[2]],
                coords[sb.idxs[3]],
            );
            let aphi = phi.abs();
            let sgn = if phi < 0.0 { -1.0f32 } else { 1.0f32 };
            let de = if sb.is_trans && aphi < PI - 0.35 {
                -1.0f32 * sgn
            } else if !sb.is_trans && aphi > 0.35 {
                1.0f32 * sgn
            } else {
                0.0
            };
            if de != 0.0 {
                for k in 0..4 {
                    for d in 0..3 {
                        grad[sb.idxs[k]][d] += (de * g4[k][d]).clamp(-2.0, 2.0);
                    }
                }
            }
        }

        for pl in planar {
            let (phi, g4) = dihedral_and_grad(
                coords[pl.idxs[0]],
                coords[pl.idxs[1]],
                coords[pl.idxs[2]],
                coords[pl.idxs[3]],
            );
            if phi.abs() > 0.10 {
                let sgn = if phi < 0.0 { -0.8f32 } else { 0.8f32 };
                for k in 0..4 {
                    for d in 0..3 {
                        grad[pl.idxs[k]][d] += (sgn * g4[k][d]).clamp(-2.0, 2.0);
                    }
                }
            }
        }

        for i in 0..n {
            for d in 0..3 {
                coords[i][d] -= (lr * grad[i][d]).clamp(-0.35, 0.35);
            }
        }
    }

    // Center at centroid
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut cz = 0.0f64;
    for p in &coords {
        cx += p[0] as f64;
        cy += p[1] as f64;
        cz += p[2] as f64;
    }
    cx /= n as f64;
    cy /= n as f64;
    cz /= n as f64;
    for p in &mut coords {
        p[0] = (p[0] as f64 - cx) as f32;
        p[1] = (p[1] as f64 - cy) as f32;
        p[2] = (p[2] as f64 - cz) as f32;
    }
    coords
}

// ---------------------------------------------------------------------------
// 4. Receptor + Cofactor + Query Target Assembly, Pocket Crop & Featurizer
// ---------------------------------------------------------------------------

struct PreparedDockCase {
    case_inputs: CaseInputs,
    fixed_mask: Vec<bool>,         // [A_pad]
    fixed_coords: Vec<f32>,        // [A_pad * 3]
    query_atom_indices: Vec<usize>,// [N_lig] index in 0..A_pad -> index 0..N_lig in query SDF!
    chem: LigandChemistry,
    potentials: CroppedPotentials,
    build_report: serde_json::Value,
    crop_report: serde_json::Value,
}

struct CroppedPotentials {
    // 1. SymmetricChainCOMPotential
    atom_chain_id: Vec<usize>,     // [A_unpad]
    chain_sizes: Vec<usize>,       // [num_chains]
    sym_chain_pairs: Vec<(usize, usize)>,
    // 2. VDWOverlapPotential (pre-filtered to pairs where at least one atom is NOT fixed!)
    vdw_pairs: Vec<(usize, usize, f32)>, // (a, b, 0.775 * (vdw_a + vdw_b))
    // 3. PoseBustersPotential (pre-computed lower & upper bounds with buffers!)
    pb_bounds: Vec<(usize, usize, f32, f32)>, // (a, b, lower, upper)
    // 4. ChiralAtomPotential
    chiral: Vec<ChiralConstraint>,
    // 5. StereoBondPotential
    stereo_bonds: Vec<StereoBondConstraint>,
    // 6. PlanarBondPotential
    planar_impropers: Vec<PlanarQuadConstraint>,
}

fn prepare_apex_support_case(
    receptor_pdb: &Path,
    ligand_sdf: &Path,
    pbox: &PocketBox,
    seed: u64,
) -> Result<PreparedDockCase, ApexSupportError> {
    let pdb_text = fs::read_to_string(receptor_pdb).map_err(|e| {
        ApexSupportError::new("E_INPUT_MISSING", format!("read {}: {e}", receptor_pdb.display()))
    })?;
    let lig_parsed = parse_ligand_sdf_ex(ligand_sdf, true)
        .map_err(|e| ApexSupportError::new("E_LIGAND_PARSE", e))?;
    let chem = build_ligand_chemistry(lig_parsed, seed)?;

    // Parse receptor PDB into protein chains & non-water HETATM components
    #[derive(Clone)]
    struct RawAtom {
        name: String,
        pos: [f32; 3],
        occ: f32,
        order: usize,
    }
    struct RawRes {
        chain: String,
        resseq: i32,
        icode: char,
        name: String,
        atoms: Vec<RawAtom>,
    }
    let mut raw_residues: Vec<RawRes> = Vec::new();
    let mut in_model = false;
    let mut order_ctr = 0usize;
    let mut water_count = 0usize;

    for line in pdb_text.lines() {
        if line.starts_with("MODEL ") || line == "MODEL" {
            if in_model {
                break;
            }
            in_model = true;
            continue;
        }
        if line.starts_with("ENDMDL") {
            break;
        }
        if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) || line.len() < 54 {
            continue;
        }
        let atom_raw = &line[12..16];
        let elem_col = if line.len() >= 78 { &line[76..78] } else { "" };
        if is_pdb_hydrogen(atom_raw, elem_col) {
            continue;
        }
        let res_name = line[17..20].trim();
        if matches!(res_name, "HOH" | "WAT" | "DOD" | "H2O" | "SOL") {
            water_count += 1;
            continue;
        }
        let chain_name = {
            let s = line[21..22].trim();
            if s.is_empty() { "A".to_string() } else { s.to_string() }
        };
        let resseq: i32 = line[22..26]
            .trim()
            .parse()
            .map_err(|_| ApexSupportError::new("E_RECEPTOR_MAP", format!("bad resseq: {line}")))?;
        let icode = line.as_bytes()[26] as char;
        let x: f32 = line[30..38]
            .trim()
            .parse()
            .map_err(|_| ApexSupportError::new("E_RECEPTOR_MAP", "bad PDB X"))?;
        let y: f32 = line[38..46]
            .trim()
            .parse()
            .map_err(|_| ApexSupportError::new("E_RECEPTOR_MAP", "bad PDB Y"))?;
        let z: f32 = line[46..54]
            .trim()
            .parse()
            .map_err(|_| ApexSupportError::new("E_RECEPTOR_MAP", "bad PDB Z"))?;
        let occ: f32 = if line.len() >= 60 {
            line[54..60].trim().parse().unwrap_or(1.0)
        } else {
            1.0
        };

        let same_last = raw_residues.last().map_or(false, |r| {
            r.chain == chain_name && r.resseq == resseq && r.icode == icode && r.name == res_name
        });
        if !same_last {
            raw_residues.push(RawRes {
                chain: chain_name,
                resseq,
                icode,
                name: res_name.to_string(),
                atoms: Vec::new(),
            });
        }
        raw_residues.last_mut().unwrap().atoms.push(RawAtom {
            name: atom_raw.trim().to_string(),
            pos: [x, y, z],
            occ,
            order: order_ctr,
        });
        order_ctr += 1;
    }
    let _ = water_count;

    struct ProtRes {
        canon: &'static CanonicalResidue,
        letter1: u8,
        res_idx: usize,
        atoms: HashMap<String, [f32; 3]>,
    }
    struct ProtChain {
        name: String,
        residues: Vec<ProtRes>,
    }
    let mut prot_chains_order: Vec<String> = Vec::new();
    let mut prot_chains_map: HashMap<String, Vec<(i32, char, &'static CanonicalResidue, u8, HashMap<String, [f32; 3]>)>> =
        HashMap::new();
    let mut raw_components: Vec<(String, i32, String, HashMap<String, [f32; 3]>)> = Vec::new();

    for mut rr in raw_residues {
        rr.atoms
            .sort_by(|a, b| a.occ.total_cmp(&b.occ).then_with(|| a.order.cmp(&b.order)));
        let mut amap = HashMap::with_capacity(rr.atoms.len());
        for a in rr.atoms {
            let aname = if rr.name == "MSE" && a.name == "SE" {
                "SD".to_string()
            } else {
                a.name
            };
            amap.insert(aname, a.pos);
        }

        let has_backbone = amap.contains_key("N") && amap.contains_key("CA") && amap.contains_key("C");
        if let Some((letter1, norm_code3)) = pdb_amino_acid_info(&rr.name) {
            if has_backbone && (norm_code3 != rr.name || rr.name == "MSE" || canonical_by_letter(letter1).code3 == norm_code3) {
                let canon = canonical_by_letter(letter1);
                if !prot_chains_map.contains_key(&rr.chain) {
                    prot_chains_order.push(rr.chain.clone());
                    prot_chains_map.insert(rr.chain.clone(), Vec::new());
                }
                prot_chains_map
                    .get_mut(&rr.chain)
                    .unwrap()
                    .push((rr.resseq, rr.icode, canon, letter1, amap));
                continue;
            }
        }
        raw_components.push((rr.chain, rr.resseq, rr.name, amap));
    }

    if prot_chains_order.is_empty() {
        return Err(ApexSupportError::new("E_RECEPTOR_MAP", "no protein chains in receptor PDB"));
    }

    let mut prot_chains: Vec<ProtChain> = Vec::new();
    let mut total_prot_residues = 0usize;
    for cname in prot_chains_order {
        let raw_list = prot_chains_map.remove(&cname).unwrap();
        if raw_list.is_empty() {
            continue;
        }
        let first_seq = raw_list[0].0;
        let mut shift = 0i32;
        let mut prev_idx: Option<i32> = None;
        let mut residues = Vec::with_capacity(raw_list.len());
        for (resseq, icode, canon, letter1, amap) in raw_list {
            if !icode.is_whitespace() {
                shift += 1;
            }
            let ridx = resseq - first_seq + shift;
            if let Some(p) = prev_idx {
                if ridx <= p || ridx < 0 {
                    return Err(ApexSupportError::new(
                        "E_RES_NUMBERING",
                        format!("non-increasing residue numbering in chain {cname}"),
                    ));
                }
            } else if ridx < 0 {
                return Err(ApexSupportError::new("E_RES_NUMBERING", "negative residue index"));
            }
            prev_idx = Some(ridx);
            residues.push(ProtRes {
                canon,
                letter1,
                res_idx: ridx as usize,
                atoms: amap,
            });
        }
        total_prot_residues += residues.len();
        prot_chains.push(ProtChain {
            name: cname,
            residues,
        });
    }

    // Build global uncropped atom + token lists (`structure.py` + `Boltz2Tokenizer`)
    struct GlobalAtom {
        name: String,
        element: u8,
        charge: i8,
        known_coord: [f32; 3],
        known: bool,
        ref_pos: [f32; 3],
        uid_group: usize, // residue / molecule group id
    }
    struct GlobalToken {
        token_idx: usize,
        atom_start: usize,
        atom_num: usize,
        res_idx: usize,
        res_type: usize,
        chain_idx: usize,
        mol_type: i64,
        center_atom: usize,
        disto_atom: usize,
        center_coords: [f32; 3],
        resolved: bool,
        is_query: bool,
    }
    struct GlobalChain {
        name: String,
        mol_type: i64,
        entity_key: String,
        is_query: bool,
        msa_seq_by_res_idx: Vec<i64>,
    }

    let mut g_atoms: Vec<GlobalAtom> = Vec::new();
    let mut g_tokens: Vec<GlobalToken> = Vec::new();
    let mut g_chains: Vec<GlobalChain> = Vec::new();
    let mut g_token_bonds: Vec<(usize, usize, u8)> = Vec::new(); // (tok1, tok2, boltz_type_plus_1)
    let mut free_template_atoms = 0usize;
    let mut uid_counter = 0usize;

    // 1) Protein chains
    for pc in &prot_chains {
        let chain_idx = g_chains.len();
        let max_ridx = pc.residues.iter().map(|r| r.res_idx).max().unwrap_or(0);
        let mut dummy_msa = vec![TOKEN_GAP; max_ridx + 1];
        let seq_key: String = pc.residues.iter().map(|r| r.letter1 as char).collect();

        for pr in &pc.residues {
            dummy_msa[pr.res_idx] = prot_letter_to_token_id(pr.letter1 as char)
                .map_err(|e| ApexSupportError::new("E_RECEPTOR_MAP", e))?;
            let atom_start = g_atoms.len();
            let uid = uid_counter;
            uid_counter += 1;

            for ca in pr.canon.atoms {
                let (known_coord, known) = if let Some(&pos) = pr.atoms.get(ca.name) {
                    (pos, true)
                } else {
                    free_template_atoms += 1;
                    ([0.0, 0.0, 0.0], false)
                };
                g_atoms.push(GlobalAtom {
                    name: ca.name.to_string(),
                    element: ca.element,
                    charge: ca.charge,
                    known_coord,
                    known,
                    ref_pos: ca.confs[0],
                    uid_group: uid,
                });
            }
            let center_atom = atom_start + pr.canon.center_idx;
            let disto_atom = atom_start + pr.canon.disto_idx;
            let resolved = g_atoms[center_atom].known;
            let center_coords = g_atoms[center_atom].known_coord;
            let tidx = g_tokens.len();
            g_tokens.push(GlobalToken {
                token_idx: tidx,
                atom_start,
                atom_num: pr.canon.atoms.len(),
                res_idx: pr.res_idx,
                res_type: pr.canon.token_id,
                chain_idx,
                mol_type: MOL_PROTEIN,
                center_atom,
                disto_atom,
                center_coords,
                resolved,
                is_query: false,
            });
        }
        g_chains.push(GlobalChain {
            name: pc.name.clone(),
            mol_type: MOL_PROTEIN,
            entity_key: format!("PROT:{seq_key}"),
            is_query: false,
            msa_seq_by_res_idx: dummy_msa,
        });
    }

    // 2) Non-water HETATM components (`H1`, `H2`, ...) via `canonical_ccd`
    let mut components_kept = Vec::new();
    let mut components_dropped = Vec::new();
    for (orig_chain, resseq, comp_name, amap) in raw_components {
        let Some(tmpl) = lookup_ccd(&comp_name) else {
            components_dropped.push(json!({
                "chain": orig_chain,
                "resseq": resseq,
                "name": comp_name,
                "reason": "no_ccd"
            }));
            continue;
        };
        let matched_any = tmpl.atoms.iter().any(|a| amap.contains_key(a.name));
        if !matched_any {
            components_dropped.push(json!({
                "chain": orig_chain,
                "resseq": resseq,
                "name": comp_name,
                "reason": "no_matched_atoms"
            }));
            continue;
        }
        let comp_id = format!("H{}", components_kept.len() + 1);
        components_kept.push(json!({
            "id": comp_id,
            "chain": orig_chain,
            "resseq": resseq,
            "name": comp_name
        }));
        let chain_idx = g_chains.len();
        let uid = uid_counter;
        uid_counter += 1;
        let tok_base = g_tokens.len();
        for ca in tmpl.atoms {
            let a_idx = g_atoms.len();
            let (known_coord, known) = if let Some(&pos) = amap.get(ca.name) {
                (pos, true)
            } else {
                free_template_atoms += 1;
                ([0.0, 0.0, 0.0], false)
            };
            g_atoms.push(GlobalAtom {
                name: ca.name.to_string(),
                element: ca.atomic_num,
                charge: ca.charge,
                known_coord,
                known,
                ref_pos: ca.pos,
                uid_group: uid,
            });
            let tidx = g_tokens.len();
            g_tokens.push(GlobalToken {
                token_idx: tidx,
                atom_start: a_idx,
                atom_num: 1,
                res_idx: 0,
                res_type: 22, // UNK
                chain_idx,
                mol_type: MOL_NONPOLYMER,
                center_atom: a_idx,
                disto_atom: a_idx,
                center_coords: known_coord,
                resolved: known,
                is_query: false,
            });
        }
        for &(u, v, bt) in tmpl.bonds {
            g_token_bonds.push((tok_base + u as usize, tok_base + v as usize, bt + 1));
        }
        g_chains.push(GlobalChain {
            name: comp_id,
            mol_type: MOL_NONPOLYMER,
            entity_key: format!("CCD:{comp_name}"),
            is_query: false,
            msa_seq_by_res_idx: Vec::new(),
        });
    }

    // 3) Query Ligand (`LIG`): 1 token per heavy atom, `known = false`, `ref_pos = seeded_ref_pos`
    let query_chain_idx = g_chains.len();
    let query_uid = uid_counter;
    let query_tok_base = g_tokens.len();
    let n_query = chem.lig.atoms.len();
    if n_query > CROP_MAX_TOKENS || n_query > CROP_MAX_ATOMS {
        return Err(ApexSupportError::new(
            "E_LIGAND_TOO_LARGE",
            format!("query ligand has {n_query} heavy atoms"),
        ));
    }
    for (k, la) in chem.lig.atoms.iter().enumerate() {
        let a_idx = g_atoms.len();
        g_atoms.push(GlobalAtom {
            name: la.name.clone(),
            element: la.element,
            charge: la.charge,
            known_coord: [0.0, 0.0, 0.0],
            known: false,
            ref_pos: chem.seeded_ref_pos[k],
            uid_group: query_uid,
        });
        let tidx = g_tokens.len();
        g_tokens.push(GlobalToken {
            token_idx: tidx,
            atom_start: a_idx,
            atom_num: 1,
            res_idx: 0,
            res_type: 22, // UNK
            chain_idx: query_chain_idx,
            mol_type: MOL_NONPOLYMER,
            center_atom: a_idx,
            disto_atom: a_idx,
            center_coords: [0.0, 0.0, 0.0],
            resolved: true, // query ligand tokens are always resolved for cropping!
            is_query: true,
        });
    }
    for b in &chem.lig.bonds {
        g_token_bonds.push((query_tok_base + b.u, query_tok_base + b.v, b.bond_type + 1));
    }
    g_chains.push(GlobalChain {
        name: "LIG".to_string(),
        mol_type: MOL_NONPOLYMER,
        entity_key: "QUERY:LIG".to_string(),
        is_query: true,
        msa_seq_by_res_idx: Vec::new(),
    });

    // 4) Box-centered `pocket_crop` (`crop.py:26-89, 177-218`)
    let tokens_before = g_tokens.len();
    let dists: Vec<f64> = g_tokens
        .iter()
        .map(|t| {
            if t.is_query {
                -1.0
            } else {
                pbox.distance([
                    t.center_coords[0] as f64,
                    t.center_coords[1] as f64,
                    t.center_coords[2] as f64,
                ])
            }
        })
        .collect();

    let mut valid_order: Vec<usize> = g_tokens
        .iter()
        .filter(|t| t.resolved)
        .map(|t| t.token_idx)
        .collect();
    if valid_order.is_empty() {
        return Err(ApexSupportError::new("E_CROP", "no resolved tokens in receptor"));
    }
    // Stable sort by distance ascending (ties broken by token_idx ascending)
    valid_order.sort_by(|&a, &b| dists[a].total_cmp(&dists[b]).then_with(|| a.cmp(&b)));

    let mut cropped_set: HashSet<usize> = HashSet::new();
    let mut cropped_protein: HashSet<usize> = HashSet::new();
    let mut total_atoms = 0usize;

    for &tidx in &valid_order {
        let tok = &g_tokens[tidx];
        let chain_toks: Vec<&GlobalToken> = g_tokens
            .iter()
            .filter(|t| t.chain_idx == tok.chain_idx)
            .collect();

        let new_tok_ids: Vec<usize> = if chain_toks.len() <= CROP_NEIGHBORHOOD || tok.mol_type == MOL_NONPOLYMER {
            if tok.mol_type == MOL_NONPOLYMER && chain_toks.len() > CROP_NEIGHBORHOOD {
                // Nonpolymer tokens all share res_idx = 0 -> whole molecule selected together!
                chain_toks.iter().map(|t| t.token_idx).collect()
            } else {
                chain_toks.iter().map(|t| t.token_idx).collect()
            }
        } else {
            let min_bound = tok.res_idx.saturating_sub(CROP_NEIGHBORHOOD);
            let max_bound = tok.res_idx + CROP_NEIGHBORHOOD;
            let max_set: Vec<&GlobalToken> = chain_toks
                .into_iter()
                .filter(|t| t.res_idx >= min_bound && t.res_idx <= max_bound)
                .collect();
            let mut lo = tok.res_idx;
            let mut hi = tok.res_idx;
            let mut cur: Vec<usize> = max_set
                .iter()
                .filter(|t| t.res_idx == tok.res_idx)
                .map(|t| t.token_idx)
                .collect();
            while cur.len() < CROP_NEIGHBORHOOD {
                lo = lo.saturating_sub(1);
                hi += 1;
                cur = max_set
                    .iter()
                    .filter(|t| t.res_idx >= lo && t.res_idx <= hi)
                    .map(|t| t.token_idx)
                    .collect();
                if cur.len() == max_set.len() {
                    break;
                }
            }
            cur
        };

        let added: Vec<usize> = new_tok_ids
            .into_iter()
            .filter(|id| !cropped_set.contains(id))
            .collect();
        let added_atoms: usize = added.iter().map(|&id| g_tokens[id].atom_num).sum();
        let added_prot: usize = added
            .iter()
            .filter(|&&id| g_tokens[id].mol_type != MOL_NONPOLYMER)
            .count();

        if cropped_set.len() + added.len() > CROP_MAX_TOKENS
            || total_atoms + added_atoms > CROP_MAX_ATOMS
            || cropped_protein.len() + added_prot > CROP_MAX_TOKENS_PROTEIN
        {
            break;
        }
        for id in added {
            cropped_set.insert(id);
            if g_tokens[id].mol_type != MOL_NONPOLYMER {
                cropped_protein.insert(id);
            }
        }
        total_atoms += added_atoms;
    }

    let mut sel_tokens: Vec<usize> = cropped_set.into_iter().collect();
    sel_tokens.sort_unstable();
    let query_in_crop = sel_tokens.iter().filter(|&&id| g_tokens[id].is_query).count();
    if query_in_crop != n_query {
        return Err(ApexSupportError::new(
            "E_CROP",
            format!("query ligand missing after crop ({query_in_crop}/{n_query})"),
        ));
    }

    // Renumber kept chains -> contiguous `new_asym_id` 0..num_kept_chains, `entity_id`, `sym_id`
    let mut kept_old_chains: Vec<usize> = sel_tokens
        .iter()
        .map(|&id| g_tokens[id].chain_idx)
        .collect();
    kept_old_chains.sort_unstable();
    kept_old_chains.dedup();
    let mut old_chain_to_new: HashMap<usize, usize> = HashMap::new();
    let mut entity_keys: Vec<String> = Vec::new();
    let mut entity_sym_ctr: HashMap<i64, i64> = HashMap::new();
    let mut new_chain_entity: Vec<i64> = Vec::new();
    let mut new_chain_sym: Vec<i64> = Vec::new();

    for (new_c, &old_c) in kept_old_chains.iter().enumerate() {
        old_chain_to_new.insert(old_c, new_c);
        let ek = &g_chains[old_c].entity_key;
        let eid = if let Some(p) = entity_keys.iter().position(|k| k == ek) {
            p as i64
        } else {
            entity_keys.push(ek.clone());
            (entity_keys.len() - 1) as i64
        };
        let sid = *entity_sym_ctr.entry(eid).or_insert(0);
        *entity_sym_ctr.get_mut(&eid).unwrap() += 1;
        new_chain_entity.push(eid);
        new_chain_sym.push(sid);
    }

    // Build cropped atom & token arrays (`n_tok`, `n_atoms_unpad` -> padded to multiple of 32)
    let n_tok = sel_tokens.len();
    let mut old_tok_to_new: HashMap<usize, usize> = HashMap::with_capacity(n_tok);
    let mut old_atom_to_new: HashMap<usize, usize> = HashMap::new();
    let mut c_atoms: Vec<&GlobalAtom> = Vec::with_capacity(total_atoms);
    let mut atom_to_tok_idx: Vec<usize> = Vec::with_capacity(total_atoms);
    let mut atom_chain_id: Vec<usize> = Vec::with_capacity(total_atoms);
    let mut tok_rep_atom: Vec<usize> = Vec::with_capacity(n_tok);
    let mut query_atom_indices: Vec<usize> = Vec::with_capacity(n_query);

    for (new_ti, &old_ti) in sel_tokens.iter().enumerate() {
        old_tok_to_new.insert(old_ti, new_ti);
        let gt = &g_tokens[old_ti];
        let new_c = old_chain_to_new[&gt.chain_idx];
        let new_a0 = c_atoms.len();
        for oa in gt.atom_start..(gt.atom_start + gt.atom_num) {
            let na = c_atoms.len();
            old_atom_to_new.insert(oa, na);
            c_atoms.push(&g_atoms[oa]);
            atom_to_tok_idx.push(new_ti);
            atom_chain_id.push(new_c);
            if gt.is_query {
                query_atom_indices.push(na);
            }
        }
        let rep = old_atom_to_new.get(&gt.center_atom).copied().unwrap_or(new_a0);
        tok_rep_atom.push(rep);
    }

    let n_atoms_unpad = c_atoms.len();
    let n_atoms_pad = ((n_atoms_unpad + ATOMS_PER_WINDOW - 1) / ATOMS_PER_WINDOW) * ATOMS_PER_WINDOW;

    // Remap `uid_group` to contiguous `0..num_uids` and apply seeded `center_random_augmentation` on `ref_pos`!
    let mut uid_remap: HashMap<usize, i64> = HashMap::new();
    let mut ref_space_uid = vec![0i64; n_atoms_pad];
    for i in 0..n_atoms_unpad {
        let next_id = uid_remap.len() as i64;
        let u = *uid_remap.entry(c_atoms[i].uid_group).or_insert(next_id);
        ref_space_uid[i] = u;
    }
    let num_uids = uid_remap.len();
    let mut ref_pos = vec![0.0f32; n_atoms_pad * 3];
    for i in 0..n_atoms_unpad {
        ref_pos[i * 3..i * 3 + 3].copy_from_slice(&c_atoms[i].ref_pos);
    }
    {
        let mut aug_rng = DetRng::from_seed(seed);
        for uid in 0..(num_uids as i64) {
            let group: Vec<usize> = (0..n_atoms_unpad)
                .filter(|&i| ref_space_uid[i] == uid)
                .collect();
            if group.is_empty() {
                continue;
            }
            let mut mean = [0.0f64; 3];
            for &i in &group {
                for d in 0..3 {
                    mean[d] += ref_pos[i * 3 + d] as f64;
                }
            }
            for d in 0..3 {
                mean[d] /= group.len() as f64;
            }
            let rot = aug_rng.random_rotation_3x3();
            let tr = [
                aug_rng.next_gaussian_f64(),
                aug_rng.next_gaussian_f64(),
                aug_rng.next_gaussian_f64(),
            ];
            for &i in &group {
                let x = ref_pos[i * 3] as f64 - mean[0];
                let y = ref_pos[i * 3 + 1] as f64 - mean[1];
                let z = ref_pos[i * 3 + 2] as f64 - mean[2];
                // einsum("bmd,bds->bms", centered, R) + tr
                for s in 0..3 {
                    let v = x * rot[0][s] + y * rot[1][s] + z * rot[2][s] + tr[s];
                    ref_pos[i * 3 + s] = v as f32;
                }
            }
        }
    }

    let mut ref_charge = vec![0.0f32; n_atoms_pad];
    let mut ref_element = vec![0.0f32; n_atoms_pad * 128];
    let mut ref_atom_name_chars = vec![0.0f32; n_atoms_pad * 256];
    let mut atom_pad_mask = vec![false; n_atoms_pad];
    let mut atom_to_token = vec![0.0f32; n_atoms_pad * n_tok];
    let mut token_to_rep_atom = vec![0.0f32; n_tok * n_atoms_pad];
    let mut fixed_mask = vec![false; n_atoms_pad];
    let mut fixed_coords = vec![0.0f32; n_atoms_pad * 3];

    for i in 0..n_atoms_unpad {
        let ga = c_atoms[i];
        ref_charge[i] = ga.charge as f32;
        if (ga.element as usize) < 128 {
            ref_element[i * 128 + (ga.element as usize)] = 1.0;
        }
        ref_atom_name_chars[i * 256..(i + 1) * 256]
            .copy_from_slice(&encode_atom_name_one_hot(&ga.name));
        atom_pad_mask[i] = true;
        atom_to_token[i * n_tok + atom_to_tok_idx[i]] = 1.0;
        fixed_mask[i] = ga.known;
        if ga.known {
            fixed_coords[i * 3..i * 3 + 3].copy_from_slice(&ga.known_coord);
        }
    }
    for ti in 0..n_tok {
        token_to_rep_atom[ti * n_atoms_pad + tok_rep_atom[ti]] = 1.0;
    }

    // Token features & pocket conditioning (`BINDER>POCKET = 3`, `POCKET>BINDER = 2`, `max_distance = 6.0`)
    let mut res_type = vec![0.0f32; n_tok * NUM_TOKENS];
    let mut profile = vec![0.0f32; n_tok * NUM_TOKENS];
    let deletion_mean = vec![0.0f32; n_tok];
    let method_feature = vec![METHOD_XRAY; n_tok];
    let modified = vec![0i64; n_tok];
    let cyclic_period = vec![0.0f32; n_tok];
    let mut mol_type = vec![0i64; n_tok];
    let mut asym_id = vec![0i64; n_tok];
    let mut residue_index = vec![0i64; n_tok];
    let mut entity_id = vec![0i64; n_tok];
    let token_index: Vec<i64> = (0..n_tok as i64).collect();
    let mut sym_id = vec![0i64; n_tok];
    let token_pad_mask = vec![1.0f32; n_tok];
    let mut affinity_token_mask = vec![0.0f32; n_tok];
    let mut msa = vec![TOKEN_GAP; n_tok]; // S = 1 (`msa = empty`)

    let mut pocket_tok_indices = Vec::new();
    let mut query_tok_indices = Vec::new();

    for (new_ti, &old_ti) in sel_tokens.iter().enumerate() {
        let gt = &g_tokens[old_ti];
        let new_c = old_chain_to_new[&gt.chain_idx];
        res_type[new_ti * NUM_TOKENS + gt.res_type] = 1.0;
        let msa_tok = if gt.mol_type == MOL_PROTEIN {
            g_chains[gt.chain_idx].msa_seq_by_res_idx[gt.res_idx]
        } else {
            gt.res_type as i64
        };
        msa[new_ti] = msa_tok;
        profile[new_ti * NUM_TOKENS + (msa_tok as usize)] = 1.0;
        mol_type[new_ti] = gt.mol_type;
        asym_id[new_ti] = new_c as i64;
        residue_index[new_ti] = gt.res_idx as i64;
        entity_id[new_ti] = new_chain_entity[new_c];
        sym_id[new_ti] = new_chain_sym[new_c];
        if gt.is_query {
            affinity_token_mask[new_ti] = 1.0;
            query_tok_indices.push(new_ti);
        } else if gt.mol_type != MOL_NONPOLYMER && dists[old_ti] == 0.0 {
            pocket_tok_indices.push(new_ti);
        }
    }

    let mut token_bonds = vec![0.0f32; n_tok * n_tok];
    let mut type_bonds = vec![0i64; n_tok * n_tok];
    for &(ot1, ot2, btype_p1) in &g_token_bonds {
        if let (Some(&nt1), Some(&nt2)) = (old_tok_to_new.get(&ot1), old_tok_to_new.get(&ot2)) {
            token_bonds[nt1 * n_tok + nt2] = 1.0;
            token_bonds[nt2 * n_tok + nt1] = 1.0;
            type_bonds[nt1 * n_tok + nt2] = btype_p1 as i64;
            type_bonds[nt2 * n_tok + nt1] = btype_p1 as i64;
        }
    }

    // Contact conditioning: 5 one-hot channels (`0=UNSPECIFIED, 1=UNSELECTED, 2=POCKET>BINDER, 3=BINDER>POCKET, 4=CONTACT`)
    let mut cc_idx = vec![1usize; n_tok * n_tok]; // UNSELECTED = 1
    let mut contact_threshold = vec![0.0f32; n_tok * n_tok];
    for &p_ti in &pocket_tok_indices {
        for &q_ti in &query_tok_indices {
            cc_idx[q_ti * n_tok + p_ti] = 3; // BINDER>POCKET
            cc_idx[p_ti * n_tok + q_ti] = 2; // POCKET>BINDER
            contact_threshold[q_ti * n_tok + p_ti] = POCKET_MAX_DISTANCE;
            contact_threshold[p_ti * n_tok + q_ti] = POCKET_MAX_DISTANCE;
        }
    }
    if cc_idx.iter().all(|&x| x == 1) {
        cc_idx.fill(0); // All UNSELECTED -> UNSPECIFIED (`featurizerv2.py:1018`)
    }
    let mut contact_conditioning = vec![0.0f32; n_tok * n_tok * 5];
    for ij in 0..(n_tok * n_tok) {
        contact_conditioning[ij * 5 + cc_idx[ij]] = 1.0;
    }

    let case_inputs = CaseInputs {
        n_atoms: n_atoms_pad,
        n_tokens: n_tok,
        n_msa: 1,
        ref_pos,
        ref_charge,
        ref_element,
        ref_atom_name_chars,
        ref_space_uid,
        atom_pad_mask,
        atom_to_token,
        token_to_rep_atom,
        res_type,
        profile: profile.clone(),
        deletion_mean: deletion_mean.clone(),
        profile_affinity: profile,
        deletion_mean_affinity: deletion_mean,
        method_feature,
        modified,
        cyclic_period,
        mol_type,
        asym_id,
        residue_index,
        entity_id,
        token_index,
        sym_id,
        token_bonds,
        type_bonds,
        contact_conditioning,
        contact_threshold,
        token_pad_mask,
        affinity_token_mask,
        coords: fixed_coords.clone(),
        msa,
        has_deletion: vec![0u8; n_tok],
        deletion_value: vec![0.0f32; n_tok],
        msa_paired: vec![0.0f32; n_tok],
        msa_mask: vec![1.0f32; n_tok],
    };

    // 5) Build cropped physical potential constraint tables mapped to global cropped atom indices!
    let num_kept_chains = kept_old_chains.len();
    let mut chain_sizes = vec![0usize; num_kept_chains];
    for &c in &atom_chain_id {
        chain_sizes[c] += 1;
    }
    let mut sym_chain_pairs = Vec::new();
    for c1 in 0..num_kept_chains {
        for c2 in (c1 + 1)..num_kept_chains {
            if new_chain_entity[c1] == new_chain_entity[c2]
                && chain_sizes[c1] > 1
                && chain_sizes[c2] > 1
            {
                sym_chain_pairs.push((c1, c2));
            }
        }
    }

    // VDWOverlapPotential: inter-chain pairs with both chains having size > 1 and at least one free atom!
    let mut vdw_pairs = Vec::new();
    for i in 0..n_atoms_unpad {
        let ci = atom_chain_id[i];
        if chain_sizes[ci] <= 1 {
            continue;
        }
        let ri = BOLTZ_VDW_RADII[c_atoms[i].element as usize];
        for j in (i + 1)..n_atoms_unpad {
            let cj = atom_chain_id[j];
            if ci == cj || chain_sizes[cj] <= 1 {
                continue;
            }
            if fixed_mask[i] && fixed_mask[j] {
                continue; // both fixed -> gradient is zeroed anyway!
            }
            let rj = BOLTZ_VDW_RADII[c_atoms[j].element as usize];
            vdw_pairs.push((i, j, (1.0 - 0.225) * (ri + rj)));
        }
    }

    // PoseBustersPotential on query ligand atoms (`potentials.py:386-423`: bond_buffer=0.125, angle_buffer=0.125, clash_buffer=0.10)
    let mut pb_bounds = Vec::with_capacity(chem.bounds.len());
    for b in &chem.bounds {
        let ga = query_atom_indices[b.i];
        let gb = query_atom_indices[b.j];
        let mut lb = b.lower;
        let mut ub = b.upper;
        if b.is_bond && !b.is_angle {
            lb *= 1.0 - 0.125;
            ub *= 1.0 + 0.125;
        } else if !b.is_bond && b.is_angle {
            lb *= 1.0 - 0.125;
            ub *= 1.0 + 0.125;
        } else if b.is_bond && b.is_angle {
            lb *= 1.0 - 0.125;
            ub *= 1.0 + 0.125;
        } else {
            lb *= 1.0 - 0.10;
            ub = f32::INFINITY;
        }
        let vi = BOLTZ_VDW_RADII[c_atoms[ga].element as usize];
        let vj = BOLTZ_VDW_RADII[c_atoms[gb].element as usize];
        let cutoff = 0.35 + 0.5 * (vi + vj);
        if !b.is_bond {
            lb = lb.max(cutoff);
        } else {
            ub = ub.min(cutoff);
        }
        pb_bounds.push((ga, gb, lb, ub));
    }

    let map_quad = |q: [usize; 4]| -> [usize; 4] {
        [
            query_atom_indices[q[0]],
            query_atom_indices[q[1]],
            query_atom_indices[q[2]],
            query_atom_indices[q[3]],
        ]
    };
    let chiral_mapped: Vec<ChiralConstraint> = chem
        .chiral
        .iter()
        .map(|c| ChiralConstraint {
            idxs: map_quad(c.idxs),
            is_pos: c.is_pos,
        })
        .collect();
    let stereo_mapped: Vec<StereoBondConstraint> = chem
        .stereo_bonds
        .iter()
        .map(|s| StereoBondConstraint {
            idxs: map_quad(s.idxs),
            is_trans: s.is_trans,
        })
        .collect();
    let planar_mapped: Vec<PlanarQuadConstraint> = chem
        .planar_impropers
        .iter()
        .map(|p| PlanarQuadConstraint {
            idxs: map_quad(p.idxs),
        })
        .collect();

    let potentials = CroppedPotentials {
        atom_chain_id,
        chain_sizes,
        sym_chain_pairs,
        vdw_pairs,
        pb_bounds,
        chiral: chiral_mapped,
        stereo_bonds: stereo_mapped,
        planar_impropers: planar_mapped,
    };

    // Reports matching `support-5V8O/result.json`
    let mut comps_after: Vec<String> = kept_old_chains
        .iter()
        .filter(|&&oc| g_chains[oc].mol_type == MOL_NONPOLYMER && !g_chains[oc].is_query)
        .map(|&oc| g_chains[oc].name.clone())
        .collect();
    comps_after.sort();
    let max_box_dist = sel_tokens
        .iter()
        .map(|&ot| dists[ot])
        .filter(|&d| d >= 0.0)
        .fold(0.0f64, f64::max);

    let build_report = json!({
        "protein_residues": total_prot_residues,
        "components_kept": components_kept,
        "components_dropped": components_dropped,
        "free_template_atoms": free_template_atoms,
        "query_heavy_atoms": n_query,
    });
    let crop_report = json!({
        "tokens_before": tokens_before,
        "tokens_after": n_tok,
        "protein_tokens_after": cropped_protein.len(),
        "atoms_after": n_atoms_unpad,
        "query_tokens": n_query,
        "components_after": comps_after,
        "max_selected_box_dist_A": max_box_dist,
        "pocket_contacts": pocket_tok_indices.len(),
    });

    Ok(PreparedDockCase {
        case_inputs,
        fixed_mask,
        fixed_coords,
        query_atom_indices,
        chem,
        potentials,
        build_report,
        crop_report,
    })
}

// ---------------------------------------------------------------------------
// 5. Analytical Physical Guidance Gradient (`potentials.py:670-754`)
// ---------------------------------------------------------------------------

fn apply_physical_guidance_sample(
    x0: &mut [f32], // [A_pad * 3], modified in-place with fixed atoms frozen!
    n_atoms_unpad: usize,
    fixed_mask: &[bool],
    pots: &CroppedPotentials,
    steering_t: f32,
) {
    let n_pad = fixed_mask.len();
    let mut upd = vec![0.0f32; n_pad * 3];
    let mut cur = vec![0.0f32; n_pad * 3];
    let mut grad = vec![0.0f32; n_pad * 3];

    let vdw_weight = if steering_t <= 0.4 { 0.125f32 } else { 0.0f32 };
    let sym_buf = 1.0f32
        + 4.0f32 * ((-2.0f32 * steering_t).exp() - 1.0f32) / ((-2.0f32).exp() - 1.0f32);

    for gd_step in 0..NUM_GD_STEPS {
        for k in 0..(n_atoms_unpad * 3) {
            cur[k] = x0[k] + upd[k];
            grad[k] = 0.0;
        }

        // 1. SymmetricChainCOMPotential (interval=4, weight=0.5)
        if !pots.sym_chain_pairs.is_empty() && gd_step % 4 == 0 {
            let nc = pots.chain_sizes.len();
            let mut coms = vec![[0.0f32; 3]; nc];
            for i in 0..n_atoms_unpad {
                let c = pots.atom_chain_id[i];
                let inv = 1.0f32 / (pots.chain_sizes[c].max(1) as f32);
                coms[c][0] += cur[i * 3] * inv;
                coms[c][1] += cur[i * 3 + 1] * inv;
                coms[c][2] += cur[i * 3 + 2] * inv;
            }
            let mut c_grad = vec![[0.0f32; 3]; nc];
            for &(c1, c2) in &pots.sym_chain_pairs {
                let dx = coms[c1][0] - coms[c2][0];
                let dy = coms[c1][1] - coms[c2][1];
                let dz = coms[c1][2] - coms[c2][2];
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                if r < sym_buf && r > 1e-7 {
                    let f = -0.5f32 / r; // weight=0.5 * dEnergy(-1) * r_hat
                    c_grad[c1][0] += f * dx;
                    c_grad[c1][1] += f * dy;
                    c_grad[c1][2] += f * dz;
                    c_grad[c2][0] -= f * dx;
                    c_grad[c2][1] -= f * dy;
                    c_grad[c2][2] -= f * dz;
                }
            }
            // Note: Potential.compute_gradient broadcasts COM gradient to chain atoms (`grad_atom[..., com_index, :]`)
            for i in 0..n_atoms_unpad {
                if !fixed_mask[i] {
                    let c = pots.atom_chain_id[i];
                    grad[i * 3] += c_grad[c][0];
                    grad[i * 3 + 1] += c_grad[c][1];
                    grad[i * 3 + 2] += c_grad[c][2];
                }
            }
        }

        // 2. VDWOverlapPotential (interval=5, weight=0.125 when steering_t <= 0.4)
        if vdw_weight > 0.0 && gd_step % 5 == 0 {
            for &(a, b, lb) in &pots.vdw_pairs {
                let dx = cur[a * 3] - cur[b * 3];
                let dy = cur[a * 3 + 1] - cur[b * 3 + 1];
                let dz = cur[a * 3 + 2] - cur[b * 3 + 2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < lb * lb && r2 > 1e-12 {
                    let inv_r = 1.0f32 / r2.sqrt();
                    let f = -vdw_weight * inv_r; // dEnergy = -1
                    if !fixed_mask[a] {
                        grad[a * 3] += f * dx;
                        grad[a * 3 + 1] += f * dy;
                        grad[a * 3 + 2] += f * dz;
                    }
                    if !fixed_mask[b] {
                        grad[b * 3] -= f * dx;
                        grad[b * 3 + 1] -= f * dy;
                        grad[b * 3 + 2] -= f * dz;
                    }
                }
            }
        }

        // 3. PoseBustersPotential (interval=1, weight=0.01)
        for &(a, b, lb, ub) in &pots.pb_bounds {
            let dx = cur[a * 3] - cur[b * 3];
            let dy = cur[a * 3 + 1] - cur[b * 3 + 1];
            let dz = cur[a * 3 + 2] - cur[b * 3 + 2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r > 1e-7 {
                let de = if r < lb {
                    -0.01f32
                } else if r > ub {
                    0.01f32
                } else {
                    0.0
                };
                if de != 0.0 {
                    let f = de / r;
                    grad[a * 3] += f * dx;
                    grad[a * 3 + 1] += f * dy;
                    grad[a * 3 + 2] += f * dz;
                    grad[b * 3] -= f * dx;
                    grad[b * 3 + 1] -= f * dy;
                    grad[b * 3 + 2] -= f * dz;
                }
            }
        }

        // 4. ChiralAtomPotential (interval=1, weight=0.10, buffer=0.52360)
        let get_pt = |c_arr: &[f32], idx: usize| [c_arr[idx * 3], c_arr[idx * 3 + 1], c_arr[idx * 3 + 2]];
        for ch in &pots.chiral {
            let (phi, g4) = dihedral_and_grad(
                get_pt(&cur, ch.idxs[0]),
                get_pt(&cur, ch.idxs[1]),
                get_pt(&cur, ch.idxs[2]),
                get_pt(&cur, ch.idxs[3]),
            );
            let de = if ch.is_pos && phi < 0.52360 {
                -0.10f32
            } else if !ch.is_pos && phi > -0.52360 {
                0.10f32
            } else {
                0.0
            };
            if de != 0.0 {
                for k in 0..4 {
                    let idx = ch.idxs[k];
                    if !fixed_mask[idx] {
                        grad[idx * 3] += de * g4[k][0];
                        grad[idx * 3 + 1] += de * g4[k][1];
                        grad[idx * 3 + 2] += de * g4[k][2];
                    }
                }
            }
        }

        // 5. StereoBondPotential (interval=1, weight=0.05, buffer=0.52360, AbsDihedral)
        for sb in &pots.stereo_bonds {
            let (phi, g4) = dihedral_and_grad(
                get_pt(&cur, sb.idxs[0]),
                get_pt(&cur, sb.idxs[1]),
                get_pt(&cur, sb.idxs[2]),
                get_pt(&cur, sb.idxs[3]),
            );
            let aphi = phi.abs();
            let sgn = if phi < 0.0 { -1.0f32 } else { 1.0f32 };
            let de = if sb.is_trans && aphi < (PI - 0.52360) {
                -0.05f32 * sgn
            } else if !sb.is_trans && aphi > 0.52360 {
                0.05f32 * sgn
            } else {
                0.0
            };
            if de != 0.0 {
                for k in 0..4 {
                    let idx = sb.idxs[k];
                    if !fixed_mask[idx] {
                        grad[idx * 3] += de * g4[k][0];
                        grad[idx * 3 + 1] += de * g4[k][1];
                        grad[idx * 3 + 2] += de * g4[k][2];
                    }
                }
            }
        }

        // 6. PlanarBondPotential (interval=1, weight=0.05, buffer=0.26180, AbsDihedral)
        for pl in &pots.planar_impropers {
            let (phi, g4) = dihedral_and_grad(
                get_pt(&cur, pl.idxs[0]),
                get_pt(&cur, pl.idxs[1]),
                get_pt(&cur, pl.idxs[2]),
                get_pt(&cur, pl.idxs[3]),
            );
            let aphi = phi.abs();
            if aphi > 0.26180 {
                let de = if phi < 0.0 { -0.05f32 } else { 0.05f32 };
                for k in 0..4 {
                    let idx = pl.idxs[k];
                    if !fixed_mask[idx] {
                        grad[idx * 3] += de * g4[k][0];
                        grad[idx * 3 + 1] += de * g4[k][1];
                        grad[idx * 3 + 2] += de * g4[k][2];
                    }
                }
            }
        }

        for i in 0..n_atoms_unpad {
            if !fixed_mask[i] {
                upd[i * 3] -= grad[i * 3];
                upd[i * 3 + 1] -= grad[i * 3 + 1];
                upd[i * 3 + 2] -= grad[i * 3 + 2];
            }
        }
    }

    for i in 0..n_atoms_unpad {
        if !fixed_mask[i] {
            x0[i * 3] += upd[i * 3];
            x0[i * 3 + 1] += upd[i * 3 + 1];
            x0[i * 3 + 2] += upd[i * 3 + 2];
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Fixed-Receptor `kite_sample` Loop, 3D Filter & Kekulé V2000 SDF Writer
// ---------------------------------------------------------------------------

fn sample_schedule(num_steps: usize) -> Vec<f64> {
    let inv_rho = 1.0 / RHO;
    let s_max_r = SIGMA_MAX.powf(inv_rho);
    let s_min_r = SIGMA_MIN.powf(inv_rho);
    let mut sigmas = Vec::with_capacity(num_steps + 1);
    for step in 0..num_steps {
        let frac = (step as f64) / ((num_steps - 1) as f64);
        let s = (s_max_r + frac * (s_min_r - s_max_r)).powf(RHO) * SIGMA_DATA;
        sigmas.push(s);
    }
    sigmas.push(0.0);
    sigmas
}

fn check_and_repair_pose(chem: &LigandChemistry, pose_xyz: &mut [[f32; 3]]) -> (bool, &'static str) {
    let n = chem.lig.atoms.len();
    if !pose_xyz
        .iter()
        .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
    {
        return (false, "nonfinite");
    }

    // 1. `repair_pseudo_stereo` (`filters.py:92-124`): swap terminal O/S pair if pseudo center inverted
    for &(center, [ta, tb]) in &chem.pseudo_centers {
        for ch in &chem.chiral {
            if ch.idxs[3] == center {
                let (phi, _) = dihedral_and_grad(
                    pose_xyz[ch.idxs[0]],
                    pose_xyz[ch.idxs[1]],
                    pose_xyz[ch.idxs[2]],
                    pose_xyz[ch.idxs[3]],
                );
                if (phi > 0.0) != ch.is_pos {
                    pose_xyz.swap(ta, tb);
                }
                break;
            }
        }
    }

    // 2. 3D ConnectTheDots `connectivity_matches` (`filters.py:31-43`, exact RDKit cutoff `Rcov_i + Rcov_j + 0.45`)
    let mut query_edges: HashSet<(usize, usize)> = HashSet::with_capacity(chem.lig.bonds.len());
    for b in &chem.lig.bonds {
        let lo = b.u.min(b.v);
        let hi = b.u.max(b.v);
        query_edges.insert((lo, hi));
    }
    let mut pose_edges: HashSet<(usize, usize)> = HashSet::with_capacity(chem.lig.bonds.len());
    for i in 0..n {
        let ri = RCOV_RADII[chem.lig.atoms[i].element as usize];
        for j in (i + 1)..n {
            let rj = RCOV_RADII[chem.lig.atoms[j].element as usize];
            let cutoff = ri + rj + 0.45f32;
            let dx = pose_xyz[i][0] - pose_xyz[j][0];
            let dy = pose_xyz[i][1] - pose_xyz[j][1];
            let dz = pose_xyz[i][2] - pose_xyz[j][2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d <= cutoff {
                if d < 0.40 {
                    return (false, "connectivity");
                }
                pose_edges.insert((i, j));
            }
        }
    }
    if pose_edges != query_edges {
        return (false, "connectivity");
    }

    // 3. Tetrahedral chirality check (`filters.py:136-137`)
    for ch in &chem.chiral {
        let (phi, _) = dihedral_and_grad(
            pose_xyz[ch.idxs[0]],
            pose_xyz[ch.idxs[1]],
            pose_xyz[ch.idxs[2]],
            pose_xyz[ch.idxs[3]],
        );
        if phi.abs() < 0.08 || (phi > 0.0) != ch.is_pos {
            return (false, "chirality");
        }
    }

    // 4. Double-bond E/Z stereo check (`filters.py:138-139`)
    for sb in &chem.stereo_bonds {
        let (phi, _) = dihedral_and_grad(
            pose_xyz[sb.idxs[0]],
            pose_xyz[sb.idxs[1]],
            pose_xyz[sb.idxs[2]],
            pose_xyz[sb.idxs[3]],
        );
        if (phi.abs() > 0.5 * PI) != sb.is_trans {
            return (false, "double_bond_stereo");
        }
    }

    (true, "ok")
}

fn resolve_kekule_bond_orders(chem: &LigandChemistry) -> Vec<u8> {
    if chem.lig.bonds.iter().all(|b| matches!(b.raw_order, 1..=3)) {
        return chem.lig.bonds.iter().map(|b| b.raw_order).collect();
    }
    // Input SDF used MDL bond order 4 (aromatic): assign alternating Kekulé 1/2 orders
    let n = chem.lig.atoms.len();
    let nb = chem.lig.bonds.len();
    let mut orders: Vec<u8> = chem
        .lig
        .bonds
        .iter()
        .map(|b| if matches!(b.raw_order, 1..=3) { b.raw_order } else { 1 })
        .collect();
    let arom_edges: Vec<usize> = (0..nb)
        .filter(|&bi| !matches!(chem.lig.bonds[bi].raw_order, 1..=3))
        .collect();
    let mut need_dbl = vec![false; n];
    for &bi in &arom_edges {
        let b = &chem.lig.bonds[bi];
        for &at in &[b.u, b.v] {
            let z = chem.lig.atoms[at].element;
            let q = chem.lig.atoms[at].charge;
            let deg = chem.lig.bonds.iter().filter(|e| e.u == at || e.v == at).count() + chem.lig.tot_hs[at];
            let has_explicit_dbl = chem
                .lig
                .bonds
                .iter()
                .any(|e| (e.u == at || e.v == at) && e.raw_order == 2);
            if !has_explicit_dbl {
                let wants = match z {
                    6 => deg == 3 && q == 0,
                    7 => (deg == 2 && q == 0) || (deg == 3 && q == 1),
                    _ => false,
                };
                if wants {
                    need_dbl[at] = true;
                }
            }
        }
    }
    fn backtrack(
        idx: usize,
        arom_edges: &[usize],
        bonds: &[super::featurizer::LigandBond],
        need: &mut [bool],
        orders: &mut [u8],
    ) -> bool {
        let Some(u) = need.iter().position(|&x| x) else {
            return true;
        };
        for &bi in &arom_edges[idx..] {
            let b = &bonds[bi];
            let v = if b.u == u {
                b.v
            } else if b.v == u {
                b.u
            } else {
                continue;
            };
            if need[v] {
                need[u] = false;
                need[v] = false;
                orders[bi] = 2;
                if backtrack(0, arom_edges, bonds, need, orders) {
                    return true;
                }
                orders[bi] = 1;
                need[u] = true;
                need[v] = true;
            }
        }
        false
    }
    let _ = backtrack(0, &arom_edges, &chem.lig.bonds, &mut need_dbl, &mut orders);
    orders
}

fn format_v2000_sdf_record(
    mol_name: &str,
    chem: &LigandChemistry,
    xyz: &[[f32; 3]],
    props: &[(&str, String)],
) -> String {
    let na = chem.lig.atoms.len();
    let nb = chem.lig.bonds.len();
    let kekule_orders = resolve_kekule_bond_orders(chem);
    let mut out = String::with_capacity(2048);
    out.push_str(mol_name);
    out.push_str("\n     RDKit          3D\n\n");
    out.push_str(&format!("{na:3}{nb:3}  0  0  0  0  0  0  0  0999 V2000\n"));

    let mut charged: Vec<(usize, i8)> = Vec::new();
    for (i, a) in chem.lig.atoms.iter().enumerate() {
        let sym_raw = canonical_symbol(a.element);
        // Title-case 2-letter symbols (e.g. "CL" -> "Cl", "BR" -> "Br") per standard MDL V2000!
        let sym = if sym_raw.len() == 2 {
            let mut s = sym_raw[0..1].to_ascii_uppercase();
            s.push_str(&sym_raw[1..2].to_ascii_lowercase());
            s
        } else {
            sym_raw.to_string()
        };
        if a.charge != 0 {
            charged.push((i + 1, a.charge));
        }
        out.push_str(&format!(
            "{:10.4}{:10.4}{:10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n",
            xyz[i][0], xyz[i][1], xyz[i][2], sym
        ));
    }
    for (bi, b) in chem.lig.bonds.iter().enumerate() {
        let bo = kekule_orders[bi].clamp(1, 3);
        out.push_str(&format!("{:3}{:3}{:3}  0\n", b.u + 1, b.v + 1, bo));
    }
    for chunk in charged.chunks(8) {
        out.push_str(&format!("M  CHG{:3}", chunk.len()));
        for &(idx1, q) in chunk {
            out.push_str(&format!(" {:3} {:3}", idx1, q));
        }
        out.push('\n');
    }
    out.push_str("M  END\n");
    for (k, v) in props {
        out.push_str(&format!(">  <{k}>\n{v}\n\n"));
    }
    out.push_str("$$$$\n");
    out
}

pub fn run_apex_support_cli(
    ptx_source: &str,
    weights_path: Option<&Path>,
    receptor_pdb: &Path,
    box_path: &Path,
    ligand_sdf: &Path,
    out_dir: &Path,
    seed: u64,
) -> i32 {
    let t0 = Instant::now();
    let mut timings = serde_json::Map::new();
    let mut mark = Instant::now();
    let mut lap = |name: &str, map: &mut serde_json::Map<String, serde_json::Value>| {
        let now = Instant::now();
        let s = (now - mark).as_secs_f64();
        map.insert(name.to_string(), json!((s * 10000.0).round() / 10000.0));
        mark = now;
    };

    if out_dir.exists() {
        eprintln!("KITE2: Output directory already exists: {}", out_dir.display());
        return 2;
    }
    if let Err(e) = fs::create_dir_all(out_dir.join(".kite2-inputs")) {
        eprintln!("KITE2: Cannot create {}: {e}", out_dir.display());
        return 2;
    }

    let box_json_staged = out_dir.join(".kite2-inputs/box.json");
    let config_staged = out_dir.join(".kite2-inputs/config.txt");

    let mut result = json!({
        "status": serde_json::Value::Null,
        "seed": seed,
        "kite2_version": KITE2_VERSION,
        "config": {
            "mode": "inpaint",
            "crop_neighborhood": CROP_NEIGHBORHOOD,
            "crop_max_tokens": CROP_MAX_TOKENS,
            "crop_max_tokens_protein": CROP_MAX_TOKENS_PROTEIN,
            "crop_max_atoms": CROP_MAX_ATOMS,
            "pocket_condition": true,
            "recycling_steps": RECYCLING_STEPS,
            "sampling_steps": SAMPLING_STEPS,
            "diffusion_samples": DIFFUSION_SAMPLES,
            "max_parallel_samples": MAX_PARALLEL_SAMPLES,
            "step_scale": STEP_SCALE,
            "guidance": "physical",
            "refine": "none",
            "rescore": "none",
            "skip_confidence": true,
            "matmul_precision": "highest"
        },
        "config_sha": KITE2_CONFIG_SHA,
        "inputs": {
            "receptor_pdb": receptor_pdb.display().to_string(),
            "box_json": box_json_staged.display().to_string(),
            "query_sdf": ligand_sdf.display().to_string(),
            "receptor_pdbqt": "None",
            "query_pdbqt": "None"
        }
    });

    let mut inner = || -> Result<i32, ApexSupportError> {
        if !receptor_pdb.is_file() {
            return Err(ApexSupportError::new(
                "E_INPUT_MISSING",
                format!("receptor not found: {}", receptor_pdb.display()),
            ));
        }
        if !ligand_sdf.is_file() {
            return Err(ApexSupportError::new(
                "E_INPUT_MISSING",
                format!("ligand not found: {}", ligand_sdf.display()),
            ));
        }
        let pbox = PocketBox::load(box_path)?;
        let _ = fs::write(&config_staged, &pbox.raw_config_text);
        let _ = fs::write(
            &box_json_staged,
            format!(
                "{}\n",
                json!({ "center_A": pbox.center, "size_A": pbox.size })
            ),
        );
        lap("verify_base", &mut timings);

        let (store, _payload_bytes) = super::kaff::KaffStore::load_from_path_or_self(weights_path)
            .map_err(|e| ApexSupportError::new("E_WEIGHT_CACHE", e))?;
        let engine = Boltz2GpuEngine::load_for_mode(ptx_source, &store, false, true)
            .map_err(|e| {
                if e.to_ascii_lowercase().contains("out of memory") || e.contains("CUDA error 2 ") {
                    ApexSupportError::new("E_OOM", e)
                } else {
                    ApexSupportError::new("E_INTERNAL", e)
                }
            })?;
        drop(store);
        lap("load_model", &mut timings);

        let prep = prepare_apex_support_case(receptor_pdb, ligand_sdf, &pbox, seed)?;
        result["build"] = prep.build_report;
        result["crop"] = prep.crop_report;
        lap("build_crop_featurize", &mut timings);

        // Run Shared Trunk (1 recycle = 2 passes, S = 1) + DiffusionConditioning + 30-step Inpaint Sampling
        engine.ctx.reset_peak_stats();
        let (s_inputs, s_trunk, z_trunk, rel_pos, _trunk_s) = engine
            .run_trunk_only(&prep.case_inputs, RECYCLING_STEPS)
            .map_err(|e| ApexSupportError::new("E_INTERNAL", e))?;
        let cond = engine
            .prepare_diffusion_conditioning(&prep.case_inputs, &s_inputs, &s_trunk, &z_trunk, &rel_pos)
            .map_err(|e| ApexSupportError::new("E_INTERNAL", e))?;
        let diff_sc = DiffusionScratch::allocate(&engine.ctx, &cond, MAX_PARALLEL_SAMPLES)
            .map_err(|e| ApexSupportError::new("E_OOM", e))?;

        let a_pad = prep.case_inputs.n_atoms;
        let a_unpad = prep.potentials.atom_chain_id.len();
        let m_tot = DIFFUSION_SAMPLES;

        // Center fixed receptor coordinates (`sampler.py:100-106`)
        let mut center = [0.0f64; 3];
        let mut fixed_cnt = 0usize;
        for i in 0..a_pad {
            if prep.fixed_mask[i] {
                center[0] += prep.fixed_coords[i * 3] as f64;
                center[1] += prep.fixed_coords[i * 3 + 1] as f64;
                center[2] += prep.fixed_coords[i * 3 + 2] as f64;
                fixed_cnt += 1;
            }
        }
        let f_denom = fixed_cnt.max(1) as f64;
        center[0] /= f_denom;
        center[1] /= f_denom;
        center[2] /= f_denom;

        let mut known = vec![0.0f32; a_pad * 3];
        for i in 0..a_pad {
            if prep.fixed_mask[i] {
                known[i * 3] = (prep.fixed_coords[i * 3] as f64 - center[0]) as f32;
                known[i * 3 + 1] = (prep.fixed_coords[i * 3 + 1] as f64 - center[1]) as f32;
                known[i * 3 + 2] = (prep.fixed_coords[i * 3 + 2] as f64 - center[2]) as f32;
            }
        }

        let sigmas = sample_schedule(SAMPLING_STEPS);
        let mut rng = DetRng::from_seed(seed ^ 0x5341_4D50_4C45_5632);
        let init_sigma = sigmas[0] as f32;

        let mut atom_coords = vec![0.0f32; m_tot * a_pad * 3];
        for s in 0..m_tot {
            let base = s * a_pad * 3;
            for i in 0..a_pad {
                for d in 0..3 {
                    let noise = init_sigma * (rng.next_gaussian_f64() as f32);
                    atom_coords[base + i * 3 + d] = if prep.fixed_mask[i] {
                        known[i * 3 + d] + noise
                    } else {
                        noise
                    };
                }
            }
        }

        let mut atom_coords_noisy = vec![0.0f32; m_tot * a_pad * 3];
        let mut atom_coords_denoised = vec![0.0f32; m_tot * a_pad * 3];
        let mut fixed_x0_rmsd = vec![0.0f32; m_tot];

        for step_idx in 0..SAMPLING_STEPS {
            let sigma_tm = sigmas[step_idx];
            let sigma_t = sigmas[step_idx + 1];
            let gamma = if sigma_t > GAMMA_MIN { GAMMA_0 } else { 0.0 };
            let t_hat = sigma_tm * (1.0 + gamma);
            let steering_t = 1.0f32 - (step_idx as f32 / SAMPLING_STEPS as f32);
            let noise_var = (NOISE_SCALE * NOISE_SCALE) * (t_hat * t_hat - sigma_tm * sigma_tm);
            let eps_std = noise_var.max(0.0).sqrt() as f32;
            let t_hat_f = t_hat as f32;
            let sigma_t_f = sigma_t as f32;

            for s in 0..m_tot {
                let base = s * a_pad * 3;
                for i in 0..a_pad {
                    if prep.fixed_mask[i] {
                        for d in 0..3 {
                            let z = rng.next_gaussian_f64() as f32;
                            atom_coords_noisy[base + i * 3 + d] = known[i * 3 + d] + t_hat_f * z;
                        }
                    } else {
                        for d in 0..3 {
                            let eps = if eps_std > 0.0 {
                                eps_std * (rng.next_gaussian_f64() as f32)
                            } else {
                                0.0
                            };
                            atom_coords_noisy[base + i * 3 + d] = atom_coords[base + i * 3 + d] + eps;
                        }
                    }
                }
            }

            // Forward denoiser in chunks of MAX_PARALLEL_SAMPLES (2 chunks of 5)
            for s0 in (0..m_tot).step_by(MAX_PARALLEL_SAMPLES) {
                let cur_m = (m_tot - s0).min(MAX_PARALLEL_SAMPLES);
                let c_start = s0 * a_pad * 3;
                let c_end = (s0 + cur_m) * a_pad * 3;
                let denoised_chunk = engine
                    .preconditioned_network_forward(
                        &cond,
                        &diff_sc,
                        &atom_coords_noisy[c_start..c_end],
                        t_hat_f,
                        cur_m,
                    )
                    .map_err(|e| ApexSupportError::new("E_INTERNAL", e))?;
                atom_coords_denoised[c_start..c_end].copy_from_slice(&denoised_chunk);
            }

            for s in 0..m_tot {
                let base = s * a_pad * 3;
                let x0_slice = &mut atom_coords_denoised[base..base + a_pad * 3];
                if step_idx == SAMPLING_STEPS - 1 {
                    fixed_x0_rmsd[s] = kabsch_rmsd_masked(&known, x0_slice, &prep.fixed_mask);
                }
                // Rigidly align x0 onto known receptor frame using fixed_mask, then clamp fixed atoms to known!
                let aligned = weighted_rigid_align_masked(x0_slice, &known, &prep.fixed_mask);
                x0_slice.copy_from_slice(&aligned);
                for i in 0..a_pad {
                    if prep.fixed_mask[i] {
                        x0_slice[i * 3..i * 3 + 3].copy_from_slice(&known[i * 3..i * 3 + 3]);
                    }
                }

                // Physical guidance (`20` GD steps, fixed atoms frozen) on steps 0..28
                if step_idx + 1 < SAMPLING_STEPS {
                    apply_physical_guidance_sample(
                        x0_slice,
                        a_unpad,
                        &prep.fixed_mask,
                        &prep.potentials,
                        steering_t,
                    );
                }

                // Reverse Euler step (`sampler.py:314-319`)
                let step_factor = STEP_SCALE * (sigma_t_f - t_hat_f) / t_hat_f;
                for k in 0..(a_pad * 3) {
                    let noisy = atom_coords_noisy[base + k];
                    let den = x0_slice[k];
                    atom_coords[base + k] = noisy + step_factor * (noisy - den);
                }
            }
        }

        // Restore original crystal receptor frame (`atom_coords = where(fm, known, atom_coords) + center`)
        for s in 0..m_tot {
            let base = s * a_pad * 3;
            for i in 0..a_pad {
                for d in 0..3 {
                    let local = if prep.fixed_mask[i] {
                        known[i * 3 + d]
                    } else {
                        atom_coords[base + i * 3 + d]
                    };
                    atom_coords[base + i * 3 + d] = (local as f64 + center[d]) as f32;
                }
            }
        }
        engine.ctx.synchronize().map_err(|e| ApexSupportError::new("E_INTERNAL", e))?;
        lap("predict", &mut timings);

        // Filter & export surviving poses in sample order (`poses.sdf` + `result.json`)
        let n_lig = prep.query_atom_indices.len();
        let mut samples_json = Vec::with_capacity(m_tot);
        let mut valid_poses: Vec<(usize, Vec<[f32; 3]>)> = Vec::new();

        for s in 0..m_tot {
            let base = s * a_pad * 3;
            let mut lig_xyz: Vec<[f32; 3]> = prep
                .query_atom_indices
                .iter()
                .map(|&ai| {
                    [
                        atom_coords[base + ai * 3],
                        atom_coords[base + ai * 3 + 1],
                        atom_coords[base + ai * 3 + 2],
                    ]
                })
                .collect();

            let (ok, reason) = check_and_repair_pose(&prep.chem, &mut lig_xyz);
            let centroid_dist = if ok {
                let mut c = [0.0f64; 3];
                for p in &lig_xyz {
                    c[0] += p[0] as f64;
                    c[1] += p[1] as f64;
                    c[2] += p[2] as f64;
                }
                c[0] /= n_lig as f64;
                c[1] /= n_lig as f64;
                c[2] /= n_lig as f64;
                serde_json::Value::from(pbox.distance(c))
            } else {
                serde_json::Value::Null
            };

            samples_json.push(json!({
                "sample": s,
                "fixed_x0_rmsd": fixed_x0_rmsd[s],
                "filter": reason,
                "ligand_centroid_box_dist": centroid_dist,
            }));
            if ok {
                valid_poses.push((s, lig_xyz));
            }
        }

        let n_valid = valid_poses.len();
        result["samples"] = json!(samples_json);
        result["n_valid"] = json!(n_valid);
        result["device"] = json!(engine.ctx.device_name);
        result["weights_vram_mib"] = json!(engine.weights_vram_bytes as f64 / (1024.0 * 1024.0));
        result["engine_peak_vram_mib"] = json!(engine.ctx.peak_allocated_bytes() as f64 / (1024.0 * 1024.0));
        lap("filter_rank", &mut timings);

        if n_valid == 0 {
            return Err(ApexSupportError::new(
                "E_NO_VALID_SAMPLE",
                format!("0/{m_tot} samples passed chemical connectivity and stereochemistry filter"),
            ));
        }

        let mut sdf_all = String::with_capacity(n_valid * 2048);
        for (sample_idx, xyz) in &valid_poses {
            let props = [
                ("KITE2_MODE", "inpaint".to_string()),
                ("KITE2_CONFIG_SHA", KITE2_CONFIG_SHA.to_string()),
                ("KITE2_SEED", seed.to_string()),
                ("KITE2_VERSION", KITE2_VERSION.to_string()),
                ("KITE2_OPERATION", "apex-support".to_string()),
                ("KITE2_SAMPLE", sample_idx.to_string()),
            ];
            sdf_all.push_str(&format_v2000_sdf_record(
                &format!("kite2_sample{sample_idx}"),
                &prep.chem,
                xyz,
                &props,
            ));
        }
        fs::write(out_dir.join("poses.sdf"), sdf_all)
            .map_err(|e| ApexSupportError::new("E_INTERNAL", format!("write poses.sdf: {e}")))?;
        lap("write", &mut timings);

        result["operation"] = json!("apex-support");
        result["scoring"] = json!("disabled");
        result["exported_pose_count"] = json!(n_valid);
        result["status"] = json!("ok");
        Ok(0)
    };

    let code = match inner() {
        Ok(c) => c,
        Err(err) => {
            let _ = fs::remove_file(out_dir.join("poses.sdf"));
            result["status"] = json!(err.code);
            result["error"] = json!(format!("{}: {}", err.code, err.message));
            eprintln!("KITE2: {}: {}", err.code, err.message);
            err.exit_code()
        }
    };

    result["timings_s"] = serde_json::Value::Object(timings);
    result["wall_s_in_process"] = json!((t0.elapsed().as_secs_f64() * 10000.0).round() / 10000.0);
    result["exit_code"] = json!(code);
    if let Ok(pretty) = serde_json::to_string_pretty(&result) {
        let _ = fs::write(out_dir.join("result.json"), pretty);
    }
    code
}


/// In-process RePaint `AtomDiffusion` pose generator for `kite-apex-plus-aff dock --mode apex+`.
/// Returns `(valid_poses_orig_atom_order, diagnostics_json, elapsed_seconds)`.
pub fn generate_in_process_poses(
    ptx_source: &str,
    weights_path: Option<&Path>,
    receptor_pdb: &Path,
    box_path: &Path,
    ligand_sdf: &Path,
    seed: u64,
) -> Result<(Vec<(usize, Vec<[f64; 3]>)>, serde_json::Value, f64), String> {
    let t0 = Instant::now();
    let pbox = PocketBox::load(box_path).map_err(|e| format!("{}: {}", e.code, e.message))?;
    let (store, _payload_bytes) = super::kaff::KaffStore::load_from_path_or_self(weights_path)?;
    let engine = Boltz2GpuEngine::load_for_mode(ptx_source, &store, false, true)?;
    drop(store);

    let prep = prepare_apex_support_case(receptor_pdb, ligand_sdf, &pbox, seed)
        .map_err(|e| format!("{}: {}", e.code, e.message))?;

    engine.ctx.reset_peak_stats();
    let (s_inputs, s_trunk, z_trunk, rel_pos, _trunk_s) =
        engine.run_trunk_only(&prep.case_inputs, RECYCLING_STEPS)?;
    let cond = engine.prepare_diffusion_conditioning(
        &prep.case_inputs,
        &s_inputs,
        &s_trunk,
        &z_trunk,
        &rel_pos,
    )?;
    let diff_sc = DiffusionScratch::allocate(&engine.ctx, &cond, MAX_PARALLEL_SAMPLES)?;

    let a_pad = prep.case_inputs.n_atoms;
    let a_unpad = prep.potentials.atom_chain_id.len();
    let m_tot = DIFFUSION_SAMPLES;

    let mut center = [0.0f64; 3];
    let mut fixed_cnt = 0usize;
    for i in 0..a_pad {
        if prep.fixed_mask[i] {
            center[0] += prep.fixed_coords[i * 3] as f64;
            center[1] += prep.fixed_coords[i * 3 + 1] as f64;
            center[2] += prep.fixed_coords[i * 3 + 2] as f64;
            fixed_cnt += 1;
        }
    }
    let f_denom = fixed_cnt.max(1) as f64;
    center[0] /= f_denom;
    center[1] /= f_denom;
    center[2] /= f_denom;

    let mut known = vec![0.0f32; a_pad * 3];
    for i in 0..a_pad {
        if prep.fixed_mask[i] {
            known[i * 3] = (prep.fixed_coords[i * 3] as f64 - center[0]) as f32;
            known[i * 3 + 1] = (prep.fixed_coords[i * 3 + 1] as f64 - center[1]) as f32;
            known[i * 3 + 2] = (prep.fixed_coords[i * 3 + 2] as f64 - center[2]) as f32;
        }
    }

    let sigmas = sample_schedule(SAMPLING_STEPS);
    let mut rng = DetRng::from_seed(seed ^ 0x5341_4D50_4C45_5632);
    let init_sigma = sigmas[0] as f32;

    let mut atom_coords = vec![0.0f32; m_tot * a_pad * 3];
    for s in 0..m_tot {
        let base = s * a_pad * 3;
        for i in 0..a_pad {
            for d in 0..3 {
                let noise = init_sigma * (rng.next_gaussian_f64() as f32);
                atom_coords[base + i * 3 + d] = if prep.fixed_mask[i] {
                    known[i * 3 + d] + noise
                } else {
                    noise
                };
            }
        }
    }

    let mut atom_coords_noisy = vec![0.0f32; m_tot * a_pad * 3];
    let mut atom_coords_denoised = vec![0.0f32; m_tot * a_pad * 3];
    let mut fixed_x0_rmsd = vec![0.0f32; m_tot];

    for step_idx in 0..SAMPLING_STEPS {
        let sigma_tm = sigmas[step_idx];
        let sigma_t = sigmas[step_idx + 1];
        let gamma = if sigma_t > GAMMA_MIN { GAMMA_0 } else { 0.0 };
        let t_hat = sigma_tm * (1.0 + gamma);
        let steering_t = 1.0f32 - (step_idx as f32 / SAMPLING_STEPS as f32);
        let noise_var = (NOISE_SCALE * NOISE_SCALE) * (t_hat * t_hat - sigma_tm * sigma_tm);
        let eps_std = noise_var.max(0.0).sqrt() as f32;
        let t_hat_f = t_hat as f32;
        let sigma_t_f = sigma_t as f32;

        for s in 0..m_tot {
            let base = s * a_pad * 3;
            for i in 0..a_pad {
                if prep.fixed_mask[i] {
                    for d in 0..3 {
                        let z = rng.next_gaussian_f64() as f32;
                        atom_coords_noisy[base + i * 3 + d] = known[i * 3 + d] + t_hat_f * z;
                    }
                } else {
                    for d in 0..3 {
                        let eps = if eps_std > 0.0 {
                            eps_std * (rng.next_gaussian_f64() as f32)
                        } else {
                            0.0
                        };
                        atom_coords_noisy[base + i * 3 + d] = atom_coords[base + i * 3 + d] + eps;
                    }
                }
            }
        }

        for s0 in (0..m_tot).step_by(MAX_PARALLEL_SAMPLES) {
            let cur_m = (m_tot - s0).min(MAX_PARALLEL_SAMPLES);
            let c_start = s0 * a_pad * 3;
            let c_end = (s0 + cur_m) * a_pad * 3;
            let denoised_chunk = engine.preconditioned_network_forward(
                &cond,
                &diff_sc,
                &atom_coords_noisy[c_start..c_end],
                t_hat_f,
                cur_m,
            )?;
            atom_coords_denoised[c_start..c_end].copy_from_slice(&denoised_chunk);
        }

        for s in 0..m_tot {
            let base = s * a_pad * 3;
            let x0_slice = &mut atom_coords_denoised[base..base + a_pad * 3];
            if step_idx == SAMPLING_STEPS - 1 {
                fixed_x0_rmsd[s] = kabsch_rmsd_masked(&known, x0_slice, &prep.fixed_mask);
            }
            let aligned = weighted_rigid_align_masked(x0_slice, &known, &prep.fixed_mask);
            x0_slice.copy_from_slice(&aligned);
            for i in 0..a_pad {
                if prep.fixed_mask[i] {
                    x0_slice[i * 3..i * 3 + 3].copy_from_slice(&known[i * 3..i * 3 + 3]);
                }
            }
            if step_idx + 1 < SAMPLING_STEPS {
                apply_physical_guidance_sample(
                    x0_slice,
                    a_unpad,
                    &prep.fixed_mask,
                    &prep.potentials,
                    steering_t,
                );
            }
            let step_factor = STEP_SCALE * (sigma_t_f - t_hat_f) / t_hat_f;
            for k in 0..(a_pad * 3) {
                let noisy = atom_coords_noisy[base + k];
                let den = x0_slice[k];
                atom_coords[base + k] = noisy + step_factor * (noisy - den);
            }
        }
    }

    for s in 0..m_tot {
        let base = s * a_pad * 3;
        for i in 0..a_pad {
            for d in 0..3 {
                let local = if prep.fixed_mask[i] {
                    known[i * 3 + d]
                } else {
                    atom_coords[base + i * 3 + d]
                };
                atom_coords[base + i * 3 + d] = (local as f64 + center[d]) as f32;
            }
        }
    }
    engine.ctx.synchronize()?;

    let mut samples_json = Vec::with_capacity(m_tot);
    let mut valid_poses: Vec<(usize, Vec<[f64; 3]>)> = Vec::new();
    for s in 0..m_tot {
        let base = s * a_pad * 3;
        let mut lig_xyz: Vec<[f32; 3]> = prep
            .query_atom_indices
            .iter()
            .map(|&ai| {
                [
                    atom_coords[base + ai * 3],
                    atom_coords[base + ai * 3 + 1],
                    atom_coords[base + ai * 3 + 2],
                ]
            })
            .collect();
        let (ok, reason) = check_and_repair_pose(&prep.chem, &mut lig_xyz);
        samples_json.push(json!({
            "sample": s,
            "fixed_x0_rmsd": fixed_x0_rmsd[s],
            "filter": reason,
        }));
        if ok {
            let coords64 = lig_xyz
                .into_iter()
                .map(|[x, y, z]| [x as f64, y as f64, z as f64])
                .collect();
            valid_poses.push((s, coords64));
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let diag = json!({
        "kite2_version": KITE2_VERSION,
        "diffusion_samples": m_tot,
        "sampling_steps": SAMPLING_STEPS,
        "n_valid": valid_poses.len(),
        "device": engine.ctx.device_name,
        "engine_peak_vram_mib": engine.ctx.peak_allocated_bytes() as f64 / (1024.0 * 1024.0),
        "samples": samples_json,
    });
    Ok((valid_poses, diag, elapsed))
}

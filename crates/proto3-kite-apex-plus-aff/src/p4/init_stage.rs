//! Case feature loader and Stage 1 (`InputEmbedder`, `RelativePositionEncoder`,
//! `ContactConditioning`, `token_bonds`, `s_init`, `z_init`) + `AffinityModule` distance
//! binning/cross-mask preparation.

use super::kaff::KaffStore;
use serde::Deserialize;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

#[derive(Deserialize)]
struct TensorMeta {
    shape: Vec<usize>,
    dtype: String,
}

pub struct CaseInputs {
    pub n_atoms: usize,
    pub n_tokens: usize,
    pub n_msa: usize,
    // Atom features
    pub ref_pos: Vec<f32>,             // [A, 3]
    pub ref_charge: Vec<f32>,          // [A]
    pub ref_element: Vec<f32>,         // [A, 128]
    pub ref_atom_name_chars: Vec<f32>, // [A, 256] (reshaped from [A, 4, 64])
    pub ref_space_uid: Vec<i64>,       // [A]
    pub atom_pad_mask: Vec<bool>,      // [A]
    pub atom_to_token: Vec<f32>,       // [A, N]
    pub token_to_rep_atom: Vec<f32>,   // [N, A]
    // Token features
    pub res_type: Vec<f32>,               // [N, 33]
    pub profile: Vec<f32>,                // [N, 33]
    pub deletion_mean: Vec<f32>,          // [N]
    pub profile_affinity: Vec<f32>,       // [N, 33]
    pub deletion_mean_affinity: Vec<f32>, // [N]
    pub method_feature: Vec<i64>,         // [N]
    pub modified: Vec<i64>,               // [N]
    pub cyclic_period: Vec<f32>,          // [N]
    pub mol_type: Vec<i64>,               // [N]
    pub asym_id: Vec<i64>,                // [N]
    pub residue_index: Vec<i64>,          // [N]
    pub entity_id: Vec<i64>,              // [N]
    pub token_index: Vec<i64>,            // [N]
    pub sym_id: Vec<i64>,                 // [N]
    pub token_bonds: Vec<f32>,            // [N, N, 1]
    pub type_bonds: Vec<i64>,             // [N, N]
    pub contact_conditioning: Vec<f32>,   // [N, N, C_cc]
    pub contact_threshold: Vec<f32>,      // [N, N]
    pub token_pad_mask: Vec<f32>,         // [N]
    pub affinity_token_mask: Vec<f32>,    // [N]
    pub coords: Vec<f32>,                 // [A, 3]
    // MSA features
    pub msa: Vec<i64>,            // [S, N]
    pub has_deletion: Vec<u8>,    // [S, N]
    pub deletion_value: Vec<f32>, // [S, N]
    pub msa_paired: Vec<f32>,     // [S, N]
    pub msa_mask: Vec<f32>,       // [S, N]
}

fn read_f32_flex(dir: &Path, meta: &HashMap<String, TensorMeta>, name: &str) -> Result<Vec<f32>, String> {
    let m = meta.get(name).ok_or_else(|| format!("missing input {name}"))?;
    let raw = fs::read(dir.join(format!("{name}.bin"))).map_err(|e| format!("{name}: {e}"))?;
    match m.dtype.as_str() {
        "float32" => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
        "int64" => Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect()),
        "int32" => Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f32).collect()),
        "bool" | "uint8" => Ok(raw.into_iter().map(|b| if b != 0 { 1.0 } else { 0.0 }).collect()),
        other => Err(format!("unsupported float-convertible dtype {other} for {name}")),
    }
}

fn read_i64_flex(dir: &Path, meta: &HashMap<String, TensorMeta>, name: &str) -> Result<Vec<i64>, String> {
    let m = meta.get(name).ok_or_else(|| format!("missing input {name}"))?;
    let raw = fs::read(dir.join(format!("{name}.bin"))).map_err(|e| format!("{name}: {e}"))?;
    match m.dtype.as_str() {
        "int64" => Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
        "int32" => Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
        "bool" | "uint8" => Ok(raw.into_iter().map(|b| if b != 0 { 1 } else { 0 }).collect()),
        "float32" => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
        other => Err(format!("unsupported int-convertible dtype {other} for {name}")),
    }
}

impl CaseInputs {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let meta: HashMap<String, TensorMeta> =
            serde_json::from_slice(&fs::read(dir.join("inputs.json")).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let n_atoms = meta["ref_pos"].shape[1];
        let n_tokens = meta["token_index"].shape[1];
        let n_msa = meta["msa"].shape[1];

        let atom_pad_f = read_f32_flex(dir, &meta, "atom_pad_mask")?;
        let atom_pad_mask = atom_pad_f.into_iter().map(|v| v != 0.0).collect();
        let has_del_i = read_i64_flex(dir, &meta, "has_deletion")?;
        let has_deletion = has_del_i.into_iter().map(|v| if v != 0 { 1u8 } else { 0u8 }).collect();

        Ok(Self {
            n_atoms,
            n_tokens,
            n_msa,
            ref_pos: read_f32_flex(dir, &meta, "ref_pos")?,
            ref_charge: read_f32_flex(dir, &meta, "ref_charge")?,
            ref_element: read_f32_flex(dir, &meta, "ref_element")?,
            ref_atom_name_chars: read_f32_flex(dir, &meta, "ref_atom_name_chars")?,
            ref_space_uid: read_i64_flex(dir, &meta, "ref_space_uid")?,
            atom_pad_mask,
            atom_to_token: read_f32_flex(dir, &meta, "atom_to_token")?,
            token_to_rep_atom: read_f32_flex(dir, &meta, "token_to_rep_atom")?,
            res_type: read_f32_flex(dir, &meta, "res_type")?,
            profile: read_f32_flex(dir, &meta, "profile")?,
            deletion_mean: read_f32_flex(dir, &meta, "deletion_mean")?,
            profile_affinity: read_f32_flex(dir, &meta, "profile_affinity")?,
            deletion_mean_affinity: read_f32_flex(dir, &meta, "deletion_mean_affinity")?,
            method_feature: read_i64_flex(dir, &meta, "method_feature")?,
            modified: read_i64_flex(dir, &meta, "modified")?,
            cyclic_period: read_f32_flex(dir, &meta, "cyclic_period")?,
            mol_type: read_i64_flex(dir, &meta, "mol_type")?,
            asym_id: read_i64_flex(dir, &meta, "asym_id")?,
            residue_index: read_i64_flex(dir, &meta, "residue_index")?,
            entity_id: read_i64_flex(dir, &meta, "entity_id")?,
            token_index: read_i64_flex(dir, &meta, "token_index")?,
            sym_id: read_i64_flex(dir, &meta, "sym_id")?,
            token_bonds: read_f32_flex(dir, &meta, "token_bonds")?,
            type_bonds: read_i64_flex(dir, &meta, "type_bonds")?,
            contact_conditioning: read_f32_flex(dir, &meta, "contact_conditioning")?,
            contact_threshold: read_f32_flex(dir, &meta, "contact_threshold")?,
            token_pad_mask: read_f32_flex(dir, &meta, "token_pad_mask")?,
            affinity_token_mask: read_f32_flex(dir, &meta, "affinity_token_mask")?,
            coords: read_f32_flex(dir, &meta, "coords")?,
            msa: read_i64_flex(dir, &meta, "msa")?,
            has_deletion,
            deletion_value: read_f32_flex(dir, &meta, "deletion_value")?,
            msa_paired: read_f32_flex(dir, &meta, "msa_paired")?,
            msa_mask: read_f32_flex(dir, &meta, "msa_mask")?,
        })
    }

    /// Gathers windowed keys `[K, 128, D]` from `single[A, D]` (`W=32, H=128, K=A/32`) matching
    /// Boltz `single_to_keys(single, get_indexing_matrix(K, 32, 128))`.
    /// Recall: for window `w in 0..K` and `slot in 0..8`, half-block index is `j = 2*w + 3 - slot`!
    /// WAIT — let's double check `get_indexing_matrix` index math carefully!
    /// In `helpers.py:125-131`:
    ///   `arange = [0..2K)`
    ///   `diff[r, c] = (r - c) + 4`, where `r = arange.unsqueeze(0)` [1, 2K], `c = arange.unsqueeze(1)` [2K, 1]!
    ///   HOLD ON! `arange.unsqueeze(0)` has shape `(1, 2K)` (columns `c_idx`), and `arange.unsqueeze(1)` has shape `(2K, 1)` (rows `r_idx`)!
    ///   So `(arange.unsqueeze(0) - arange.unsqueeze(1))[r_idx, c_idx] = c_idx - r_idx + 4`!!
    ///   Then `.view(K, 2, 2K)[:, 0, :]` selects `r_idx = 2*w`, so `index[w, j] = clamp(j - 2*w + 4, 0, 9)`!
    ///   Then `one_hot(index, 10)[..., 1:-1]` selects `slot in 0..8` where `j - 2*w + 4 == slot + 1`,
    ///   which means `j = 2*w - 3 + slot` (`slot=0 -> 2*w-3`, `slot=3 -> 2*w`, `slot=4 -> 2*w+1`, `slot=7 -> 2*w+4`)!
    ///   Look! Half-blocks `2*w` and `2*w+1` are the query window itself, flanked symmetrically by 3 half-blocks on the left (`2*w-3..2*w-1`) and 3 half-blocks on the right (`2*w+2..2*w+4`)!
    pub fn single_to_keys_f32(single: &[f32], n_atoms: usize, d: usize) -> Vec<f32> {
        let k_win = n_atoms / 32;
        let half_blocks = 2 * k_win;
        let mut out = vec![0.0f32; k_win * 128 * d];
        for w in 0..k_win {
            for slot in 0..8usize {
                let j = (2 * w) as isize - 3 + (slot as isize);
                if j >= 0 && (j as usize) < half_blocks {
                    let src_start = (j as usize) * 16 * d;
                    let dst_start = (w * 128 + slot * 16) * d;
                    out[dst_start..dst_start + 16 * d].copy_from_slice(&single[src_start..src_start + 16 * d]);
                }
            }
        }
        out
    }

    /// Builds `atom_feats[A, 388]` = `[ref_pos(3), ref_charge(1), ref_element(128), ref_atom_name_chars(256)]`.
    pub fn build_atom_feats(&self) -> Vec<f32> {
        let a = self.n_atoms;
        let mut out = vec![0.0f32; a * 388];
        for i in 0..a {
            let dst = &mut out[i * 388..(i + 1) * 388];
            dst[0..3].copy_from_slice(&self.ref_pos[i * 3..i * 3 + 3]);
            dst[3] = self.ref_charge[i];
            dst[4..132].copy_from_slice(&self.ref_element[i * 128..(i + 1) * 128]);
            dst[132..388].copy_from_slice(&self.ref_atom_name_chars[i * 256..(i + 1) * 256]);
        }
        out
    }
}

pub struct InitCpuWeights {
    pub rel_pos_w: Vec<f32>,          // [128, 139]
    pub token_bonds_w: Vec<f32>,      // [128, 1]
    pub token_bonds_type_w: Vec<f32>, // [7, 128]
    pub cc_unspec: Vec<f32>,          // [128]
    pub cc_unsel: Vec<f32>,           // [128]
    pub cc_fourier_w: Vec<f32>,       // [128]
    pub cc_fourier_b: Vec<f32>,       // [128]
    pub cc_enc_w: Vec<f32>,           // [128, 132]
    pub cc_enc_b: Vec<f32>,           // [128]
    pub res_type_w: Vec<f32>,         // [384, 33]
    pub msa_prof_w: Vec<f32>,         // [384, 34]
    pub method_w: Vec<f32>,           // [12, 384]
    pub modified_w: Vec<f32>,         // [2, 384]
    pub cyclic_w: Vec<f32>,           // [384]
    pub mol_type_w: Vec<f32>,         // [4, 384]
    // AtomEncoder small pairwise weights (16-dim)
    pub ae_pos_w: Vec<f32>,           // [16, 3]
    pub ae_dist_w: Vec<f32>,          // [16]
    pub ae_mask_w: Vec<f32>,          // [16]
    pub ae_c2pk_w: Vec<f32>,          // [16, 128]
    pub ae_c2pq_w: Vec<f32>,          // [16, 128]
    pub ae_pmlp1_w: Vec<f32>,         // [16, 16]
    pub ae_pmlp3_w: Vec<f32>,         // [16, 16]
    pub ae_pmlp5_w: Vec<f32>,         // [16, 16]
    pub ae_projz_ln_w: Vec<f32>,      // [16]
    pub ae_projz_ln_b: Vec<f32>,      // [16]
    pub ae_projz_w: Vec<f32>,         // [12, 16]
    // Affinity boundaries & distance embedding
    pub aff1_boundaries: Vec<f32>,    // [63]
    pub aff1_dist_embed: Vec<f32>,    // [64, 128]
    pub aff2_boundaries: Vec<f32>,    // [63]
    pub aff2_dist_embed: Vec<f32>,    // [64, 128]
}

impl InitCpuWeights {
    pub fn load(store: &KaffStore) -> Result<Self, String> {
        Ok(Self {
            rel_pos_w: store.get_f32("rel_pos.linear_layer.weight")?,
            token_bonds_w: store.get_f32("token_bonds.weight")?,
            token_bonds_type_w: store.get_f32("token_bonds_type.weight")?,
            cc_unspec: store.get_f32("contact_conditioning.encoding_unspecified")?,
            cc_unsel: store.get_f32("contact_conditioning.encoding_unselected")?,
            cc_fourier_w: store.get_f32("contact_conditioning.fourier_embedding.proj.weight")?,
            cc_fourier_b: store.get_f32("contact_conditioning.fourier_embedding.proj.bias")?,
            cc_enc_w: store.get_f32("contact_conditioning.encoder.weight")?,
            cc_enc_b: store.get_f32("contact_conditioning.encoder.bias")?,
            res_type_w: store.get_f32("input_embedder.res_type_encoding.weight")?,
            msa_prof_w: store.get_f32("input_embedder.msa_profile_encoding.weight")?,
            method_w: store.get_f32("input_embedder.method_conditioning_init.weight")?,
            modified_w: store.get_f32("input_embedder.modified_conditioning_init.weight")?,
            cyclic_w: store.get_f32("input_embedder.cyclic_conditioning_init.weight")?,
            mol_type_w: store.get_f32("input_embedder.mol_type_conditioning_init.weight")?,
            ae_pos_w: store.get_f32("input_embedder.atom_encoder.embed_atompair_ref_pos.weight")?,
            ae_dist_w: store.get_f32("input_embedder.atom_encoder.embed_atompair_ref_dist.weight")?,
            ae_mask_w: store.get_f32("input_embedder.atom_encoder.embed_atompair_mask.weight")?,
            ae_c2pk_w: store.get_f32("input_embedder.atom_encoder.c_to_p_trans_k.1.weight")?,
            ae_c2pq_w: store.get_f32("input_embedder.atom_encoder.c_to_p_trans_q.1.weight")?,
            ae_pmlp1_w: store.get_f32("input_embedder.atom_encoder.p_mlp.1.weight")?,
            ae_pmlp3_w: store.get_f32("input_embedder.atom_encoder.p_mlp.3.weight")?,
            ae_pmlp5_w: store.get_f32("input_embedder.atom_encoder.p_mlp.5.weight")?,
            ae_projz_ln_w: store.get_f32("input_embedder.atom_enc_proj_z.0.weight")?,
            ae_projz_ln_b: store.get_f32("input_embedder.atom_enc_proj_z.0.bias")?,
            ae_projz_w: store.get_f32("input_embedder.atom_enc_proj_z.1.weight")?,
            aff1_boundaries: if store.has_key("affinity_module1.boundaries") {
                store.get_f32("affinity_module1.boundaries")?
            } else {
                Vec::new()
            },
            aff1_dist_embed: if store.has_key("affinity_module1.dist_bin_pairwise_embed.weight") {
                store.get_f32("affinity_module1.dist_bin_pairwise_embed.weight")?
            } else {
                Vec::new()
            },
            aff2_boundaries: if store.has_key("affinity_module2.boundaries") {
                store.get_f32("affinity_module2.boundaries")?
            } else {
                Vec::new()
            },
            aff2_dist_embed: if store.has_key("affinity_module2.dist_bin_pairwise_embed.weight") {
                store.get_f32("affinity_module2.dist_bin_pairwise_embed.weight")?
            } else {
                Vec::new()
            },
        })
    }

    /// Computes `[K, 32, 128, 12]` atom_enc_bias (`[3 layers x 4 heads]`) from `c[A, 128]` and `case`.
    /// Note: split into 3 per-layer bias tensors `bias_l[K, 32, 128, 4]` for `l = 0, 1, 2`.
    pub fn compute_atom_enc_biases(&self, case: &CaseInputs, c: &[f32]) -> [Vec<f32>; 3] {
        let a = case.n_atoms;
        let k_win = a / 32;
        let pos_keys = CaseInputs::single_to_keys_f32(&case.ref_pos, a, 3);
        let mask_f: Vec<f32> = case.atom_pad_mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        let mask_keys = CaseInputs::single_to_keys_f32(&mask_f, a, 1);
        let uid_f: Vec<f32> = case.ref_space_uid.iter().map(|&u| u as f32).collect();
        let uid_keys = CaseInputs::single_to_keys_f32(&uid_f, a, 1);

        // Precompute c_to_p_trans_q(c) [A, 16] and c_to_p_trans_k(c) [A, 16] -> single_to_keys
        let mut cq = vec![0.0f32; a * 16];
        let mut ck_raw = vec![0.0f32; a * 16];
        for idx in 0..a {
            let cr = &c[idx * 128..(idx + 1) * 128];
            for o in 0..16 {
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                let wq = &self.ae_c2pq_w[o * 128..(o + 1) * 128];
                let wk = &self.ae_c2pk_w[o * 128..(o + 1) * 128];
                for d in 0..128 {
                    let rv = cr[d].max(0.0);
                    sq += rv * wq[d];
                    sk += rv * wk[d];
                }
                cq[idx * 16 + o] = sq;
                ck_raw[idx * 16 + o] = sk;
            }
        }
        let ck_keys = CaseInputs::single_to_keys_f32(&ck_raw, a, 16);

        let total_pairs = k_win * 32 * 128;
        let mut b0 = vec![0.0f32; total_pairs * 4];
        let mut b1 = vec![0.0f32; total_pairs * 4];
        let mut b2 = vec![0.0f32; total_pairs * 4];

        for w in 0..k_win {
            for qi in 0..32 {
                let q_atom = w * 32 + qi;
                let q_pos = &case.ref_pos[q_atom * 3..q_atom * 3 + 3];
                let q_mask = case.atom_pad_mask[q_atom];
                let q_uid = case.ref_space_uid[q_atom];
                let cq_vec = &cq[q_atom * 16..q_atom * 16 + 16];

                for hj in 0..128 {
                    let pair_idx = (w * 32 + qi) * 128 + hj;
                    let k_pos = &pos_keys[(w * 128 + hj) * 3..(w * 128 + hj) * 3 + 3];
                    let k_mask = mask_keys[w * 128 + hj] != 0.0;
                    let k_uid = uid_keys[w * 128 + hj] as i64;
                    let valid = if q_mask && k_mask && (q_uid == k_uid) { 1.0f32 } else { 0.0f32 };

                    let dx = k_pos[0] - q_pos[0];
                    let dy = k_pos[1] - q_pos[1];
                    let dz = k_pos[2] - q_pos[2];
                    let d_norm = 1.0f32 / (1.0f32 + dx * dx + dy * dy + dz * dz);
                    let ck_vec = &ck_keys[(w * 128 + hj) * 16..(w * 128 + hj) * 16 + 16];

                    let mut p = [0.0f32; 16];
                    for o in 0..16 {
                        let pos_term = self.ae_pos_w[o * 3] * dx
                            + self.ae_pos_w[o * 3 + 1] * dy
                            + self.ae_pos_w[o * 3 + 2] * dz;
                        p[o] = (pos_term + self.ae_dist_w[o] * d_norm + self.ae_mask_w[o] * valid) * valid
                            + cq_vec[o]
                            + ck_vec[o];
                    }

                    // p = p + p_mlp(p) (3 ReLU+Linear16x16 layers)
                    let mut h1 = [0.0f32; 16];
                    for o in 0..16 {
                        let mut s = 0.0f32;
                        for d in 0..16 {
                            s += p[d].max(0.0) * self.ae_pmlp1_w[o * 16 + d];
                        }
                        h1[o] = s;
                    }
                    let mut h2 = [0.0f32; 16];
                    for o in 0..16 {
                        let mut s = 0.0f32;
                        for d in 0..16 {
                            s += h1[d].max(0.0) * self.ae_pmlp3_w[o * 16 + d];
                        }
                        h2[o] = s;
                    }
                    for o in 0..16 {
                        let mut s = 0.0f32;
                        for d in 0..16 {
                            s += h2[d].max(0.0) * self.ae_pmlp5_w[o * 16 + d];
                        }
                        p[o] += s;
                    }

                    // atom_enc_proj_z: LayerNorm(16) -> Linear(16 -> 12, no bias)
                    let mean: f32 = p.iter().sum::<f32>() / 16.0;
                    let var: f32 = p.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 16.0;
                    let inv_std = 1.0f32 / (var + 1e-5f32).sqrt();
                    let mut p_ln = [0.0f32; 16];
                    for o in 0..16 {
                        p_ln[o] = (p[o] - mean) * inv_std * self.ae_projz_ln_w[o] + self.ae_projz_ln_b[o];
                    }
                    // Output shape [12] is viewed as [L=3, H=4]: index l*4 + h!
                    let mut z12 = [0.0f32; 12];
                    for o in 0..12 {
                        let mut s = 0.0f32;
                        for d in 0..16 {
                            s += p_ln[d] * self.ae_projz_w[o * 16 + d];
                        }
                        z12[o] = s;
                    }
                    b0[pair_idx * 4..pair_idx * 4 + 4].copy_from_slice(&z12[0..4]);
                    b1[pair_idx * 4..pair_idx * 4 + 4].copy_from_slice(&z12[4..8]);
                    b2[pair_idx * 4..pair_idx * 4 + 4].copy_from_slice(&z12[8..12]);
                }
            }
        }
        [b0, b1, b2]
    }

    /// Computes token sequence conditioning terms `(s_cond_trunk[N, 384], s_cond_affinity[N, 384])`
    /// to be added to `a_token[N, 384]`.
    pub fn compute_token_s_terms(&self, case: &CaseInputs) -> (Vec<f32>, Vec<f32>) {
        let n = case.n_tokens;
        let mut s_trunk = vec![0.0f32; n * 384];
        let mut s_aff = vec![0.0f32; n * 384];

        for i in 0..n {
            let rt = &case.res_type[i * 33..(i + 1) * 33];
            let prof = &case.profile[i * 33..(i + 1) * 33];
            let del_m = case.deletion_mean[i];
            let prof_a = &case.profile_affinity[i * 33..(i + 1) * 33];
            let del_ma = case.deletion_mean_affinity[i];

            let meth = case.method_feature[i] as usize;
            let modif = case.modified[i] as usize;
            let cyc = case.cyclic_period[i].min(1.0);
            let mtype = case.mol_type[i] as usize;

            for c in 0..384 {
                let mut base = 0.0f32;
                let rw = &self.res_type_w[c * 33..(c + 1) * 33];
                let pw = &self.msa_prof_w[c * 34..(c + 1) * 34];
                let mut p_tr = pw[33] * del_m;
                let mut p_af = pw[33] * del_ma;
                for t in 0..33 {
                    base += rw[t] * rt[t];
                    p_tr += pw[t] * prof[t];
                    p_af += pw[t] * prof_a[t];
                }
                base += self.method_w[meth * 384 + c]
                    + self.modified_w[modif * 384 + c]
                    + self.cyclic_w[c] * cyc
                    + self.mol_type_w[mtype * 384 + c];

                // Match BF16 Linear rounding of res_type/msa_profile before FP32 embedding add
                s_trunk[i * 384 + c] = base + p_tr;
                s_aff[i * 384 + c] = base + p_af;
            }
        }
        (s_trunk, s_aff)
    }

    /// Computes static pairwise terms added into `z_init`:
    /// `rel_pos(feats) + token_bonds(feats) + token_bonds_type(feats) + contact_conditioning(feats)` (`[N, N, 128]`).
    /// Supports BOTH linear and cyclic chains (`cyclic_period > 0`)!
    pub fn compute_static_z_terms(&self, case: &CaseInputs) -> Vec<f32> {
        let n = case.n_tokens;
        let any_cyclic = case.cyclic_period.iter().any(|&v| v > 0.0);
        let cc_channels = case.contact_conditioning.len() / (n * n); // 5 in Boltz-2
        let mut z_add = vec![0.0f32; n * n * 128];

        for i in 0..n {
            for j in 0..n {
                let ij = i * n + j;
                let same_chain = case.asym_id[i] == case.asym_id[j];
                let same_res = case.residue_index[i] == case.residue_index[j];
                let same_ent = case.entity_id[i] == case.entity_id[j];

                let mut d_res = case.residue_index[i] - case.residue_index[j];
                if any_cyclic {
                    let per = if case.cyclic_period[j] > 0.0 {
                        // Wait: feats["cyclic_period"] is [1, N], broadcast over last dim j in `d_residue / period`!
                        case.cyclic_period[j]
                    } else {
                        10000.0
                    };
                    let q = (d_res as f32 / per).round_ties_even();
                    d_res = (d_res as f32 - per * q) as i64;
                }
                let idx_res = if same_chain {
                    (d_res + 32).clamp(0, 64) as usize
                } else {
                    65usize
                };

                let idx_tok = if same_chain && same_res {
                    (case.token_index[i] - case.token_index[j] + 32).clamp(0, 64) as usize
                } else {
                    65usize
                };

                // fix_sym_check == true in Boltz-2 hparams: (~b_same_entity) -> 5 else clip(sym_i - sym_j + 2, 0, 4)
                let idx_chain = if !same_ent {
                    5usize
                } else {
                    (case.sym_id[i] - case.sym_id[j] + 2).clamp(0, 4) as usize
                };

                let tb = case.token_bonds[ij];
                let tbt = case.type_bonds[ij] as usize;

                // Contact conditioning
                let cc_slice = &case.contact_conditioning[ij * cc_channels..(ij + 1) * cc_channels];
                let c0 = cc_slice[0];
                let c1 = cc_slice[1];
                let active_cc = 1.0f32 - (c0 + c1);
                let ct_norm = (case.contact_threshold[ij] - 4.0f32) / 16.0f32;
                let mut fourier = [0.0f32; 128];
                if active_cc != 0.0 {
                    for c in 0..128 {
                        fourier[c] = (2.0f32 * PI * (self.cc_fourier_w[c] * ct_norm + self.cc_fourier_b[c])).cos();
                    }
                }

                let dst = &mut z_add[ij * 128..(ij + 1) * 128];
                let extra_cc = cc_channels - 2; // 3
                for c in 0..128 {
                    // RelativePositionEncoder: 66 + 66 + 1 + 6 = 139 features (3 one-hots + 1 bool)
                    let rpw = &self.rel_pos_w[c * 139..(c + 1) * 139];
                    let mut rp = rpw[idx_res] + rpw[66 + idx_tok] + rpw[133 + idx_chain];
                    if same_ent {
                        rp += rpw[132];
                    }

                    // ContactConditioning
                    let cc_val = if active_cc == 0.0 {
                        self.cc_unspec[c] * c0 + self.cc_unsel[c] * c1
                    } else {
                        let ew = &self.cc_enc_w[c * 132..(c + 1) * 132];
                        let mut enc = self.cc_enc_b[c];
                        for k in 0..extra_cc {
                            enc += ew[k] * cc_slice[2 + k];
                        }
                        enc += ew[extra_cc] * ct_norm;
                        for f_i in 0..128 {
                            enc += ew[extra_cc + 1 + f_i] * fourier[f_i];
                        }
                        enc * active_cc + self.cc_unspec[c] * c0 + self.cc_unsel[c] * c1
                    };

                    dst[c] = rp + self.token_bonds_w[c] * tb + self.token_bonds_type_w[tbt * 128 + c] + cc_val;
                }
            }
        }
        z_add
    }

    /// Computes ONLY `rel_pos(feats)` `[N, N, 128]` (used by `DiffusionConditioning.pairwise_conditioner`).
    pub fn compute_rel_pos_only(&self, case: &CaseInputs) -> Vec<f32> {
        let n = case.n_tokens;
        let any_cyclic = case.cyclic_period.iter().any(|&v| v > 0.0);
        let mut out = vec![0.0f32; n * n * 128];
        for i in 0..n {
            for j in 0..n {
                let ij = i * n + j;
                let same_chain = case.asym_id[i] == case.asym_id[j];
                let same_res = case.residue_index[i] == case.residue_index[j];
                let same_ent = case.entity_id[i] == case.entity_id[j];

                let mut d_res = case.residue_index[i] - case.residue_index[j];
                if any_cyclic {
                    let per = if case.cyclic_period[j] > 0.0 {
                        case.cyclic_period[j]
                    } else {
                        10000.0
                    };
                    let q = (d_res as f32 / per).round_ties_even();
                    d_res = (d_res as f32 - per * q) as i64;
                }
                let idx_res = if same_chain {
                    (d_res + 32).clamp(0, 64) as usize
                } else {
                    65usize
                };
                let idx_tok = if same_chain && same_res {
                    (case.token_index[i] - case.token_index[j] + 32).clamp(0, 64) as usize
                } else {
                    65usize
                };
                let idx_chain = if !same_ent {
                    5usize
                } else {
                    (case.sym_id[i] - case.sym_id[j] + 2).clamp(0, 4) as usize
                };

                let dst = &mut out[ij * 128..(ij + 1) * 128];
                for c in 0..128 {
                    let rpw = &self.rel_pos_w[c * 139..(c + 1) * 139];
                    let mut rp = rpw[idx_res] + rpw[66 + idx_tok] + rpw[133 + idx_chain];
                    if same_ent {
                        rp += rpw[132];
                    }
                    dst[c] = rp;
                }
            }
        }
        out
    }

    /// Computes AffinityModule inputs:
    /// - `cross_pair_mask[N, N]` (with diagonal included for `z_affinity` & `pairformer_stack`)
    /// - `pool_pair_mask[N, N]` (with diagonal zeroed `(1 - I)` for `AffinityHeads` global pooling!)
    /// - `dist_embed1[N, N, 128]` and `dist_embed2[N, N, 128]` from `token_to_rep_atom @ coords`!
    pub fn compute_affinity_geom(
        &self,
        case: &CaseInputs,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32) {
        let n = case.n_tokens;
        let a = case.n_atoms;

        // Representative coordinates [N, 3] = token_to_rep_atom[N, A] @ coords[A, 3]
        let mut rep = vec![[0.0f32; 3]; n];
        for i in 0..n {
            let row = &case.token_to_rep_atom[i * a..(i + 1) * a];
            let mut xyz = [0.0f32; 3];
            for (at, &w) in row.iter().enumerate() {
                if w != 0.0 {
                    xyz[0] += w * case.coords[at * 3];
                    xyz[1] += w * case.coords[at * 3 + 1];
                    xyz[2] += w * case.coords[at * 3 + 2];
                }
            }
            rep[i] = xyz;
        }

        let mut cross_mask = vec![0.0f32; n * n];
        let mut pool_mask = vec![0.0f32; n * n];
        let mut pool_denom = 0.0f32;
        let mut dist1 = vec![0.0f32; n * n * 128];
        let mut dist2 = vec![0.0f32; n * n * 128];

        for i in 0..n {
            let pad_i = case.token_pad_mask[i] != 0.0;
            let rec_i = (case.mol_type[i] == 0) && pad_i;
            let lig_i = (case.affinity_token_mask[i] != 0.0) && pad_i;
            for j in 0..n {
                let pad_j = case.token_pad_mask[j] != 0.0;
                let rec_j = (case.mol_type[j] == 0) && pad_j;
                let lig_j = (case.affinity_token_mask[j] != 0.0) && pad_j;

                let cm = if (lig_i && rec_j) || (rec_i && lig_j) || (lig_i && lig_j) {
                    1.0f32
                } else {
                    0.0f32
                };
                let ij = i * n + j;
                cross_mask[ij] = cm;
                let pm = if i == j { 0.0f32 } else { cm };
                pool_mask[ij] = pm;
                pool_denom += pm;

                let dx = rep[i][0] - rep[j][0];
                let dy = rep[i][1] - rep[j][1];
                let dz = rep[i][2] - rep[j][2];
                let d = (dx * dx + dy * dy + dz * dz).sqrt();

                let bin1 = self.aff1_boundaries.iter().filter(|&&b| d > b).count();
                let bin2 = self.aff2_boundaries.iter().filter(|&&b| d > b).count();
                dist1[ij * 128..(ij + 1) * 128]
                    .copy_from_slice(&self.aff1_dist_embed[bin1 * 128..(bin1 + 1) * 128]);
                dist2[ij * 128..(ij + 1) * 128]
                    .copy_from_slice(&self.aff2_dist_embed[bin2 * 128..(bin2 + 1) * 128]);
            }
        }
        (cross_mask, pool_mask, dist1, dist2, pool_denom + 1e-7f32)
    }
}

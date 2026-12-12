//! Phase 4 GPU `DiffusionConditioning` + `DiffusionModule` (`SingleConditioning`,
//! `AtomAttentionEncoder`, 24-layer `DiffusionTransformer`, `AtomAttentionDecoder`)
//! + `AtomDiffusion::preconditioned_network_forward` in pure FP32.
//! Zero Python, zero PyTorch, zero per-step GPU memory allocations.

use super::cuda_api::{CUdeviceptr, CudaContext, GpuBuf};
use super::engine::{
    load_adaln, load_diff_layer_by_prefix, load_transition, AdaLnWeights, AtomDiffLayerWeights,
    Boltz2GpuEngine, TransitionWeights,
};
use super::init_stage::CaseInputs;
use super::kaff::KaffStore;
use std::f32::consts::PI;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

pub const SIGMA_DATA: f32 = 16.0;

pub(crate) struct ProjZWeights {
    pub(crate) ln_w: GpuBuf,
    pub(crate) ln_b: GpuBuf,
    pub(crate) w: GpuBuf, // [16, 128]
}

pub(crate) struct TokenDiffLayerWeights {
    pub(crate) adaln: AdaLnWeights,
    pub(crate) qkvg_w: GpuBuf, // fused [3072, 768] FP32: Q(768), K(768), V(768), G(768)
    pub(crate) q_b: GpuBuf,    // [768]
    pub(crate) o_w: GpuBuf,    // [768, 768]
    pub(crate) out_proj_w: GpuBuf, // [768, 768]
    pub(crate) out_proj_b: GpuBuf, // [768]
    pub(crate) tr_adaln: AdaLnWeights,
    pub(crate) tr_swish_w: GpuBuf, // [3072, 768]
    pub(crate) tr_a2b_w: GpuBuf,   // [1536, 768]
    pub(crate) tr_b2a_w: GpuBuf,   // [768, 1536]
    pub(crate) tr_out_proj_w: GpuBuf, // [768, 768]
    pub(crate) tr_out_proj_b: GpuBuf, // [768]
}

pub(crate) struct DiffusionGpuWeights {
    // 1. DiffusionConditioning
    pub(crate) pw_cond_ln_w: GpuBuf,   // [256]
    pub(crate) pw_cond_ln_b: GpuBuf,   // [256]
    pub(crate) pw_cond_proj_w: GpuBuf, // [128, 256]
    pub(crate) pw_cond_tr0: TransitionWeights, // [128 -> 256 -> 128]
    pub(crate) pw_cond_tr1: TransitionWeights,
    pub(crate) ae_embed_w: GpuBuf,     // [128, 388]
    pub(crate) ae_embed_b: GpuBuf,     // [128]
    pub(crate) ae_s2c_ln_w: GpuBuf,    // [384]
    pub(crate) ae_s2c_ln_b: GpuBuf,    // [384]
    pub(crate) ae_s2c_w: GpuBuf,       // [128, 384]
    pub(crate) ae_z2p_ln_w: GpuBuf,    // [128]
    pub(crate) ae_z2p_ln_b: GpuBuf,    // [128]
    pub(crate) ae_z2p_w: GpuBuf,       // [16, 128]
    // CPU-side 16-dim AtomEncoder pairwise MLP & proj_z weights (run once per dock)
    pub(crate) ae_pos_w: Vec<f32>,   // [16, 3]
    pub(crate) ae_dist_w: Vec<f32>,  // [16]
    pub(crate) ae_mask_w: Vec<f32>,  // [16]
    pub(crate) ae_c2pk_w: Vec<f32>,  // [16, 128]
    pub(crate) ae_c2pq_w: Vec<f32>,  // [16, 128]
    pub(crate) ae_pmlp1_w: Vec<f32>, // [16, 16]
    pub(crate) ae_pmlp3_w: Vec<f32>, // [16, 16]
    pub(crate) ae_pmlp5_w: Vec<f32>, // [16, 16]
    pub(crate) enc_projz_ln_w: [Vec<f32>; 3],
    pub(crate) enc_projz_ln_b: [Vec<f32>; 3],
    pub(crate) enc_projz_w: [Vec<f32>; 3], // each [4, 16]
    pub(crate) dec_projz_ln_w: [Vec<f32>; 3],
    pub(crate) dec_projz_ln_b: [Vec<f32>; 3],
    pub(crate) dec_projz_w: [Vec<f32>; 3], // each [4, 16]
    pub(crate) token_trans_proj_z: Vec<ProjZWeights>, // 24 layers

    // 2. SingleConditioning
    pub(crate) sc_norm_single_w: GpuBuf,   // [768]
    pub(crate) sc_norm_single_b: GpuBuf,   // [768]
    pub(crate) sc_single_embed_w: GpuBuf,  // [768, 768]
    pub(crate) sc_single_embed_b: GpuBuf,  // [768]
    pub(crate) sc_fourier_w: Vec<f32>,     // [256]
    pub(crate) sc_fourier_b: Vec<f32>,     // [256]
    pub(crate) sc_norm_fourier_w: Vec<f32>,// [256]
    pub(crate) sc_norm_fourier_b: Vec<f32>,// [256]
    pub(crate) sc_fourier_to_single_w: Vec<f32>, // [768, 256]
    pub(crate) sc_tr0: TransitionWeights,  // [768 -> 1536 -> 768]
    pub(crate) sc_tr1: TransitionWeights,

    // 3. AtomAttentionEncoder
    pub(crate) r_to_q_w: GpuBuf, // [128, 3]
    pub(crate) atom_enc_layers: [AtomDiffLayerWeights; 3],
    pub(crate) atom_to_token_w: GpuBuf, // [768, 128]

    // 4. Token DiffusionTransformer (24 layers)
    pub(crate) s2a_ln_w: GpuBuf, // [768]
    pub(crate) s2a_ln_b: GpuBuf, // [768]
    pub(crate) s2a_w: GpuBuf,    // [768, 768]
    pub(crate) token_layers: Vec<TokenDiffLayerWeights>,
    pub(crate) a_norm_w: GpuBuf, // [768]
    pub(crate) a_norm_b: GpuBuf, // [768]

    // 5. AtomAttentionDecoder
    pub(crate) a_to_q_w: GpuBuf, // [128, 768]
    pub(crate) atom_dec_layers: [AtomDiffLayerWeights; 3],
    pub(crate) pos_ln_w: GpuBuf,   // [128]
    pub(crate) pos_ln_b: GpuBuf,   // [128]
    pub(crate) pos_proj_w: GpuBuf, // [3, 128]
}

impl DiffusionGpuWeights {
    pub(crate) fn load(ctx: &Arc<CudaContext>, st: &KaffStore) -> Result<Self, String> {
        let dc = "diffusion_conditioning";
        let sm = "structure_module.score_model";

        let load_projz_arr = |kind: &str| -> Result<([Vec<f32>; 3], [Vec<f32>; 3], [Vec<f32>; 3]), String> {
            Ok((
                [
                    st.get_f32(&format!("{dc}.{kind}.0.0.weight"))?,
                    st.get_f32(&format!("{dc}.{kind}.1.0.weight"))?,
                    st.get_f32(&format!("{dc}.{kind}.2.0.weight"))?,
                ],
                [
                    st.get_f32(&format!("{dc}.{kind}.0.0.bias"))?,
                    st.get_f32(&format!("{dc}.{kind}.1.0.bias"))?,
                    st.get_f32(&format!("{dc}.{kind}.2.0.bias"))?,
                ],
                [
                    st.get_f32(&format!("{dc}.{kind}.0.1.weight"))?,
                    st.get_f32(&format!("{dc}.{kind}.1.1.weight"))?,
                    st.get_f32(&format!("{dc}.{kind}.2.1.weight"))?,
                ],
            ))
        };
        let (enc_projz_ln_w, enc_projz_ln_b, enc_projz_w) = load_projz_arr("atom_enc_proj_z")?;
        let (dec_projz_ln_w, dec_projz_ln_b, dec_projz_w) = load_projz_arr("atom_dec_proj_z")?;

        let mut token_trans_proj_z = Vec::with_capacity(24);
        for l in 0..24 {
            token_trans_proj_z.push(ProjZWeights {
                ln_w: st.upload_f32(ctx, &format!("{dc}.token_trans_proj_z.{l}.0.weight"))?,
                ln_b: st.upload_f32(ctx, &format!("{dc}.token_trans_proj_z.{l}.0.bias"))?,
                w: st.upload_f32(ctx, &format!("{dc}.token_trans_proj_z.{l}.1.weight"))?,
            });
        }

        let enc_pfx = format!("{sm}.atom_attention_encoder.atom_encoder.diffusion_transformer.layers");
        let atom_enc_layers = [
            load_diff_layer_by_prefix(ctx, st, &format!("{enc_pfx}.0"))?,
            load_diff_layer_by_prefix(ctx, st, &format!("{enc_pfx}.1"))?,
            load_diff_layer_by_prefix(ctx, st, &format!("{enc_pfx}.2"))?,
        ];

        let dec_pfx = format!("{sm}.atom_attention_decoder.atom_decoder.diffusion_transformer.layers");
        let atom_dec_layers = [
            load_diff_layer_by_prefix(ctx, st, &format!("{dec_pfx}.0"))?,
            load_diff_layer_by_prefix(ctx, st, &format!("{dec_pfx}.1"))?,
            load_diff_layer_by_prefix(ctx, st, &format!("{dec_pfx}.2"))?,
        ];

        let mut token_layers = Vec::with_capacity(24);
        for l in 0..24 {
            let pfx = format!("{sm}.token_transformer.layers.{l}");
            let q = format!("{pfx}.pair_bias_attn.proj_q.weight");
            let k = format!("{pfx}.pair_bias_attn.proj_k.weight");
            let v = format!("{pfx}.pair_bias_attn.proj_v.weight");
            let g = format!("{pfx}.pair_bias_attn.proj_g.weight");
            token_layers.push(TokenDiffLayerWeights {
                adaln: load_adaln(ctx, st, &format!("{pfx}.adaln"))?,
                qkvg_w: st.upload_fused_f32(ctx, &[&q, &k, &v, &g])?,
                q_b: st.upload_f32(ctx, &format!("{pfx}.pair_bias_attn.proj_q.bias"))?,
                o_w: st.upload_f32(ctx, &format!("{pfx}.pair_bias_attn.proj_o.weight"))?,
                out_proj_w: st.upload_f32(ctx, &format!("{pfx}.output_projection.0.weight"))?,
                out_proj_b: st.upload_f32(ctx, &format!("{pfx}.output_projection.0.bias"))?,
                tr_adaln: load_adaln(ctx, st, &format!("{pfx}.transition.adaln"))?,
                tr_swish_w: st.upload_f32(ctx, &format!("{pfx}.transition.swish_gate.0.weight"))?,
                tr_a2b_w: st.upload_f32(ctx, &format!("{pfx}.transition.a_to_b.weight"))?,
                tr_b2a_w: st.upload_f32(ctx, &format!("{pfx}.transition.b_to_a.weight"))?,
                tr_out_proj_w: st.upload_f32(ctx, &format!("{pfx}.transition.output_projection.0.weight"))?,
                tr_out_proj_b: st.upload_f32(ctx, &format!("{pfx}.transition.output_projection.0.bias"))?,
            });
        }

        Ok(Self {
            pw_cond_ln_w: st.upload_f32(ctx, &format!("{dc}.pairwise_conditioner.dim_pairwise_init_proj.0.weight"))?,
            pw_cond_ln_b: st.upload_f32(ctx, &format!("{dc}.pairwise_conditioner.dim_pairwise_init_proj.0.bias"))?,
            pw_cond_proj_w: st.upload_f32(ctx, &format!("{dc}.pairwise_conditioner.dim_pairwise_init_proj.1.weight"))?,
            pw_cond_tr0: load_transition(ctx, st, &format!("{dc}.pairwise_conditioner.transitions.0"), 128, 256, false)?,
            pw_cond_tr1: load_transition(ctx, st, &format!("{dc}.pairwise_conditioner.transitions.1"), 128, 256, false)?,
            ae_embed_w: st.upload_f32(ctx, &format!("{dc}.atom_encoder.embed_atom_features.weight"))?,
            ae_embed_b: st.upload_f32(ctx, &format!("{dc}.atom_encoder.embed_atom_features.bias"))?,
            ae_s2c_ln_w: st.upload_f32(ctx, &format!("{dc}.atom_encoder.s_to_c_trans.0.weight"))?,
            ae_s2c_ln_b: st.upload_f32(ctx, &format!("{dc}.atom_encoder.s_to_c_trans.0.bias"))?,
            ae_s2c_w: st.upload_f32(ctx, &format!("{dc}.atom_encoder.s_to_c_trans.1.weight"))?,
            ae_z2p_ln_w: st.upload_f32(ctx, &format!("{dc}.atom_encoder.z_to_p_trans.0.weight"))?,
            ae_z2p_ln_b: st.upload_f32(ctx, &format!("{dc}.atom_encoder.z_to_p_trans.0.bias"))?,
            ae_z2p_w: st.upload_f32(ctx, &format!("{dc}.atom_encoder.z_to_p_trans.1.weight"))?,
            ae_pos_w: st.get_f32(&format!("{dc}.atom_encoder.embed_atompair_ref_pos.weight"))?,
            ae_dist_w: st.get_f32(&format!("{dc}.atom_encoder.embed_atompair_ref_dist.weight"))?,
            ae_mask_w: st.get_f32(&format!("{dc}.atom_encoder.embed_atompair_mask.weight"))?,
            ae_c2pk_w: st.get_f32(&format!("{dc}.atom_encoder.c_to_p_trans_k.1.weight"))?,
            ae_c2pq_w: st.get_f32(&format!("{dc}.atom_encoder.c_to_p_trans_q.1.weight"))?,
            ae_pmlp1_w: st.get_f32(&format!("{dc}.atom_encoder.p_mlp.1.weight"))?,
            ae_pmlp3_w: st.get_f32(&format!("{dc}.atom_encoder.p_mlp.3.weight"))?,
            ae_pmlp5_w: st.get_f32(&format!("{dc}.atom_encoder.p_mlp.5.weight"))?,
            enc_projz_ln_w,
            enc_projz_ln_b,
            enc_projz_w,
            dec_projz_ln_w,
            dec_projz_ln_b,
            dec_projz_w,
            token_trans_proj_z,

            sc_norm_single_w: st.upload_f32(ctx, &format!("{sm}.single_conditioner.norm_single.weight"))?,
            sc_norm_single_b: st.upload_f32(ctx, &format!("{sm}.single_conditioner.norm_single.bias"))?,
            sc_single_embed_w: st.upload_f32(ctx, &format!("{sm}.single_conditioner.single_embed.weight"))?,
            sc_single_embed_b: st.upload_f32(ctx, &format!("{sm}.single_conditioner.single_embed.bias"))?,
            sc_fourier_w: st.get_f32(&format!("{sm}.single_conditioner.fourier_embed.proj.weight"))?,
            sc_fourier_b: st.get_f32(&format!("{sm}.single_conditioner.fourier_embed.proj.bias"))?,
            sc_norm_fourier_w: st.get_f32(&format!("{sm}.single_conditioner.norm_fourier.weight"))?,
            sc_norm_fourier_b: st.get_f32(&format!("{sm}.single_conditioner.norm_fourier.bias"))?,
            sc_fourier_to_single_w: st.get_f32(&format!("{sm}.single_conditioner.fourier_to_single.weight"))?,
            sc_tr0: load_transition(ctx, st, &format!("{sm}.single_conditioner.transitions.0"), 768, 1536, false)?,
            sc_tr1: load_transition(ctx, st, &format!("{sm}.single_conditioner.transitions.1"), 768, 1536, false)?,

            r_to_q_w: st.upload_f32(ctx, &format!("{sm}.atom_attention_encoder.r_to_q_trans.weight"))?,
            atom_enc_layers,
            atom_to_token_w: st.upload_f32(ctx, &format!("{sm}.atom_attention_encoder.atom_to_token_trans.0.weight"))?,

            s2a_ln_w: st.upload_f32(ctx, &format!("{sm}.s_to_a_linear.0.weight"))?,
            s2a_ln_b: st.upload_f32(ctx, &format!("{sm}.s_to_a_linear.0.bias"))?,
            s2a_w: st.upload_f32(ctx, &format!("{sm}.s_to_a_linear.1.weight"))?,
            token_layers,
            a_norm_w: st.upload_f32(ctx, &format!("{sm}.a_norm.weight"))?,
            a_norm_b: st.upload_f32(ctx, &format!("{sm}.a_norm.bias"))?,

            a_to_q_w: st.upload_f32(ctx, &format!("{sm}.atom_attention_decoder.a_to_q_trans.weight"))?,
            atom_dec_layers,
            pos_ln_w: st.upload_f32(ctx, &format!("{sm}.atom_attention_decoder.atom_feat_to_atom_pos_update.0.weight"))?,
            pos_ln_b: st.upload_f32(ctx, &format!("{sm}.atom_attention_decoder.atom_feat_to_atom_pos_update.0.bias"))?,
            pos_proj_w: st.upload_f32(ctx, &format!("{sm}.atom_attention_decoder.atom_feat_to_atom_pos_update.1.weight"))?,
        })
    }

    fn time_fourier_to_single_768(&self, c_noise: f32) -> [f32; 768] {
        let mut f = [0.0f32; 256];
        let mut sum = 0.0f32;
        for i in 0..256 {
            let v = (2.0f32 * PI * (self.sc_fourier_w[i] * c_noise + self.sc_fourier_b[i])).cos();
            f[i] = v;
            sum += v;
        }
        let mean = sum / 256.0f32;
        let mut var = 0.0f32;
        for i in 0..256 {
            let d = f[i] - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var / 256.0f32 + 1e-5f32).sqrt();
        let mut nf = [0.0f32; 256];
        for i in 0..256 {
            nf[i] = (f[i] - mean) * inv_std * self.sc_norm_fourier_w[i] + self.sc_norm_fourier_b[i];
        }
        let mut out = [0.0f32; 768];
        for o in 0..768 {
            let row = &self.sc_fourier_to_single_w[o * 256..(o + 1) * 256];
            let mut acc = 0.0f32;
            for i in 0..256 {
                acc += row[i] * nf[i];
            }
            out[o] = acc;
        }
        out
    }
}

/// Static GPU conditioning tensors precomputed ONCE per docking case (`DiffusionConditioning`).
pub struct DiffusionCondCache {
    pub n_atoms: usize,
    pub n_tokens: usize,
    pub d_q_cond: GpuBuf,              // [A, 128] (before s_to_c!)
    pub d_c_cond: GpuBuf,              // [A, 128] (after s_to_c!)
    pub d_atom_enc_bias: [GpuBuf; 3],  // each [NW, 32, 128, 4]
    pub d_atom_dec_bias: [GpuBuf; 3],  // each [NW, 32, 128, 4]
    pub d_token_trans_bias: Vec<GpuBuf>, // 24 x [N*N, 16]
    pub d_s_single_base: GpuBuf,       // [N, 768] = single_embed(norm_single(cat(s_trunk, s_inputs)))
    pub d_atom_key_mask: GpuBuf,       // [NW, 128]
    pub d_token_mask: GpuBuf,          // [N]
    pub d_atom_tok_idx: GpuBuf,        // [A] i32 (-1 for pad)
    pub d_tok_atom_start: GpuBuf,      // [N] i32
    pub d_tok_atom_count: GpuBuf,      // [N] i32
}

/// Pre-allocated GPU scratch buffers for batched (`M <= max_m`) `AtomDiffusion` denoising steps.
pub struct DiffusionScratch {
    pub max_m: usize,
    // Coordinate buffers [M, A, 3]
    pub d_noised: GpuBuf,
    pub d_r_noisy: GpuBuf,
    pub d_r_update: GpuBuf,
    pub d_denoised: GpuBuf,
    // Single conditioning [N, 768] & tiled [M, N, 768]
    pub d_time_768: GpuBuf,
    pub d_s1: GpuBuf,
    pub d_s1_norm: GpuBuf,
    pub d_s1_fc12: GpuBuf,
    pub d_s1_mid: GpuBuf,
    pub d_s2a_1: GpuBuf,
    pub d_s_m: GpuBuf,
    pub d_s2a_m: GpuBuf,
    // Atom buffers [M, A, 128] & windowed keys [M * NW, 128, 128]
    pub d_q: GpuBuf,
    pub d_c_m: GpuBuf,
    pub d_at_an: GpuBuf,
    pub d_at_cn: GpuBuf,
    pub d_at_sc: GpuBuf,
    pub d_at_bi: GpuBuf,
    pub d_at_b: GpuBuf,
    pub d_at_kin: GpuBuf,
    pub d_at_qq: GpuBuf,
    pub d_at_kk: GpuBuf,
    pub d_at_vv: GpuBuf,
    pub d_at_gg: GpuBuf,
    pub d_at_og: GpuBuf,
    pub d_at_battn: GpuBuf,
    pub d_at_swish: GpuBuf, // [M * A, 512]
    pub d_at_a2b: GpuBuf,   // [M * A, 256]
    pub d_at_hmid: GpuBuf,  // [M * A, 256]
    pub d_q2a: GpuBuf,      // [M * A, 768]
    pub d_a2q: GpuBuf,      // [M * N, 128]
    // Token transformer buffers [M * N, 768]
    pub d_a: GpuBuf,
    pub d_tok_an: GpuBuf,
    pub d_tok_sn: GpuBuf,
    pub d_tok_sc: GpuBuf,
    pub d_tok_bi: GpuBuf,
    pub d_tok_b: GpuBuf,
    pub d_tok_qkvg: GpuBuf,  // [M * N, 3072] (also reused for tr_swish [M * N, 3072]!)
    pub d_tok_og: GpuBuf,    // [M * N, 768]
    pub d_tok_battn: GpuBuf, // [M * N, 768]
    pub d_tok_a2b: GpuBuf,   // [M * N, 1536]
    pub d_tok_hmid: GpuBuf,  // [M * N, 1536]
}

impl DiffusionScratch {
    pub fn allocate(
        ctx: &Arc<CudaContext>,
        cond: &DiffusionCondCache,
        max_m: usize,
    ) -> Result<Self, String> {
        let a = cond.n_atoms;
        let n = cond.n_tokens;
        let nw = a / 32;
        let ma = max_m * a;
        let mn = max_m * n;
        let mnw = max_m * nw;

        let d_c_m = ctx.alloc(ma * 128 * 4)?;
        // Pre-tile c_cond [A, 128] -> d_c_m [max_m, A, 128] right now!
        {
            let mut psrc = cond.d_c_cond.ptr;
            let mut pdst = d_c_m.ptr;
            let mut mi = max_m as c_int;
            let mut sl = (a * 128) as i64;
            let grid = ((ma * 128 + 255) / 256) as u32;
            let mut args: [*mut c_void; 4] = [
                &mut psrc as *mut _ as *mut c_void,
                &mut pdst as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch("tile_batch_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }

        Ok(Self {
            max_m,
            d_noised: ctx.alloc(ma * 3 * 4)?,
            d_r_noisy: ctx.alloc(ma * 3 * 4)?,
            d_r_update: ctx.alloc(ma * 3 * 4)?,
            d_denoised: ctx.alloc(ma * 3 * 4)?,

            d_time_768: ctx.alloc(768 * 4)?,
            d_s1: ctx.alloc(n * 768 * 4)?,
            d_s1_norm: ctx.alloc(n * 768 * 4)?,
            d_s1_fc12: ctx.alloc(n * 3072 * 4)?,
            d_s1_mid: ctx.alloc(n * 1536 * 4)?,
            d_s2a_1: ctx.alloc(n * 768 * 4)?,
            d_s_m: ctx.alloc(mn * 768 * 4)?,
            d_s2a_m: ctx.alloc(mn * 768 * 4)?,

            d_q: ctx.alloc(ma * 128 * 4)?,
            d_c_m,
            d_at_an: ctx.alloc(ma * 128 * 4)?,
            d_at_cn: ctx.alloc(ma * 128 * 4)?,
            d_at_sc: ctx.alloc(ma * 128 * 4)?,
            d_at_bi: ctx.alloc(ma * 128 * 4)?,
            d_at_b: ctx.alloc(ma * 128 * 4)?,
            d_at_kin: ctx.alloc(mnw * 128 * 128 * 4)?,
            d_at_qq: ctx.alloc(ma * 128 * 4)?,
            d_at_kk: ctx.alloc(mnw * 128 * 128 * 4)?,
            d_at_vv: ctx.alloc(mnw * 128 * 128 * 4)?,
            d_at_gg: ctx.alloc(ma * 128 * 4)?,
            d_at_og: ctx.alloc(ma * 128 * 4)?,
            d_at_battn: ctx.alloc(ma * 128 * 4)?,
            d_at_swish: ctx.alloc(ma * 512 * 4)?,
            d_at_a2b: ctx.alloc(ma * 256 * 4)?,
            d_at_hmid: ctx.alloc(ma * 256 * 4)?,
            d_q2a: ctx.alloc(ma * 768 * 4)?,
            d_a2q: ctx.alloc(mn * 128 * 4)?,

            d_a: ctx.alloc(mn * 768 * 4)?,
            d_tok_an: ctx.alloc(mn * 768 * 4)?,
            d_tok_sn: ctx.alloc(mn * 768 * 4)?,
            d_tok_sc: ctx.alloc(mn * 768 * 4)?,
            d_tok_bi: ctx.alloc(mn * 768 * 4)?,
            d_tok_b: ctx.alloc(mn * 768 * 4)?,
            d_tok_qkvg: ctx.alloc(mn * 3072 * 4)?,
            d_tok_og: ctx.alloc(mn * 768 * 4)?,
            d_tok_battn: ctx.alloc(mn * 768 * 4)?,
            d_tok_a2b: ctx.alloc(mn * 1536 * 4)?,
            d_tok_hmid: ctx.alloc(mn * 1536 * 4)?,
        })
    }
}

fn ln_16_project_4(p: &[f32; 16], ln_w: &[f32], ln_b: &[f32], w4x16: &[f32], dst4: &mut [f32]) {
    let mean: f32 = p.iter().sum::<f32>() / 16.0;
    let var: f32 = p.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 16.0;
    let inv_std = 1.0f32 / (var + 1e-5f32).sqrt();
    let mut p_ln = [0.0f32; 16];
    for i in 0..16 {
        p_ln[i] = (p[i] - mean) * inv_std * ln_w[i] + ln_b[i];
    }
    for o in 0..4 {
        let row = &w4x16[o * 16..(o + 1) * 16];
        let mut s = 0.0f32;
        for i in 0..16 {
            s += row[i] * p_ln[i];
        }
        dst4[o] = s;
    }
}

impl Boltz2GpuEngine {
    /// Runs `DiffusionConditioning` + static `SingleConditioning` embedding ONCE per case.
    pub fn prepare_diffusion_conditioning(
        &self,
        case: &CaseInputs,
        s_inputs: &[f32], // [N, 384]
        s_trunk: &[f32],  // [N, 384]
        z_trunk: &[f32],  // [N*N, 128]
        rel_pos: &[f32],  // [N*N, 128]
    ) -> Result<DiffusionCondCache, String> {
        let dw = self.diff.as_ref().ok_or("Diffusion weights were not loaded")?;
        let a = case.n_atoms;
        let n = case.n_tokens;
        let nn = n * n;
        let nw = a / 32;

        // 0. Build atom<->token index maps (contiguous 1-hot token assignment)
        let mut atom_tok_idx = vec![-1i32; a];
        let mut tok_atom_start = vec![0i32; n];
        let mut tok_atom_count = vec![0i32; n];
        for at in 0..a {
            let row = &case.atom_to_token[at * n..(at + 1) * n];
            for tok in 0..n {
                if row[tok] > 0.5 {
                    atom_tok_idx[at] = tok as i32;
                    if tok_atom_count[tok] == 0 {
                        tok_atom_start[tok] = at as i32;
                    }
                    tok_atom_count[tok] += 1;
                    break;
                }
            }
        }

        // 1. PairwiseConditioning: z = pairwise_conditioner(z_trunk, rel_pos) (replaces z!)
        let d_z_trunk = self.ctx.upload_f32(z_trunk)?;
        let d_rel_pos = self.ctx.upload_f32(rel_pos)?;
        let d_zcat = self.ctx.alloc(nn * 256 * 4)?;
        let d_zcat_ln = self.ctx.alloc(nn * 256 * 4)?;
        {
            let mut pa = d_z_trunk.ptr;
            let mut pb = d_rel_pos.ptr;
            let mut po = d_zcat.ptr;
            let mut nnl = nn as i64;
            let grid_256 = ((nn * 256 + 255) / 256) as u32;
            let mut args: [*mut c_void; 4] = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut nnl as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("cat_128_128_f32", (grid_256, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        drop(d_z_trunk);
        drop(d_rel_pos);

        self.ln_f32_to_f32(d_zcat.ptr, dw.pw_cond_ln_w.ptr, dw.pw_cond_ln_b.ptr, d_zcat_ln.ptr, nn, 256)?;
        drop(d_zcat);

        let d_z_cond = self.ctx.alloc(nn * 128 * 4)?;
        self.ctx.linear_f32(d_zcat_ln.ptr, dw.pw_cond_proj_w.ptr, d_z_cond.ptr, nn, 256, 128, 0.0)?;
        drop(d_zcat_ln);

        let d_znorm = self.ctx.alloc(nn * 128 * 4)?;
        let d_zfc12 = self.ctx.alloc(nn * 512 * 4)?;
        let d_zmid = self.ctx.alloc(nn * 256 * 4)?;
        self.run_transition_f32_add_f32(&dw.pw_cond_tr0, d_z_cond.ptr, d_znorm.ptr, d_zfc12.ptr, d_zmid.ptr, nn)?;
        self.run_transition_f32_add_f32(&dw.pw_cond_tr1, d_z_cond.ptr, d_znorm.ptr, d_zfc12.ptr, d_zmid.ptr, nn)?;
        drop(d_zfc12);
        drop(d_zmid);

        // 2. token_trans_proj_z[0..24]: each [N*N, 16] FP32
        let mut d_token_trans_bias = Vec::with_capacity(24);
        for pz in &dw.token_trans_proj_z {
            self.ln_f32_to_f32(d_z_cond.ptr, pz.ln_w.ptr, pz.ln_b.ptr, d_znorm.ptr, nn, 128)?;
            let d_b = self.ctx.alloc(nn * 16 * 4)?;
            self.ctx.linear_f32(d_znorm.ptr, pz.w.ptr, d_b.ptr, nn, 128, 16, 0.0)?;
            d_token_trans_bias.push(d_b);
        }

        // 3. z_to_p_trans(z_cond) -> [N*N, 16] -> download to CPU (only 256^2 * 16 * 4 = 4 MB!)
        self.ln_f32_to_f32(d_z_cond.ptr, dw.ae_z2p_ln_w.ptr, dw.ae_z2p_ln_b.ptr, d_znorm.ptr, nn, 128)?;
        let d_z2p = self.ctx.alloc(nn * 16 * 4)?;
        self.ctx.linear_f32(d_znorm.ptr, dw.ae_z2p_w.ptr, d_z2p.ptr, nn, 128, 16, 0.0)?;
        let z2p_host = self.ctx.download_f32(d_z2p.ptr, nn * 16)?;
        drop(d_z2p);
        drop(d_znorm);
        drop(d_z_cond);

        // 4. AtomEncoder(structure_prediction=True): q_cond (before s_to_c) and c_cond (after s_to_c)
        let atom_feats = case.build_atom_feats();
        let d_feats = self.ctx.upload_f32(&atom_feats)?;
        let d_q_cond = self.ctx.alloc(a * 128 * 4)?;
        self.ctx.linear_f32(d_feats.ptr, dw.ae_embed_w.ptr, d_q_cond.ptr, a, 388, 128, 0.0)?;
        self.launch_bias("add_bias_f32", d_q_cond.ptr, dw.ae_embed_b.ptr, a, 128)?;
        drop(d_feats);

        let d_s_trunk = self.ctx.upload_f32(s_trunk)?;
        let d_st_ln = self.ctx.alloc(n * 384 * 4)?;
        let d_s2c_tok = self.ctx.alloc(n * 128 * 4)?;
        self.ln_f32_to_f32(d_s_trunk.ptr, dw.ae_s2c_ln_w.ptr, dw.ae_s2c_ln_b.ptr, d_st_ln.ptr, n, 384)?;
        self.ctx.linear_f32(d_st_ln.ptr, dw.ae_s2c_w.ptr, d_s2c_tok.ptr, n, 384, 128, 0.0)?;
        let s2c_tok_host = self.ctx.download_f32(d_s2c_tok.ptr, n * 128)?;
        let q_host = self.ctx.download_f32(d_q_cond.ptr, a * 128)?;
        drop(d_st_ln);
        drop(d_s2c_tok);
        drop(d_s_trunk);

        let mut c_host = q_host;
        for at in 0..a {
            let tok = atom_tok_idx[at];
            if tok >= 0 {
                let srow = &s2c_tok_host[(tok as usize) * 128..(tok as usize + 1) * 128];
                let crow = &mut c_host[at * 128..(at + 1) * 128];
                for d in 0..128 {
                    crow[d] += srow[d];
                }
            }
        }
        let d_c_cond = self.ctx.upload_f32(&c_host)?;

        // 5. Windowed pairwise `p[NW, 32, 128, 16]` -> `atom_enc_bias[3]` & `atom_dec_bias[3]`
        let pos_keys = CaseInputs::single_to_keys_f32(&case.ref_pos, a, 3);
        let mask_f: Vec<f32> = case.atom_pad_mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        let mask_keys = CaseInputs::single_to_keys_f32(&mask_f, a, 1);
        let uid_f: Vec<f32> = case.ref_space_uid.iter().map(|&u| u as f32).collect();
        let uid_keys = CaseInputs::single_to_keys_f32(&uid_f, a, 1);

        // Windowed key token indices [NW * 128]
        let mut key_tok_idx = vec![-1i32; nw * 128];
        for w in 0..nw {
            for slot in 0..8usize {
                let j = (2 * w) as isize - 3 + (slot as isize);
                if j >= 0 && (j as usize) < 2 * nw {
                    let src_a0 = (j as usize) * 16;
                    let dst_k0 = w * 128 + slot * 16;
                    key_tok_idx[dst_k0..dst_k0 + 16].copy_from_slice(&atom_tok_idx[src_a0..src_a0 + 16]);
                }
            }
        }

        let mut cq = vec![0.0f32; a * 16];
        let mut ck_raw = vec![0.0f32; a * 16];
        for idx in 0..a {
            let cr = &c_host[idx * 128..(idx + 1) * 128];
            for o in 0..16 {
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                let wq = &dw.ae_c2pq_w[o * 128..(o + 1) * 128];
                let wk = &dw.ae_c2pk_w[o * 128..(o + 1) * 128];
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

        let total_pairs = nw * 32 * 128;
        let mut enc_b = [
            vec![0.0f32; total_pairs * 4],
            vec![0.0f32; total_pairs * 4],
            vec![0.0f32; total_pairs * 4],
        ];
        let mut dec_b = [
            vec![0.0f32; total_pairs * 4],
            vec![0.0f32; total_pairs * 4],
            vec![0.0f32; total_pairs * 4],
        ];

        for w in 0..nw {
            for qi in 0..32 {
                let q_atom = w * 32 + qi;
                let q_pos = &case.ref_pos[q_atom * 3..q_atom * 3 + 3];
                let q_mask = case.atom_pad_mask[q_atom];
                let q_uid = case.ref_space_uid[q_atom];
                let ti = atom_tok_idx[q_atom];
                let cq_vec = &cq[q_atom * 16..q_atom * 16 + 16];

                for kj in 0..128 {
                    let wk_idx = w * 128 + kj;
                    let pair_idx = (w * 32 + qi) * 128 + kj;
                    let k_mask = mask_keys[wk_idx] > 0.5;
                    let k_uid = uid_keys[wk_idx].round() as i64;
                    let valid = q_mask && k_mask && (q_uid == k_uid);

                    let mut p = [0.0f32; 16];
                    if valid {
                        let kp = &pos_keys[wk_idx * 3..wk_idx * 3 + 3];
                        let dx = kp[0] - q_pos[0];
                        let dy = kp[1] - q_pos[1];
                        let dz = kp[2] - q_pos[2];
                        let d_norm = 1.0f32 / (1.0f32 + dx * dx + dy * dy + dz * dz);
                        for o in 0..16 {
                            let wp = &dw.ae_pos_w[o * 3..o * 3 + 3];
                            p[o] = wp[0] * dx + wp[1] * dy + wp[2] * dz
                                + dw.ae_dist_w[o] * d_norm
                                + dw.ae_mask_w[o];
                        }
                    }
                    let tj = key_tok_idx[wk_idx];
                    if ti >= 0 && tj >= 0 {
                        let zp = &z2p_host[((ti as usize) * n + (tj as usize)) * 16..((ti as usize) * n + (tj as usize) + 1) * 16];
                        for o in 0..16 {
                            p[o] += zp[o];
                        }
                    }
                    let ck_vec = &ck_keys[wk_idx * 16..wk_idx * 16 + 16];
                    for o in 0..16 {
                        p[o] += cq_vec[o] + ck_vec[o];
                    }

                    // p = p + p_mlp(p)
                    let mut h1 = [0.0f32; 16];
                    for o in 0..16 {
                        let mut s = 0.0f32;
                        for d in 0..16 {
                            s += p[d].max(0.0) * dw.ae_pmlp1_w[o * 16 + d];
                        }
                        h1[o] = s;
                    }
                    let mut h2 = [0.0f32; 16];
                    for o in 0..16 {
                        let mut s = 0.0f32;
                        for d in 0..16 {
                            s += h1[d].max(0.0) * dw.ae_pmlp3_w[o * 16 + d];
                        }
                        h2[o] = s;
                    }
                    for o in 0..16 {
                        let mut s = 0.0f32;
                        for d in 0..16 {
                            s += h2[d].max(0.0) * dw.ae_pmlp5_w[o * 16 + d];
                        }
                        p[o] += s;
                    }

                    for l in 0..3 {
                        ln_16_project_4(
                            &p,
                            &dw.enc_projz_ln_w[l],
                            &dw.enc_projz_ln_b[l],
                            &dw.enc_projz_w[l],
                            &mut enc_b[l][pair_idx * 4..pair_idx * 4 + 4],
                        );
                        ln_16_project_4(
                            &p,
                            &dw.dec_projz_ln_w[l],
                            &dw.dec_projz_ln_b[l],
                            &dw.dec_projz_w[l],
                            &mut dec_b[l][pair_idx * 4..pair_idx * 4 + 4],
                        );
                    }
                }
            }
        }

        let d_atom_enc_bias = [
            self.ctx.upload_f32(&enc_b[0])?,
            self.ctx.upload_f32(&enc_b[1])?,
            self.ctx.upload_f32(&enc_b[2])?,
        ];
        let d_atom_dec_bias = [
            self.ctx.upload_f32(&dec_b[0])?,
            self.ctx.upload_f32(&dec_b[1])?,
            self.ctx.upload_f32(&dec_b[2])?,
        ];

        // 6. Static SingleConditioning base: single_embed(norm_single(cat(s_trunk, s_inputs))) [N, 768]
        let mut s_cat = vec![0.0f32; n * 768];
        for i in 0..n {
            s_cat[i * 768..i * 768 + 384].copy_from_slice(&s_trunk[i * 384..(i + 1) * 384]);
            s_cat[i * 768 + 384..(i + 1) * 768].copy_from_slice(&s_inputs[i * 384..(i + 1) * 384]);
        }
        let d_scat = self.ctx.upload_f32(&s_cat)?;
        let d_scat_ln = self.ctx.alloc(n * 768 * 4)?;
        self.ln_f32_to_f32(d_scat.ptr, dw.sc_norm_single_w.ptr, dw.sc_norm_single_b.ptr, d_scat_ln.ptr, n, 768)?;
        let d_s_single_base = self.ctx.alloc(n * 768 * 4)?;
        self.ctx.linear_f32(d_scat_ln.ptr, dw.sc_single_embed_w.ptr, d_s_single_base.ptr, n, 768, 768, 0.0)?;
        self.launch_bias("add_bias_f32", d_s_single_base.ptr, dw.sc_single_embed_b.ptr, n, 768)?;

        let d_atom_key_mask = self.ctx.upload_f32(&mask_keys)?;
        let d_token_mask = self.ctx.upload_f32(&case.token_pad_mask)?;
        let upload_i32 = |v: &[i32]| -> Result<GpuBuf, String> {
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            self.ctx.upload_bytes(bytes)
        };
        let d_atom_tok_idx = upload_i32(&atom_tok_idx)?;
        let d_tok_atom_start = upload_i32(&tok_atom_start)?;
        let d_tok_atom_count = upload_i32(&tok_atom_count)?;

        Ok(DiffusionCondCache {
            n_atoms: a,
            n_tokens: n,
            d_q_cond,
            d_c_cond,
            d_atom_enc_bias,
            d_atom_dec_bias,
            d_token_trans_bias,
            d_s_single_base,
            d_atom_key_mask,
            d_token_mask,
            d_atom_tok_idx,
            d_tok_atom_start,
            d_tok_atom_count,
        })
    }

    fn run_batched_atom_transformer(
        &self,
        layers: &[AtomDiffLayerWeights; 3],
        biases: &[GpuBuf; 3],
        cond: &DiffusionCondCache,
        sc: &DiffusionScratch,
        m: usize,
    ) -> Result<(), String> {
        let a = cond.n_atoms;
        let nw = a / 32;
        let ma = m * a;
        let mnw = m * nw;

        for l_idx in 0..3 {
            let lw = &layers[l_idx];
            self.run_adaln_dim_gpu(
                &lw.adaln,
                sc.d_q.ptr,
                sc.d_c_m.ptr,
                sc.d_at_an.ptr,
                sc.d_at_cn.ptr,
                sc.d_at_sc.ptr,
                sc.d_at_bi.ptr,
                sc.d_at_b.ptr,
                ma,
                128,
            )?;

            // GPU windowed key gather: sc.d_at_b [M, A, 128] -> sc.d_at_kin [M * NW, 128, 128]
            {
                let mut psrc = sc.d_at_b.ptr;
                let mut pdst = sc.d_at_kin.ptr;
                let mut mi = m as c_int;
                let mut nwi = nw as c_int;
                let mut di = 128 as c_int;
                let total = mnw * 128 * 128;
                let grid = ((total + 255) / 256) as u32;
                let mut args: [*mut c_void; 5] = [
                    &mut psrc as *mut _ as *mut c_void,
                    &mut pdst as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                    &mut nwi as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("single_to_keys_batched_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }

            self.ctx.linear_f32(sc.d_at_b.ptr, lw.q_w.ptr, sc.d_at_qq.ptr, ma, 128, 128, 0.0)?;
            self.launch_bias("add_bias_f32", sc.d_at_qq.ptr, lw.q_b.ptr, ma, 128)?;
            self.ctx.linear_f32(sc.d_at_kin.ptr, lw.k_w.ptr, sc.d_at_kk.ptr, mnw * 128, 128, 128, 0.0)?;
            self.ctx.linear_f32(sc.d_at_kin.ptr, lw.v_w.ptr, sc.d_at_vv.ptr, mnw * 128, 128, 128, 0.0)?;
            self.ctx.linear_f32(sc.d_at_b.ptr, lw.g_w.ptr, sc.d_at_gg.ptr, ma, 128, 128, 0.0)?;

            {
                let mut pq = sc.d_at_qq.ptr;
                let mut pk = sc.d_at_kk.ptr;
                let mut pv = sc.d_at_vv.ptr;
                let mut pg = sc.d_at_gg.ptr;
                let mut pb = biases[l_idx].ptr;
                let mut pm = cond.d_atom_key_mask.ptr;
                let mut po = sc.d_at_og.ptr;
                let mut bb = mnw as c_int;
                let mut b_bias = nw as c_int;
                let mut b_mask = nw as c_int;
                let mut ql = 32 as c_int;
                let mut kl = 128 as c_int;
                let mut nh = 4 as c_int;
                let mut hd = 32 as c_int;
                let mut scale = 1.0f32 / (32.0f32).sqrt();
                let mut inf_v = 1e6f32;
                let mut args: [*mut c_void; 16] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut pg as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut b_bias as *mut _ as *mut c_void,
                    &mut b_mask as *mut _ as *mut c_void,
                    &mut ql as *mut _ as *mut c_void,
                    &mut kl as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut inf_v as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch("attn_pair_bias_bcast_f32", (mnw as u32, 4, 8), (128, 1, 1), 0, &mut args)?;
                }
            }

            self.ctx.linear_f32(sc.d_at_og.ptr, lw.o_w.ptr, sc.d_at_battn.ptr, ma, 128, 128, 0.0)?;
            self.ctx.linear_f32(sc.d_c_m.ptr, lw.out_proj_w.ptr, sc.d_at_sc.ptr, ma, 128, 128, 0.0)?;
            self.launch_bias("add_bias_f32", sc.d_at_sc.ptr, lw.out_proj_b.ptr, ma, 128)?;

            let grid_ma128 = ((ma * 128 + 255) / 256) as u32;
            {
                let mut pq_dst = sc.d_q.ptr;
                let mut pg_out = sc.d_at_sc.ptr;
                let mut pv_out = sc.d_at_battn.ptr;
                let mut total = (ma * 128) as i64;
                let mut args: [*mut c_void; 4] = [
                    &mut pq_dst as *mut _ as *mut c_void,
                    &mut pg_out as *mut _ as *mut c_void,
                    &mut pv_out as *mut _ as *mut c_void,
                    &mut total as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("gated_residual_add_f32", (grid_ma128, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }

            // ConditionedTransitionBlock (128 -> 256 -> 128)
            self.run_adaln_dim_gpu(
                &lw.tr_adaln,
                sc.d_q.ptr,
                sc.d_c_m.ptr,
                sc.d_at_an.ptr,
                sc.d_at_cn.ptr,
                sc.d_at_sc.ptr,
                sc.d_at_bi.ptr,
                sc.d_at_b.ptr,
                ma,
                128,
            )?;
            self.ctx.linear_f32(sc.d_at_b.ptr, lw.tr_swish_w.ptr, sc.d_at_swish.ptr, ma, 128, 512, 0.0)?;
            self.ctx.linear_f32(sc.d_at_b.ptr, lw.tr_a2b_w.ptr, sc.d_at_a2b.ptr, ma, 128, 256, 0.0)?;
            {
                let mut psw = sc.d_at_swish.ptr;
                let mut pab = sc.d_at_a2b.ptr;
                let mut phm = sc.d_at_hmid.ptr;
                let mut rows = ma as c_int;
                let mut hh = 256 as c_int;
                let grid_ma256 = ((ma * 256 + 255) / 256) as u32;
                let mut args: [*mut c_void; 5] = [
                    &mut psw as *mut _ as *mut c_void,
                    &mut pab as *mut _ as *mut c_void,
                    &mut phm as *mut _ as *mut c_void,
                    &mut rows as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("cond_swiglu_mul_f32", (grid_ma256, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }
            self.ctx.linear_f32(sc.d_at_hmid.ptr, lw.tr_b2a_w.ptr, sc.d_at_battn.ptr, ma, 256, 128, 0.0)?;
            self.ctx.linear_f32(sc.d_c_m.ptr, lw.tr_out_proj_w.ptr, sc.d_at_sc.ptr, ma, 128, 128, 0.0)?;
            self.launch_bias("add_bias_f32", sc.d_at_sc.ptr, lw.tr_out_proj_b.ptr, ma, 128)?;
            {
                let mut pq_dst = sc.d_q.ptr;
                let mut pg_out = sc.d_at_sc.ptr;
                let mut pv_out = sc.d_at_battn.ptr;
                let mut total = (ma * 128) as i64;
                let mut args: [*mut c_void; 4] = [
                    &mut pq_dst as *mut _ as *mut c_void,
                    &mut pg_out as *mut _ as *mut c_void,
                    &mut pv_out as *mut _ as *mut c_void,
                    &mut total as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("gated_residual_add_f32", (grid_ma128, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }
        }
        Ok(())
    }

    /// Runs `AtomDiffusion::preconditioned_network_forward` for `m` parallel samples (`1 <= m <= sc.max_m`).
    /// `noised_coords_host` has length `m * A * 3`; returns denoised `x0` coordinates `[m * A * 3]`.
    pub fn preconditioned_network_forward(
        &self,
        cond: &DiffusionCondCache,
        sc: &DiffusionScratch,
        noised_coords_host: &[f32],
        sigma: f32,
        m: usize,
    ) -> Result<Vec<f32>, String> {
        let dw = self.diff.as_ref().ok_or("Diffusion weights were not loaded")?;
        let a = cond.n_atoms;
        let n = cond.n_tokens;
        let ma = m * a;
        let mn = m * n;
        if m == 0 || m > sc.max_m {
            return Err(format!("invalid batch multiplicity {m} (max {})", sc.max_m));
        }
        if noised_coords_host.len() != ma * 3 {
            return Err(format!("noised_coords len {} != {}", noised_coords_host.len(), ma * 3));
        }

        // Preconditioning factors (`diffusionv2.py:239-250`)
        let sd2 = SIGMA_DATA * SIGMA_DATA;
        let s2 = sigma * sigma;
        let denom = (s2 + sd2).sqrt();
        let c_skip = sd2 / (s2 + sd2);
        let c_out = sigma * SIGMA_DATA / denom;
        let c_in = 1.0f32 / denom;
        let c_noise = (sigma.max(1e-20f32) / SIGMA_DATA).ln() * 0.25f32;

        // Upload noised coords -> scale by c_in into d_r_noisy
        let noised_bytes = unsafe {
            std::slice::from_raw_parts(noised_coords_host.as_ptr() as *const u8, ma * 3 * 4)
        };
        self.ctx.copy_htod(sc.d_noised.ptr, noised_bytes)?;
        {
            let mut psrc = sc.d_noised.ptr;
            let mut pdst = sc.d_r_noisy.ptr;
            let mut alpha = c_in;
            let mut tot = (ma * 3) as i64;
            let grid = ((ma * 3 + 255) / 256) as u32;
            let mut args: [*mut c_void; 4] = [
                &mut psrc as *mut _ as *mut c_void,
                &mut pdst as *mut _ as *mut c_void,
                &mut alpha as *mut _ as *mut c_void,
                &mut tot as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("scale_copy_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }

        // 1. SingleConditioning for B=1 -> tile to M (`s` and `s_to_a_linear(s)`)
        let time_vec = dw.time_fourier_to_single_768(c_noise);
        let time_bytes = unsafe { std::slice::from_raw_parts(time_vec.as_ptr() as *const u8, 768 * 4) };
        self.ctx.copy_htod(sc.d_time_768.ptr, time_bytes)?;
        self.ctx.copy_dtod(sc.d_s1.ptr, cond.d_s_single_base.ptr, n * 768 * 4)?;
        self.launch_bias("add_bias_f32", sc.d_s1.ptr, sc.d_time_768.ptr, n, 768)?;
        self.run_transition_f32_add_f32(&dw.sc_tr0, sc.d_s1.ptr, sc.d_s1_norm.ptr, sc.d_s1_fc12.ptr, sc.d_s1_mid.ptr, n)?;
        self.run_transition_f32_add_f32(&dw.sc_tr1, sc.d_s1.ptr, sc.d_s1_norm.ptr, sc.d_s1_fc12.ptr, sc.d_s1_mid.ptr, n)?;

        self.ln_f32_to_f32(sc.d_s1.ptr, dw.s2a_ln_w.ptr, dw.s2a_ln_b.ptr, sc.d_s1_norm.ptr, n, 768)?;
        self.ctx.linear_f32(sc.d_s1_norm.ptr, dw.s2a_w.ptr, sc.d_s2a_1.ptr, n, 768, 768, 0.0)?;

        let tile_to_m = |src: CUdeviceptr, dst: CUdeviceptr, slice_elems: usize| -> Result<(), String> {
            let mut psrc = src;
            let mut pdst = dst;
            let mut mi = m as c_int;
            let mut sl = slice_elems as i64;
            let grid = ((m * slice_elems + 255) / 256) as u32;
            let mut args: [*mut c_void; 4] = [
                &mut psrc as *mut _ as *mut c_void,
                &mut pdst as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("tile_batch_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args) }
        };
        tile_to_m(sc.d_s1.ptr, sc.d_s_m.ptr, n * 768)?;
        tile_to_m(sc.d_s2a_1.ptr, sc.d_s2a_m.ptr, n * 768)?;

        // 2. AtomAttentionEncoder: q = tile(q_cond) + r_to_q_trans(r_noisy)
        tile_to_m(cond.d_q_cond.ptr, sc.d_q.ptr, a * 128)?;
        self.ctx.linear_f32(sc.d_r_noisy.ptr, dw.r_to_q_w.ptr, sc.d_q.ptr, ma, 3, 128, 1.0)?;

        self.run_batched_atom_transformer(&dw.atom_enc_layers, &cond.d_atom_enc_bias, cond, sc, m)?;

        // q_to_a = ReLU(atom_to_token_trans(q)) [M*A, 768] -> mean pool per token into d_a [M*N, 768]
        self.ctx.linear_f32(sc.d_q.ptr, dw.atom_to_token_w.ptr, sc.d_q2a.ptr, ma, 128, 768, 0.0)?;
        {
            let mut px = sc.d_q2a.ptr;
            let mut tot = (ma * 768) as i64;
            let grid = ((ma * 768 + 255) / 256) as u32;
            let mut args: [*mut c_void; 2] = [
                &mut px as *mut _ as *mut c_void,
                &mut tot as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("relu_inplace_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        {
            let mut pqa = sc.d_q2a.ptr;
            let mut pts = cond.d_tok_atom_start.ptr;
            let mut ptc = cond.d_tok_atom_count.ptr;
            let mut pao = sc.d_a.ptr;
            let mut mi = m as c_int;
            let mut ai = a as c_int;
            let mut ni = n as c_int;
            let mut di = 768 as c_int;
            let grid = ((mn * 768 + 255) / 256) as u32;
            let mut args: [*mut c_void; 8] = [
                &mut pqa as *mut _ as *mut c_void,
                &mut pts as *mut _ as *mut c_void,
                &mut ptc as *mut _ as *mut c_void,
                &mut pao as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut ai as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("atom_to_token_mean_batched_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }

        // 3. a = a + s_to_a_linear(s) + 24-layer DiffusionTransformer + a_norm
        self.launch_elem2("add_inplace_f32", sc.d_a.ptr, sc.d_s2a_m.ptr, mn * 768)?;

        let bytes_mn768 = (mn * 768 * 4) as u64;
        let w_stride_768 = (768 * 768 * 4) as u64;
        let grid_mn768 = ((mn * 768 + 255) / 256) as u32;
        let grid_mn1536 = ((mn * 1536 + 255) / 256) as u32;

        for (l_idx, lw) in dw.token_layers.iter().enumerate() {
            self.run_adaln_dim_gpu(
                &lw.adaln,
                sc.d_a.ptr,
                sc.d_s_m.ptr,
                sc.d_tok_an.ptr,
                sc.d_tok_sn.ptr,
                sc.d_tok_sc.ptr,
                sc.d_tok_bi.ptr,
                sc.d_tok_b.ptr,
                mn,
                768,
            )?;

            let q_ptr = sc.d_tok_qkvg.ptr;
            let k_ptr = q_ptr + bytes_mn768;
            let v_ptr = k_ptr + bytes_mn768;
            let g_ptr = v_ptr + bytes_mn768;
            self.ctx.linear_f32(sc.d_tok_b.ptr, lw.qkvg_w.ptr, q_ptr, mn, 768, 768, 0.0)?;
            self.launch_bias("add_bias_f32", q_ptr, lw.q_b.ptr, mn, 768)?;
            self.ctx.linear_f32(sc.d_tok_b.ptr, lw.qkvg_w.ptr + w_stride_768, k_ptr, mn, 768, 768, 0.0)?;
            self.ctx.linear_f32(sc.d_tok_b.ptr, lw.qkvg_w.ptr + 2 * w_stride_768, v_ptr, mn, 768, 768, 0.0)?;
            self.ctx.linear_f32(sc.d_tok_b.ptr, lw.qkvg_w.ptr + 3 * w_stride_768, g_ptr, mn, 768, 768, 0.0)?;

            {
                let mut pq = q_ptr;
                let mut pk = k_ptr;
                let mut pv = v_ptr;
                let mut pg = g_ptr;
                let mut pb = cond.d_token_trans_bias[l_idx].ptr;
                let mut pm = cond.d_token_mask.ptr;
                let mut po = sc.d_tok_og.ptr;
                let mut bb = m as c_int;
                let mut b_bias = 1 as c_int;
                let mut b_mask = 1 as c_int;
                let mut ql = n as c_int;
                let mut kl = n as c_int;
                let mut nh = 16 as c_int;
                let mut hd = 48 as c_int;
                let mut scale = 1.0f32 / (48.0f32).sqrt();
                let mut inf_v = 1e6f32;
                let mut args: [*mut c_void; 16] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut pg as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut b_bias as *mut _ as *mut c_void,
                    &mut b_mask as *mut _ as *mut c_void,
                    &mut ql as *mut _ as *mut c_void,
                    &mut kl as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut inf_v as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(
                        "attn_pair_bias_bcast_f32",
                        (m as u32, 16, ((n + 3) / 4) as u32),
                        (128, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }

            self.ctx.linear_f32(sc.d_tok_og.ptr, lw.o_w.ptr, sc.d_tok_battn.ptr, mn, 768, 768, 0.0)?;
            self.ctx.linear_f32(sc.d_s_m.ptr, lw.out_proj_w.ptr, sc.d_tok_sc.ptr, mn, 768, 768, 0.0)?;
            self.launch_bias("add_bias_f32", sc.d_tok_sc.ptr, lw.out_proj_b.ptr, mn, 768)?;
            {
                let mut pa_dst = sc.d_a.ptr;
                let mut pg_out = sc.d_tok_sc.ptr;
                let mut pv_out = sc.d_tok_battn.ptr;
                let mut total = (mn * 768) as i64;
                let mut args: [*mut c_void; 4] = [
                    &mut pa_dst as *mut _ as *mut c_void,
                    &mut pg_out as *mut _ as *mut c_void,
                    &mut pv_out as *mut _ as *mut c_void,
                    &mut total as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("gated_residual_add_f32", (grid_mn768, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }

            // ConditionedTransitionBlock (768 -> 1536 -> 768)
            self.run_adaln_dim_gpu(
                &lw.tr_adaln,
                sc.d_a.ptr,
                sc.d_s_m.ptr,
                sc.d_tok_an.ptr,
                sc.d_tok_sn.ptr,
                sc.d_tok_sc.ptr,
                sc.d_tok_bi.ptr,
                sc.d_tok_b.ptr,
                mn,
                768,
            )?;
            self.ctx.linear_f32(sc.d_tok_b.ptr, lw.tr_swish_w.ptr, sc.d_tok_qkvg.ptr, mn, 768, 3072, 0.0)?;
            self.ctx.linear_f32(sc.d_tok_b.ptr, lw.tr_a2b_w.ptr, sc.d_tok_a2b.ptr, mn, 768, 1536, 0.0)?;
            {
                let mut psw = sc.d_tok_qkvg.ptr;
                let mut pab = sc.d_tok_a2b.ptr;
                let mut phm = sc.d_tok_hmid.ptr;
                let mut rows = mn as c_int;
                let mut hh = 1536 as c_int;
                let mut args: [*mut c_void; 5] = [
                    &mut psw as *mut _ as *mut c_void,
                    &mut pab as *mut _ as *mut c_void,
                    &mut phm as *mut _ as *mut c_void,
                    &mut rows as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("cond_swiglu_mul_f32", (grid_mn1536, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }
            self.ctx.linear_f32(sc.d_tok_hmid.ptr, lw.tr_b2a_w.ptr, sc.d_tok_battn.ptr, mn, 1536, 768, 0.0)?;
            self.ctx.linear_f32(sc.d_s_m.ptr, lw.tr_out_proj_w.ptr, sc.d_tok_sc.ptr, mn, 768, 768, 0.0)?;
            self.launch_bias("add_bias_f32", sc.d_tok_sc.ptr, lw.tr_out_proj_b.ptr, mn, 768)?;
            {
                let mut pa_dst = sc.d_a.ptr;
                let mut pg_out = sc.d_tok_sc.ptr;
                let mut pv_out = sc.d_tok_battn.ptr;
                let mut total = (mn * 768) as i64;
                let mut args: [*mut c_void; 4] = [
                    &mut pa_dst as *mut _ as *mut c_void,
                    &mut pg_out as *mut _ as *mut c_void,
                    &mut pv_out as *mut _ as *mut c_void,
                    &mut total as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("gated_residual_add_f32", (grid_mn768, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }
        }

        // a = a_norm(a) -> sc.d_tok_an
        self.ln_f32_to_f32(sc.d_a.ptr, dw.a_norm_w.ptr, dw.a_norm_b.ptr, sc.d_tok_an.ptr, mn, 768)?;

        // 4. AtomAttentionDecoder: q = q_skip + bmm(atom_to_token, a_to_q_trans(a))
        self.ctx.linear_f32(sc.d_tok_an.ptr, dw.a_to_q_w.ptr, sc.d_a2q.ptr, mn, 768, 128, 0.0)?;
        {
            let mut pa2q = sc.d_a2q.ptr;
            let mut pat = cond.d_atom_tok_idx.ptr;
            let mut pq = sc.d_q.ptr;
            let mut mi = m as c_int;
            let mut ai = a as c_int;
            let mut ni = n as c_int;
            let mut di = 128 as c_int;
            let grid = ((ma * 128 + 255) / 256) as u32;
            let mut args: [*mut c_void; 7] = [
                &mut pa2q as *mut _ as *mut c_void,
                &mut pat as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut ai as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("token_to_atom_add_batched_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }

        self.run_batched_atom_transformer(&dw.atom_dec_layers, &cond.d_atom_dec_bias, cond, sc, m)?;

        // r_update = LinearNoBias(LayerNorm(q)) [M*A, 3]
        self.ln_f32_to_f32(sc.d_q.ptr, dw.pos_ln_w.ptr, dw.pos_ln_b.ptr, sc.d_at_an.ptr, ma, 128)?;
        self.ctx.linear_f32(sc.d_at_an.ptr, dw.pos_proj_w.ptr, sc.d_r_update.ptr, ma, 128, 3, 0.0)?;

        // denoised = c_skip * noised + c_out * r_update
        {
            let mut pa = sc.d_noised.ptr;
            let mut pb = sc.d_r_update.ptr;
            let mut pdst = sc.d_denoised.ptr;
            let mut alpha = c_skip;
            let mut beta = c_out;
            let mut tot = (ma * 3) as i64;
            let grid = ((ma * 3 + 255) / 256) as u32;
            let mut args: [*mut c_void; 6] = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pdst as *mut _ as *mut c_void,
                &mut alpha as *mut _ as *mut c_void,
                &mut beta as *mut _ as *mut c_void,
                &mut tot as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("axpby_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }

        self.ctx.download_f32(sc.d_denoised.ptr, ma * 3)
    }
}

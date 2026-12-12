//! Full GPU Boltz-2 Fixed-Pose Affinity Inference Engine in Pure Rust + Embedded PTX.
//! Zero Python, zero PyTorch, zero ONNX Runtime, zero per-layer VRAM allocations.

use super::cuda_api::{CUdeviceptr, CudaContext, GpuBuf};
use super::init_stage::{CaseInputs, InitCpuWeights};
use super::kaff::{f32_to_bf16_bits, KaffStore};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

static PROF_DETAIL: AtomicBool = AtomicBool::new(false);
static PROF_TRIMUL_US: AtomicU64 = AtomicU64::new(0);
static PROF_TRIATTN_US: AtomicU64 = AtomicU64::new(0);
static PROF_TRANSZ_US: AtomicU64 = AtomicU64::new(0);
static PROF_SEQ_US: AtomicU64 = AtomicU64::new(0);

pub const KERNEL_NAMES: &[&str] = &[
    "cast_f16_to_bf16",
    "cast_f16_to_f32",
    "cast_f32_to_bf16",
    "cast_bf16_to_f32",
    "layernorm_f32_to_f32",
    "layernorm_f32_to_bf16",
    "layernorm_bf16_to_bf16",
    "adaln_modulate_f32",
    "add_bias_f32",
    "add_bias_bf16",
    "add_inplace_f32",
    "add_inplace_f32_from_bf16",
    "add_inplace_bf16",
    "relu_inplace_f32",
    "transition_silu_mul_bf16",
    "transition_silu_mul_f32",
    "cond_swiglu_mul_f32",
    "gated_residual_add_f32",
    "gated_residual_add_f32_from_bf16",
    "outer_add_z_init_f32",
    "transpose_2d_vec_f32",
    "transpose_add_2d_vec_f32_from_bf16",
    "transpose_add_2d_vec_f32",
    "trimul_split_bf16",
    "trimul_transpose_layernorm_padded_to_bf16",
    "trimul_split_bf16_to_f32",
    "trimul_split_f32",
    "trimul_transpose_layernorm_to_bf16",
    "trimul_transpose_layernorm_to_f32",
    "triattn_pack_qkv_bf16",
    "triattn_softmax_inplace_bf16",
    "triattn_softmax_to_bf16",
    "triattn_unpermute_gate_bf16",
    "flash_tri_attn_bf16",
    "flash_tri_attn_f32",
    "attn_pair_bias_f32",
    "build_msa_init_bf16",
    "pwa_softmax_bf16",
    "pwa_permute_v_bf16",
    "pwa_unpermute_gate_bf16",
    "opm_split_mask_bf16_to_f32",
    "opm_reshape_norm_to_bf16",
    "layernorm_transpose_f32_to_bf16",
    "gated_residual_add_trimul_bf16",
    "mul_mask_2d_f32",
    "cat_128_128_f32",
    "masked_pool_128_f32",
    "attn_pair_bias_bcast_f32",
    "single_to_keys_batched_f32",
    "tile_batch_f32",
    "add_time_cond_bias_f32",
    "scale_copy_f32",
    "axpby_f32",
    "atom_to_token_mean_batched_f32",
    "token_to_atom_add_batched_f32",
];

// ---------------------------------------------------------------------------
// Weight Structures on GPU
// ---------------------------------------------------------------------------

struct TriMulWeights {
    norm_in_w: GpuBuf,
    norm_in_b: GpuBuf,
    pg_in_w: GpuBuf, // fused [512, 128] (BF16 for trunk/MSA, FP32 for affinity)
    norm_out_w: GpuBuf,
    norm_out_b: GpuBuf,
    p_out_w: GpuBuf, // [128, 128]
    g_out_w: GpuBuf, // [128, 128]
}

struct TriAttnWeights {
    ln_w: GpuBuf,
    ln_b: GpuBuf,
    qkvgb_w: GpuBuf, // fused [516, 128]: Q(128), K(128), V(128), G(128), tri_bias(4)
    o_w: GpuBuf,     // [128, 128]
}

pub(crate) struct TransitionWeights {
    pub(crate) norm_w: GpuBuf,
    pub(crate) norm_b: GpuBuf,
    pub(crate) fc12_w: GpuBuf, // fused [2*H, D]
    pub(crate) fc3_w: GpuBuf,  // [D, H]
    pub(crate) hidden: usize,
    pub(crate) dim: usize,
}

struct PairformerNoSeqWeights {
    tri_mul_out: TriMulWeights,
    tri_mul_in: TriMulWeights,
    tri_att_start: TriAttnWeights,
    tri_att_end: TriAttnWeights,
    transition_z: TransitionWeights,
}

struct SeqAttnWeights {
    pre_norm_w: GpuBuf,
    pre_norm_b: GpuBuf,
    qkvg_w: GpuBuf, // fused [1536, 384] FP32 (since k_in == s_normed)
    q_b: GpuBuf,    // [384] FP32
    proj_z_ln_w: GpuBuf,
    proj_z_ln_b: GpuBuf,
    proj_z_w: GpuBuf, // [16, 128] FP32
    o_w: GpuBuf,      // [384, 384] FP32
}

struct PairformerLayerWeights {
    pairwise: PairformerNoSeqWeights,
    seq_attn: SeqAttnWeights,
    transition_s: TransitionWeights, // FP32 [384 -> 1536 -> 384]
}

struct MsaLayerWeights {
    pwa_norm_m_w: GpuBuf,
    pwa_norm_m_b: GpuBuf,
    pwa_norm_z_w: GpuBuf,
    pwa_norm_z_b: GpuBuf,
    pwa_vg_w: GpuBuf, // fused [512, 64] BF16 (proj_m + proj_g)
    pwa_z_w: GpuBuf,  // [8, 128] BF16
    pwa_o_w: GpuBuf,  // [64, 256] BF16
    msa_transition: TransitionWeights, // BF16 [64 -> 256 -> 64]
    opm_norm_w: GpuBuf,
    opm_norm_b: GpuBuf,
    opm_ab_w: GpuBuf, // fused [64, 64] BF16 (proj_a + proj_b)
    opm_o_w: GpuBuf,  // [128, 1024] BF16
    opm_o_b: GpuBuf,  // [128] FP32
    pairformer: PairformerNoSeqWeights,
}

pub(crate) struct AdaLnWeights {
    pub(crate) s_norm_w: GpuBuf,
    pub(crate) s_scale_w: GpuBuf,
    pub(crate) s_scale_b: GpuBuf,
    pub(crate) s_bias_w: GpuBuf,
}

pub(crate) struct AtomDiffLayerWeights {
    pub(crate) adaln: AdaLnWeights,
    pub(crate) q_w: GpuBuf,
    pub(crate) q_b: GpuBuf,
    pub(crate) k_w: GpuBuf,
    pub(crate) v_w: GpuBuf,
    pub(crate) g_w: GpuBuf,
    pub(crate) o_w: GpuBuf,
    pub(crate) out_proj_w: GpuBuf,
    pub(crate) out_proj_b: GpuBuf,
    pub(crate) tr_adaln: AdaLnWeights,
    pub(crate) tr_swish_w: GpuBuf,
    pub(crate) tr_a2b_w: GpuBuf,
    pub(crate) tr_b2a_w: GpuBuf,
    pub(crate) tr_out_proj_w: GpuBuf,
    pub(crate) tr_out_proj_b: GpuBuf,
}

struct AffinityModuleWeights {
    z_norm_w: GpuBuf,
    z_norm_b: GpuBuf,
    z_linear_w: GpuBuf,   // [128, 128] FP32
    s_to_z_in1_w: GpuBuf, // [128, 384] FP32
    s_to_z_in2_w: GpuBuf, // [128, 384] FP32
    pw_cond_ln_w: GpuBuf, // [256]
    pw_cond_ln_b: GpuBuf, // [256]
    pw_cond_proj_w: GpuBuf, // [128, 256] FP32
    pw_cond_tr0: TransitionWeights, // FP32 [128 -> 256 -> 128]
    pw_cond_tr1: TransitionWeights,
    stack: Vec<PairformerNoSeqWeights>, // FP32!
    // Readout MLP weights kept on CPU (input is just 128 pooled floats -> < 5 microseconds!)
    mlp_out0_w: Vec<f32>,
    mlp_out0_b: Vec<f32>,
    mlp_out2_w: Vec<f32>,
    mlp_out2_b: Vec<f32>,
    val0_w: Vec<f32>,
    val0_b: Vec<f32>,
    val2_w: Vec<f32>,
    val2_b: Vec<f32>,
    val4_w: Vec<f32>,
    val4_b: Vec<f32>,
    scr0_w: Vec<f32>,
    scr0_b: Vec<f32>,
    scr2_w: Vec<f32>,
    scr2_b: Vec<f32>,
    scr4_w: Vec<f32>,
    scr4_b: Vec<f32>,
    bin_w: f32,
    bin_b: f32,
}

pub struct Boltz2GpuEngine {
    pub ctx: Arc<CudaContext>,
    pub(crate) init_cpu: InitCpuWeights,
    // Atom encoder GPU weights (FP32)
    embed_atom_w: GpuBuf,
    embed_atom_b: GpuBuf,
    atom_layers: [AtomDiffLayerWeights; 3],
    atom_to_token_w: GpuBuf,
    // Trunk init & recycle
    s_init_w: GpuBuf, // BF16 [384, 384]
    z_init1_w: GpuBuf, // BF16 [128, 384]
    z_init2_w: GpuBuf, // BF16 [128, 384]
    s_norm_w: GpuBuf,
    s_norm_b: GpuBuf,
    z_norm_w: GpuBuf,
    z_norm_b: GpuBuf,
    s_recycle_w: GpuBuf, // BF16 [384, 384]
    z_recycle_w: GpuBuf, // BF16 [128, 128]
    // MSA
    msa_s_proj_w: GpuBuf,   // BF16 [64, 384]
    msa_proj_w_f32: GpuBuf, // FP32 [64, 36]
    msa_layers: Vec<MsaLayerWeights>,
    // Trunk Pairformer (64 layers)
    pairformer_layers: Vec<PairformerLayerWeights>,
    // Optional Affinity modules (FP32)
    aff1: Option<AffinityModuleWeights>,
    aff2: Option<AffinityModuleWeights>,
    // Optional Structure Diffusion modules (FP32)
    pub(crate) diff: Option<super::diffusion::DiffusionGpuWeights>,
    pub weights_vram_bytes: usize,
}

fn load_trimul(ctx: &Arc<CudaContext>, st: &KaffStore, pfx: &str, as_bf16: bool) -> Result<TriMulWeights, String> {
    let p_in = format!("{pfx}.p_in.weight");
    let g_in = format!("{pfx}.g_in.weight");
    let p_out = format!("{pfx}.p_out.weight");
    let g_out = format!("{pfx}.g_out.weight");
    Ok(TriMulWeights {
        norm_in_w: st.upload_f32(ctx, &format!("{pfx}.norm_in.weight"))?,
        norm_in_b: st.upload_f32(ctx, &format!("{pfx}.norm_in.bias"))?,
        pg_in_w: if as_bf16 {
            st.upload_fused_bf16(ctx, &[&p_in, &g_in])?
        } else {
            st.upload_fused_f32(ctx, &[&p_in, &g_in])?
        },
        norm_out_w: st.upload_f32(ctx, &format!("{pfx}.norm_out.weight"))?,
        norm_out_b: st.upload_f32(ctx, &format!("{pfx}.norm_out.bias"))?,
        p_out_w: if as_bf16 { st.upload_bf16(ctx, &p_out)? } else { st.upload_f32(ctx, &p_out)? },
        g_out_w: if as_bf16 { st.upload_bf16(ctx, &g_out)? } else { st.upload_f32(ctx, &g_out)? },
    })
}

fn load_triattn(ctx: &Arc<CudaContext>, st: &KaffStore, pfx: &str, as_bf16: bool) -> Result<TriAttnWeights, String> {
    let q = format!("{pfx}.mha.linear_q.weight");
    let k = format!("{pfx}.mha.linear_k.weight");
    let v = format!("{pfx}.mha.linear_v.weight");
    let g = format!("{pfx}.mha.linear_g.weight");
    let b = format!("{pfx}.linear.weight");
    let o = format!("{pfx}.mha.linear_o.weight");
    Ok(TriAttnWeights {
        ln_w: st.upload_f32(ctx, &format!("{pfx}.layer_norm.weight"))?,
        ln_b: st.upload_f32(ctx, &format!("{pfx}.layer_norm.bias"))?,
        qkvgb_w: if as_bf16 {
            st.upload_fused_bf16(ctx, &[&q, &k, &v, &g, &b])?
        } else {
            st.upload_fused_f32(ctx, &[&q, &k, &v, &g, &b])?
        },
        o_w: if as_bf16 { st.upload_bf16(ctx, &o)? } else { st.upload_f32(ctx, &o)? },
    })
}

pub(crate) fn load_transition(
    ctx: &Arc<CudaContext>,
    st: &KaffStore,
    pfx: &str,
    dim: usize,
    hidden: usize,
    as_bf16: bool,
) -> Result<TransitionWeights, String> {
    let fc1 = format!("{pfx}.fc1.weight");
    let fc2 = format!("{pfx}.fc2.weight");
    let fc3 = format!("{pfx}.fc3.weight");
    Ok(TransitionWeights {
        norm_w: st.upload_f32(ctx, &format!("{pfx}.norm.weight"))?,
        norm_b: st.upload_f32(ctx, &format!("{pfx}.norm.bias"))?,
        fc12_w: if as_bf16 {
            st.upload_fused_bf16(ctx, &[&fc1, &fc2])?
        } else {
            st.upload_fused_f32(ctx, &[&fc1, &fc2])?
        },
        fc3_w: if as_bf16 { st.upload_bf16(ctx, &fc3)? } else { st.upload_f32(ctx, &fc3)? },
        hidden,
        dim,
    })
}

fn load_pairformer_noseq(
    ctx: &Arc<CudaContext>,
    st: &KaffStore,
    pfx: &str,
    as_bf16: bool,
) -> Result<PairformerNoSeqWeights, String> {
    Ok(PairformerNoSeqWeights {
        tri_mul_out: load_trimul(ctx, st, &format!("{pfx}.tri_mul_out"), as_bf16)?,
        tri_mul_in: load_trimul(ctx, st, &format!("{pfx}.tri_mul_in"), as_bf16)?,
        tri_att_start: load_triattn(ctx, st, &format!("{pfx}.tri_att_start"), as_bf16)?,
        tri_att_end: load_triattn(ctx, st, &format!("{pfx}.tri_att_end"), as_bf16)?,
        transition_z: load_transition(ctx, st, &format!("{pfx}.transition_z"), 128, 512, as_bf16)?,
    })
}

pub(crate) fn load_adaln(ctx: &Arc<CudaContext>, st: &KaffStore, pfx: &str) -> Result<AdaLnWeights, String> {
    Ok(AdaLnWeights {
        s_norm_w: st.upload_f32(ctx, &format!("{pfx}.s_norm.weight"))?,
        s_scale_w: st.upload_f32(ctx, &format!("{pfx}.s_scale.weight"))?,
        s_scale_b: st.upload_f32(ctx, &format!("{pfx}.s_scale.bias"))?,
        s_bias_w: st.upload_f32(ctx, &format!("{pfx}.s_bias.weight"))?,
    })
}

pub(crate) fn load_diff_layer_by_prefix(
    ctx: &Arc<CudaContext>,
    st: &KaffStore,
    pfx: &str,
) -> Result<AtomDiffLayerWeights, String> {
    Ok(AtomDiffLayerWeights {
        adaln: load_adaln(ctx, st, &format!("{pfx}.adaln"))?,
        q_w: st.upload_f32(ctx, &format!("{pfx}.pair_bias_attn.proj_q.weight"))?,
        q_b: st.upload_f32(ctx, &format!("{pfx}.pair_bias_attn.proj_q.bias"))?,
        k_w: st.upload_f32(ctx, &format!("{pfx}.pair_bias_attn.proj_k.weight"))?,
        v_w: st.upload_f32(ctx, &format!("{pfx}.pair_bias_attn.proj_v.weight"))?,
        g_w: st.upload_f32(ctx, &format!("{pfx}.pair_bias_attn.proj_g.weight"))?,
        o_w: st.upload_f32(ctx, &format!("{pfx}.pair_bias_attn.proj_o.weight"))?,
        out_proj_w: st.upload_f32(ctx, &format!("{pfx}.output_projection.0.weight"))?,
        out_proj_b: st.upload_f32(ctx, &format!("{pfx}.output_projection.0.bias"))?,
        tr_adaln: load_adaln(ctx, st, &format!("{pfx}.transition.adaln"))?,
        tr_swish_w: st.upload_f32(ctx, &format!("{pfx}.transition.swish_gate.0.weight"))?,
        tr_a2b_w: st.upload_f32(ctx, &format!("{pfx}.transition.a_to_b.weight"))?,
        tr_b2a_w: st.upload_f32(ctx, &format!("{pfx}.transition.b_to_a.weight"))?,
        tr_out_proj_w: st.upload_f32(ctx, &format!("{pfx}.transition.output_projection.0.weight"))?,
        tr_out_proj_b: st.upload_f32(ctx, &format!("{pfx}.transition.output_projection.0.bias"))?,
    })
}

fn load_atom_diff_layer(ctx: &Arc<CudaContext>, st: &KaffStore, idx: usize) -> Result<AtomDiffLayerWeights, String> {
    let pfx = format!("input_embedder.atom_attention_encoder.atom_encoder.diffusion_transformer.layers.{idx}");
    load_diff_layer_by_prefix(ctx, st, &pfx)
}

fn load_affinity_module(
    ctx: &Arc<CudaContext>,
    st: &KaffStore,
    pfx: &str,
    num_blocks: usize,
) -> Result<AffinityModuleWeights, String> {
    let mut stack = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        stack.push(load_pairformer_noseq(
            ctx,
            st,
            &format!("{pfx}.pairformer_stack.layers.{i}"),
            false, // Affinity runs in FP32!
        )?);
    }
    let hp = format!("{pfx}.affinity_heads");
    Ok(AffinityModuleWeights {
        z_norm_w: st.upload_f32(ctx, &format!("{pfx}.z_norm.weight"))?,
        z_norm_b: st.upload_f32(ctx, &format!("{pfx}.z_norm.bias"))?,
        z_linear_w: st.upload_f32(ctx, &format!("{pfx}.z_linear.weight"))?,
        s_to_z_in1_w: st.upload_f32(ctx, &format!("{pfx}.s_to_z_prod_in1.weight"))?,
        s_to_z_in2_w: st.upload_f32(ctx, &format!("{pfx}.s_to_z_prod_in2.weight"))?,
        pw_cond_ln_w: st.upload_f32(ctx, &format!("{pfx}.pairwise_conditioner.dim_pairwise_init_proj.0.weight"))?,
        pw_cond_ln_b: st.upload_f32(ctx, &format!("{pfx}.pairwise_conditioner.dim_pairwise_init_proj.0.bias"))?,
        pw_cond_proj_w: st.upload_f32(ctx, &format!("{pfx}.pairwise_conditioner.dim_pairwise_init_proj.1.weight"))?,
        pw_cond_tr0: load_transition(ctx, st, &format!("{pfx}.pairwise_conditioner.transitions.0"), 128, 256, false)?,
        pw_cond_tr1: load_transition(ctx, st, &format!("{pfx}.pairwise_conditioner.transitions.1"), 128, 256, false)?,
        stack,
        mlp_out0_w: st.get_f32(&format!("{hp}.affinity_out_mlp.0.weight"))?,
        mlp_out0_b: st.get_f32(&format!("{hp}.affinity_out_mlp.0.bias"))?,
        mlp_out2_w: st.get_f32(&format!("{hp}.affinity_out_mlp.2.weight"))?,
        mlp_out2_b: st.get_f32(&format!("{hp}.affinity_out_mlp.2.bias"))?,
        val0_w: st.get_f32(&format!("{hp}.to_affinity_pred_value.0.weight"))?,
        val0_b: st.get_f32(&format!("{hp}.to_affinity_pred_value.0.bias"))?,
        val2_w: st.get_f32(&format!("{hp}.to_affinity_pred_value.2.weight"))?,
        val2_b: st.get_f32(&format!("{hp}.to_affinity_pred_value.2.bias"))?,
        val4_w: st.get_f32(&format!("{hp}.to_affinity_pred_value.4.weight"))?,
        val4_b: st.get_f32(&format!("{hp}.to_affinity_pred_value.4.bias"))?,
        scr0_w: st.get_f32(&format!("{hp}.to_affinity_pred_score.0.weight"))?,
        scr0_b: st.get_f32(&format!("{hp}.to_affinity_pred_score.0.bias"))?,
        scr2_w: st.get_f32(&format!("{hp}.to_affinity_pred_score.2.weight"))?,
        scr2_b: st.get_f32(&format!("{hp}.to_affinity_pred_score.2.bias"))?,
        scr4_w: st.get_f32(&format!("{hp}.to_affinity_pred_score.4.weight"))?,
        scr4_b: st.get_f32(&format!("{hp}.to_affinity_pred_score.4.bias"))?,
        bin_w: st.get_f32(&format!("{hp}.to_affinity_logits_binary.weight"))?[0],
        bin_b: st.get_f32(&format!("{hp}.to_affinity_logits_binary.bias"))?[0],
    })
}

// ---------------------------------------------------------------------------
// Pre-allocated Scratch Workspace (Zero allocation during 6 recycles!)
// ---------------------------------------------------------------------------

struct Scratch {
    // Pairwise scratch (BF16 & FP32)
    z_t_f32: GpuBuf,        // [N*N, 128] FP32
    z_norm_bf16: GpuBuf,    // [N*N, 128] BF16
    z_norm_f32: GpuBuf,     // [N*N, 128] FP32
    pg_516_bf16: GpuBuf,    // [N*N, 516] BF16 (reused for TriMul 512, TriAttn 516, Transition_z 1024 -> alloc 1024!)
    pg_1024_f32: GpuBuf,    // [N*N, 1024] FP32 (for Affinity FP32 blocks & OPM)
    tri_a_f32: GpuBuf,      // [128, N, N] FP32
    tri_b_f32: GpuBuf,      // [128, N, N] FP32
    tri_c_f32: GpuBuf,      // [128, N, N] FP32
    z_tmp1_bf16: GpuBuf,    // [N*N, 512] BF16
    z_tmp2_bf16: GpuBuf,    // [N*N, 128] BF16
    z_tmp1_f32: GpuBuf,     // [N*N, 512] FP32
    z_tmp2_f32: GpuBuf,     // [N*N, 128] FP32
    // Sequence scratch (FP32)
    s_norm_f32: GpuBuf,     // [N, 384]
    s_qkvg_f32: GpuBuf,     // [N, 1536]
    s_bias_f32: GpuBuf,     // [N*N, 16]
    s_tmp1_f32: GpuBuf,     // [N, 3072]
    s_tmp2_f32: GpuBuf,     // [N, 1536]
    // MSA scratch
    m_cur_bf16: GpuBuf,     // [S, N, 64] BF16
    m_norm_bf16: GpuBuf,    // [S, N, 64] BF16
    m_vg_bf16: GpuBuf,      // [S, N, 512] BF16 (reused for PWA vg 512 & MSA transition fc12 512!)
    m_vperm_bf16: GpuBuf,   // [8, N, S*32] BF16 (also reused as FP32 A_opm [S, N*32]!)
    m_operm_bf16: GpuBuf,   // [8, N, S*32] BF16 (also reused as FP32 B_opm [S, N*32]!)
    pwa_b_bf16: GpuBuf,     // [N*N, 8] BF16
    pwa_w_bf16: GpuBuf,     // [8, N, N] BF16
}

const MSA_S_CHUNK: usize = 2048;

impl Scratch {
    fn allocate(ctx: &Arc<CudaContext>, n: usize, s: usize) -> Result<Self, String> {
        let nn = n * n;
        let np = (n + 7) & !7;
        let nnp = np * np;
        let sn = s * n;
        let s_tile = s.min(MSA_S_CHUNK).max(1);
        let sn_tile = s_tile * n;
        Ok(Self {
            z_t_f32: ctx.alloc(nn * 128 * 4)?,
            z_norm_bf16: ctx.alloc(nn * 128 * 2)?,
            z_norm_f32: ctx.alloc(nn * 128 * 4)?,
            pg_516_bf16: ctx.alloc(nn * 1024 * 2)?,
            pg_1024_f32: ctx.alloc(nn * 1024 * 4)?,
            tri_a_f32: ctx.alloc(128 * nnp * 4)?,
            tri_b_f32: ctx.alloc(128 * nnp * 4)?,
            tri_c_f32: ctx.alloc(128 * nnp * 4)?,
            z_tmp1_bf16: ctx.alloc(nnp * 512 * 2)?,
            z_tmp2_bf16: ctx.alloc(nn * 128 * 2)?,
            z_tmp1_f32: ctx.alloc(nn * 512 * 4)?,
            z_tmp2_f32: ctx.alloc(nn * 128 * 4)?,
            s_norm_f32: ctx.alloc(n * 384 * 4)?,
            s_qkvg_f32: ctx.alloc(n * 1536 * 4)?,
            s_bias_f32: ctx.alloc(nn * 16 * 4)?,
            s_tmp1_f32: ctx.alloc(n * 3072 * 4)?,
            s_tmp2_f32: ctx.alloc(n * 1536 * 4)?,
            m_cur_bf16: ctx.alloc(sn * 64 * 2)?,
            m_norm_bf16: ctx.alloc(sn_tile * 64 * 2)?,
            m_vg_bf16: ctx.alloc(sn_tile * 512 * 2)?,
            m_vperm_bf16: ctx.alloc(sn_tile * 256 * 2)?,
            m_operm_bf16: ctx.alloc(sn_tile * 256 * 2)?,
            pwa_b_bf16: ctx.alloc(nn * 8 * 2)?,
            pwa_w_bf16: ctx.alloc(8 * nn * 2)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct AffinityOutput {
    pub head1: f32,
    pub head2: f32,
    pub affinity_pred_value: f32,
    pub ranking_score: f32,
    pub prob1: f32,
    pub prob2: f32,
    pub prob_mean: f32,
    pub init_s: f64,
    pub forward_s: f64,
    pub total_s: f64,
    pub engine_peak_vram_mib: f64,
    pub weights_vram_mib: f64,
}

#[derive(Default)]
pub struct DebugCheckpoints {
    pub s_inputs: Vec<f32>,
    pub s_inputs_aff: Vec<f32>,
    pub s_init: Vec<f32>,
    pub z_init: Vec<f32>,
    pub z_after_msa0: Vec<f32>,
    pub s_after_pf0_layer0: Vec<f32>,
    pub z_after_pf0_layer0: Vec<f32>,
}

impl Boltz2GpuEngine {
    pub fn load(ptx_source: &str, store: &KaffStore) -> Result<Self, String> {
        Self::load_for_mode(ptx_source, store, true, false)
    }

    pub fn load_for_mode(
        ptx_source: &str,
        store: &KaffStore,
        load_affinity: bool,
        load_diffusion: bool,
    ) -> Result<Self, String> {
        let ctx = CudaContext::new(ptx_source, KERNEL_NAMES)?;
        let init_cpu = InitCpuWeights::load(store)?;

        let embed_atom_w = store.upload_f32(&ctx, "input_embedder.atom_encoder.embed_atom_features.weight")?;
        let embed_atom_b = store.upload_f32(&ctx, "input_embedder.atom_encoder.embed_atom_features.bias")?;
        let atom_layers = [
            load_atom_diff_layer(&ctx, store, 0)?,
            load_atom_diff_layer(&ctx, store, 1)?,
            load_atom_diff_layer(&ctx, store, 2)?,
        ];
        let atom_to_token_w = store.upload_bf16(
            &ctx,
            "input_embedder.atom_attention_encoder.atom_to_token_trans.0.weight",
        )?;

        let s_init_w = store.upload_bf16(&ctx, "s_init.weight")?;
        let z_init1_w = store.upload_bf16(&ctx, "z_init_1.weight")?;
        let z_init2_w = store.upload_bf16(&ctx, "z_init_2.weight")?;
        let s_norm_w = store.upload_f32(&ctx, "s_norm.weight")?;
        let s_norm_b = store.upload_f32(&ctx, "s_norm.bias")?;
        let z_norm_w = store.upload_f32(&ctx, "z_norm.weight")?;
        let z_norm_b = store.upload_f32(&ctx, "z_norm.bias")?;
        let s_recycle_w = store.upload_bf16(&ctx, "s_recycle.weight")?;
        let z_recycle_w = store.upload_bf16(&ctx, "z_recycle.weight")?;

        let msa_s_proj_w = store.upload_bf16(&ctx, "msa_module.s_proj.weight")?;
        let msa_proj_w_f32 = store.upload_f32(&ctx, "msa_module.msa_proj.weight")?;
        let mut msa_layers = Vec::with_capacity(4);
        for i in 0..4 {
            let pfx = format!("msa_module.layers.{i}");
            msa_layers.push(MsaLayerWeights {
                pwa_norm_m_w: store.upload_f32(&ctx, &format!("{pfx}.pair_weighted_averaging.norm_m.weight"))?,
                pwa_norm_m_b: store.upload_f32(&ctx, &format!("{pfx}.pair_weighted_averaging.norm_m.bias"))?,
                pwa_norm_z_w: store.upload_f32(&ctx, &format!("{pfx}.pair_weighted_averaging.norm_z.weight"))?,
                pwa_norm_z_b: store.upload_f32(&ctx, &format!("{pfx}.pair_weighted_averaging.norm_z.bias"))?,
                pwa_vg_w: store.upload_fused_bf16(
                    &ctx,
                    &[
                        &format!("{pfx}.pair_weighted_averaging.proj_m.weight"),
                        &format!("{pfx}.pair_weighted_averaging.proj_g.weight"),
                    ],
                )?,
                pwa_z_w: store.upload_bf16(&ctx, &format!("{pfx}.pair_weighted_averaging.proj_z.weight"))?,
                pwa_o_w: store.upload_bf16(&ctx, &format!("{pfx}.pair_weighted_averaging.proj_o.weight"))?,
                msa_transition: load_transition(&ctx, store, &format!("{pfx}.msa_transition"), 64, 256, true)?,
                opm_norm_w: store.upload_f32(&ctx, &format!("{pfx}.outer_product_mean.norm.weight"))?,
                opm_norm_b: store.upload_f32(&ctx, &format!("{pfx}.outer_product_mean.norm.bias"))?,
                opm_ab_w: store.upload_fused_bf16(
                    &ctx,
                    &[
                        &format!("{pfx}.outer_product_mean.proj_a.weight"),
                        &format!("{pfx}.outer_product_mean.proj_b.weight"),
                    ],
                )?,
                opm_o_w: store.upload_bf16(&ctx, &format!("{pfx}.outer_product_mean.proj_o.weight"))?,
                opm_o_b: store.upload_f32(&ctx, &format!("{pfx}.outer_product_mean.proj_o.bias"))?,
                pairformer: load_pairformer_noseq(&ctx, store, &format!("{pfx}.pairformer_layer"), true)?,
            });
        }

        let mut pairformer_layers = Vec::with_capacity(64);
        for i in 0..64 {
            let pfx = format!("pairformer_module.layers.{i}");
            pairformer_layers.push(PairformerLayerWeights {
                pairwise: load_pairformer_noseq(&ctx, store, &pfx, true)?,
                seq_attn: SeqAttnWeights {
                    pre_norm_w: store.upload_f32(&ctx, &format!("{pfx}.pre_norm_s.weight"))?,
                    pre_norm_b: store.upload_f32(&ctx, &format!("{pfx}.pre_norm_s.bias"))?,
                    qkvg_w: store.upload_fused_f32(
                        &ctx,
                        &[
                            &format!("{pfx}.attention.proj_q.weight"),
                            &format!("{pfx}.attention.proj_k.weight"),
                            &format!("{pfx}.attention.proj_v.weight"),
                            &format!("{pfx}.attention.proj_g.weight"),
                        ],
                    )?,
                    q_b: store.upload_f32(&ctx, &format!("{pfx}.attention.proj_q.bias"))?,
                    proj_z_ln_w: store.upload_f32(&ctx, &format!("{pfx}.attention.proj_z.0.weight"))?,
                    proj_z_ln_b: store.upload_f32(&ctx, &format!("{pfx}.attention.proj_z.0.bias"))?,
                    proj_z_w: store.upload_f32(&ctx, &format!("{pfx}.attention.proj_z.1.weight"))?,
                    o_w: store.upload_f32(&ctx, &format!("{pfx}.attention.proj_o.weight"))?,
                },
                // Sequence transition runs inside autocast(enabled=False) -> FP32!
                transition_s: load_transition(&ctx, store, &format!("{pfx}.transition_s"), 384, 1536, false)?,
            });
        }

        let (aff1, aff2) = if load_affinity {
            (
                Some(load_affinity_module(&ctx, store, "affinity_module1", 8)?),
                Some(load_affinity_module(&ctx, store, "affinity_module2", 4)?),
            )
        } else {
            (None, None)
        };
        let diff = if load_diffusion {
            Some(super::diffusion::DiffusionGpuWeights::load(&ctx, store)?)
        } else {
            None
        };
        ctx.synchronize()?;
        let weights_vram_bytes = ctx.current_allocated_bytes();

        Ok(Self {
            ctx,
            init_cpu,
            embed_atom_w,
            embed_atom_b,
            atom_layers,
            atom_to_token_w,
            s_init_w,
            z_init1_w,
            z_init2_w,
            s_norm_w,
            s_norm_b,
            z_norm_w,
            z_norm_b,
            s_recycle_w,
            z_recycle_w,
            msa_s_proj_w,
            msa_proj_w_f32,
            msa_layers,
            pairformer_layers,
            aff1,
            aff2,
            diff,
            weights_vram_bytes,
        })
    }

    // -----------------------------------------------------------------------
    // Kernel Launch Helpers
    // -----------------------------------------------------------------------

    pub(crate) fn ln_f32_to_f32(
        &self,
        x: CUdeviceptr,
        gamma: CUdeviceptr,
        beta: CUdeviceptr,
        y: CUdeviceptr,
        rows: usize,
        d: usize,
    ) -> Result<(), String> {
        let mut r = rows as c_int;
        let mut dim = d as c_int;
        let mut eps = 1e-5f32;
        let mut xp = x;
        let mut gp = gamma;
        let mut bp = beta;
        let mut yp = y;
        let mut args: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("layernorm_f32_to_f32", (((rows + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &mut args) }
    }

    fn ln_f32_to_bf16(
        &self,
        x: CUdeviceptr,
        gamma: CUdeviceptr,
        beta: CUdeviceptr,
        y: CUdeviceptr,
        rows: usize,
        d: usize,
    ) -> Result<(), String> {
        let mut r = rows as c_int;
        let mut dim = d as c_int;
        let mut eps = 1e-5f32;
        let mut xp = x;
        let mut gp = gamma;
        let mut bp = beta;
        let mut yp = y;
        let mut args: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("layernorm_f32_to_bf16", (((rows + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &mut args) }
    }

    fn ln_bf16_to_bf16(
        &self,
        x: CUdeviceptr,
        gamma: CUdeviceptr,
        beta: CUdeviceptr,
        y: CUdeviceptr,
        rows: usize,
        d: usize,
    ) -> Result<(), String> {
        let mut r = rows as c_int;
        let mut dim = d as c_int;
        let mut eps = 1e-5f32;
        let mut xp = x;
        let mut gp = gamma;
        let mut bp = beta;
        let mut yp = y;
        let mut args: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("layernorm_bf16_to_bf16", (((rows + 3) / 4) as u32, 1, 1), (128, 1, 1), 0, &mut args) }
    }

    pub(crate) fn launch_elem2(&self, kname: &str, mut a: CUdeviceptr, mut b: CUdeviceptr, n: usize) -> Result<(), String> {
        let mut nl = n as i64;
        let grid = ((n + 255) / 256) as u32;
        let mut args: [*mut c_void; 3] = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut nl as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(kname, (grid, 1, 1), (256, 1, 1), 0, &mut args) }
    }

    pub(crate) fn launch_bias(&self, kname: &str, mut x: CUdeviceptr, mut b: CUdeviceptr, rows: usize, d: usize) -> Result<(), String> {
        let mut r = rows as c_int;
        let mut dim = d as c_int;
        let grid = ((rows * d + 255) / 256) as u32;
        let mut args: [*mut c_void; 4] = [
            &mut x as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut dim as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(kname, (grid, 1, 1), (256, 1, 1), 0, &mut args) }
    }

    // -----------------------------------------------------------------------
    // Building-Block Sub-Modules (BF16 Trunk & FP32 Affinity)
    // -----------------------------------------------------------------------

    fn run_transition_bf16_add_f32(
        &self,
        w: &TransitionWeights,
        x_f32: CUdeviceptr,
        norm_bf16: CUdeviceptr,
        fc12_bf16: CUdeviceptr,
        mid_bf16: CUdeviceptr,
        rows: usize,
    ) -> Result<(), String> {
        self.ln_f32_to_bf16(x_f32, w.norm_w.ptr, w.norm_b.ptr, norm_bf16, rows, w.dim)?;
        self.ctx.linear_bf16(norm_bf16, w.fc12_w.ptr, fc12_bf16, rows, w.dim, 2 * w.hidden, 0.0)?;
        let mut p_in = fc12_bf16;
        let mut p_out = mid_bf16;
        let mut r = rows as c_int;
        let mut h = w.hidden as c_int;
        let grid = ((rows * w.hidden + 255) / 256) as u32;
        let mut args: [*mut c_void; 4] = [
            &mut p_in as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("transition_silu_mul_bf16", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        // Project fc3 directly into FP32 residual x_f32 with beta = 1.0!! (Saves an entire kernel + buffer!)
        self.ctx.linear_bf16_to_f32(mid_bf16, w.fc3_w.ptr, x_f32, rows, w.hidden, w.dim, 1.0)
    }

    fn run_transition_bf16_add_bf16(
        &self,
        w: &TransitionWeights,
        x_bf16: CUdeviceptr,
        norm_bf16: CUdeviceptr,
        fc12_bf16: CUdeviceptr,
        mid_bf16: CUdeviceptr,
        rows: usize,
    ) -> Result<(), String> {
        self.ln_bf16_to_bf16(x_bf16, w.norm_w.ptr, w.norm_b.ptr, norm_bf16, rows, w.dim)?;
        self.ctx.linear_bf16(norm_bf16, w.fc12_w.ptr, fc12_bf16, rows, w.dim, 2 * w.hidden, 0.0)?;
        let mut p_in = fc12_bf16;
        let mut p_out = mid_bf16;
        let mut r = rows as c_int;
        let mut h = w.hidden as c_int;
        let grid = ((rows * w.hidden + 255) / 256) as u32;
        let mut args: [*mut c_void; 4] = [
            &mut p_in as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("transition_silu_mul_bf16", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        self.ctx.linear_bf16(mid_bf16, w.fc3_w.ptr, x_bf16, rows, w.hidden, w.dim, 1.0)
    }

    pub(crate) fn run_transition_f32_add_f32(
        &self,
        w: &TransitionWeights,
        x_f32: CUdeviceptr,
        norm_f32: CUdeviceptr,
        fc12_f32: CUdeviceptr,
        mid_f32: CUdeviceptr,
        rows: usize,
    ) -> Result<(), String> {
        self.ln_f32_to_f32(x_f32, w.norm_w.ptr, w.norm_b.ptr, norm_f32, rows, w.dim)?;
        self.ctx.linear_f32(norm_f32, w.fc12_w.ptr, fc12_f32, rows, w.dim, 2 * w.hidden, 0.0)?;
        let mut p_in = fc12_f32;
        let mut p_out = mid_f32;
        let mut r = rows as c_int;
        let mut h = w.hidden as c_int;
        let grid = ((rows * w.hidden + 255) / 256) as u32;
        let mut args: [*mut c_void; 4] = [
            &mut p_in as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("transition_silu_mul_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        self.ctx.linear_f32(mid_f32, w.fc3_w.ptr, x_f32, rows, w.hidden, w.dim, 1.0)
    }

    fn run_trimul_bf16(
        &self,
        w: &TriMulWeights,
        z_f32: CUdeviceptr,
        pair_mask_f32: CUdeviceptr,
        sc: &Scratch,
        n: usize,
        outgoing: bool,
    ) -> Result<(), String> {
        let nn = n * n;
        let np = (n + 7) & !7;
        let nnp = np * np;
        self.ln_f32_to_bf16(z_f32, w.norm_in_w.ptr, w.norm_in_b.ptr, sc.z_norm_bf16.ptr, nn, 128)?;
        self.ctx.linear_bf16(sc.z_norm_bf16.ptr, w.pg_in_w.ptr, sc.pg_516_bf16.ptr, nn, 128, 512, 0.0)?;

        let mut pg = sc.pg_516_bf16.ptr;
        let mut pm = pair_mask_f32;
        let mut pa = sc.tri_a_f32.ptr; // [128, np, np] BF16
        let mut pb = sc.tri_b_f32.ptr; // [128, np, np] BF16
        let mut ni = n as c_int;
        let mut npi = np as c_int;
        let mut di = 128 as c_int;
        let mut out_flag = if outgoing { 1 as c_int } else { 0 as c_int };
        let grid_pad = ((nnp * 128 + 255) / 256) as u32;
        let mut args: [*mut c_void; 8] = [
            &mut pg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut npi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut out_flag as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("trimul_split_bf16", (grid_pad, 1, 1), (256, 1, 1), 0, &mut args)?; }

        // BF16 Tensor Core contraction -> FP32 output!
        self.ctx.batched_matmul_nt_bf16_to_f32(sc.tri_a_f32.ptr, sc.tri_b_f32.ptr, sc.tri_c_f32.ptr, np, np, np, 128)?;

        // Fused transpose C[128, np*np] -> [N*N, 128] + norm_out LayerNorm
        let mut pc = sc.tri_c_f32.ptr;
        let mut gw = w.norm_out_w.ptr;
        let mut gb = w.norm_out_b.ptr;
        let mut pout_ln = sc.z_tmp1_bf16.ptr;
        let mut eps = 1e-5f32;
        let ln_grid = ((nn + 3) / 4) as u32;
        let mut ln_args: [*mut c_void; 8] = [
            &mut pc as *mut _ as *mut c_void,
            &mut gw as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut pout_ln as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut npi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("trimul_transpose_layernorm_padded_to_bf16", (ln_grid, 1, 1), (128, 1, 1), 0, &mut ln_args)?; }

        self.ctx.linear_bf16(sc.z_tmp1_bf16.ptr, w.p_out_w.ptr, sc.z_tmp2_bf16.ptr, nn, 128, 128, 0.0)?;
        self.ctx.linear_bf16(sc.z_norm_bf16.ptr, w.g_out_w.ptr, sc.z_tmp1_bf16.ptr, nn, 128, 128, 0.0)?;

        let grid = ((nn * 128 + 255) / 256) as u32;
        let mut pz = z_f32;
        let mut pg_out = sc.z_tmp1_bf16.ptr;
        let mut pv_out = sc.z_tmp2_bf16.ptr;
        let mut total = (nn * 128) as i64;
        let mut res_args: [*mut c_void; 4] = [
            &mut pz as *mut _ as *mut c_void,
            &mut pg_out as *mut _ as *mut c_void,
            &mut pv_out as *mut _ as *mut c_void,
            &mut total as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("gated_residual_add_f32_from_bf16", (grid, 1, 1), (256, 1, 1), 0, &mut res_args) }
    }

    fn run_trimul_f32(
        &self,
        w: &TriMulWeights,
        z_f32: CUdeviceptr,
        pair_mask_f32: CUdeviceptr,
        sc: &Scratch,
        n: usize,
        outgoing: bool,
    ) -> Result<(), String> {
        let nn = n * n;
        self.ln_f32_to_f32(z_f32, w.norm_in_w.ptr, w.norm_in_b.ptr, sc.z_norm_f32.ptr, nn, 128)?;
        self.ctx.linear_f32(sc.z_norm_f32.ptr, w.pg_in_w.ptr, sc.pg_1024_f32.ptr, nn, 128, 512, 0.0)?;

        let mut pg = sc.pg_1024_f32.ptr;
        let mut pm = pair_mask_f32;
        let mut pa = sc.tri_a_f32.ptr;
        let mut pb = sc.tri_b_f32.ptr;
        let mut ni = n as c_int;
        let mut di = 128 as c_int;
        let mut out_flag = if outgoing { 1 as c_int } else { 0 as c_int };
        let grid = ((nn * 128 + 255) / 256) as u32;
        let mut args: [*mut c_void; 7] = [
            &mut pg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut out_flag as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("trimul_split_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }

        self.ctx.batched_matmul_nt_f32(sc.tri_a_f32.ptr, sc.tri_b_f32.ptr, sc.tri_c_f32.ptr, n, 128)?;

        let mut pc = sc.tri_c_f32.ptr;
        let mut gw = w.norm_out_w.ptr;
        let mut gb = w.norm_out_b.ptr;
        let mut pout_ln = sc.z_tmp1_f32.ptr;
        let mut nni = nn as c_int;
        let mut eps = 1e-5f32;
        let ln_grid = ((nn + 3) / 4) as u32;
        let mut ln_args: [*mut c_void; 7] = [
            &mut pc as *mut _ as *mut c_void,
            &mut gw as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut pout_ln as *mut _ as *mut c_void,
            &mut nni as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("trimul_transpose_layernorm_to_f32", (ln_grid, 1, 1), (128, 1, 1), 0, &mut ln_args)?; }

        self.ctx.linear_f32(sc.z_tmp1_f32.ptr, w.p_out_w.ptr, sc.z_tmp2_f32.ptr, nn, 128, 128, 0.0)?;
        self.ctx.linear_f32(sc.z_norm_f32.ptr, w.g_out_w.ptr, sc.z_tmp1_f32.ptr, nn, 128, 128, 0.0)?;

        let mut pz = z_f32;
        let mut pg_out = sc.z_tmp1_f32.ptr;
        let mut pv_out = sc.z_tmp2_f32.ptr;
        let mut total = (nn * 128) as i64;
        let mut res_args: [*mut c_void; 4] = [
            &mut pz as *mut _ as *mut c_void,
            &mut pg_out as *mut _ as *mut c_void,
            &mut pv_out as *mut _ as *mut c_void,
            &mut total as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("gated_residual_add_f32", (grid, 1, 1), (256, 1, 1), 0, &mut res_args) }
    }

    fn run_triattn_bf16(
        &self,
        w: &TriAttnWeights,
        z_f32: CUdeviceptr,
        pair_mask_f32: CUdeviceptr,
        sc: &Scratch,
        n: usize,
        starting: bool,
    ) -> Result<(), String> {
        let nn = n * n;
        let np = (n + 7) & !7;
        let grid_elem = ((nn * 128 + 255) / 256) as u32;
        if starting {
            self.ln_f32_to_bf16(z_f32, w.ln_w.ptr, w.ln_b.ptr, sc.z_norm_bf16.ptr, nn, 128)?;
        } else {
            let mut ni = n as c_int;
            let mut di = 128 as c_int;
            let mut eps = 1e-5f32;
            let mut xp = z_f32;
            let mut gp = w.ln_w.ptr;
            let mut bp = w.ln_b.ptr;
            let mut yp = sc.z_norm_bf16.ptr;
            let mut args: [*mut c_void; 7] = [
                &mut xp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch(
                    "layernorm_transpose_f32_to_bf16",
                    (((nn + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        self.ctx.linear_bf16(sc.z_norm_bf16.ptr, w.qkvgb_w.ptr, sc.pg_516_bf16.ptr, nn, 128, 516, 0.0)?;

        // Sub-allocate Q_pack, K_pack, V_pack ([4*N, np, 32] BF16 each) + TB_pack ([4, N, N] BF16) inside sc.z_tmp1_bf16!
        let qkv_bytes = (4 * n * np * 32 * 2) as u64;
        let q_pack = sc.z_tmp1_bf16.ptr;
        let k_pack = q_pack + qkv_bytes;
        let v_pack = k_pack + qkv_bytes;
        let tb_pack = v_pack + qkv_bytes;
        let o_pack_all = sc.tri_b_f32.ptr; // [4*N, np, 32] BF16

        {
            let mut pqkv = sc.pg_516_bf16.ptr;
            let mut pq = q_pack;
            let mut pk = k_pack;
            let mut pv = v_pack;
            let mut ptb = tb_pack;
            let mut ni = n as c_int;
            let mut npi = np as c_int;
            let pack_elems = (n * np * 128).max(4 * nn);
            let grid_pack = ((pack_elems + 255) / 256) as u32;
            let mut p_args: [*mut c_void; 7] = [
                &mut pqkv as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut ptb as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut npi as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("triattn_pack_qkv_bf16", (grid_pack, 1, 1), (256, 1, 1), 0, &mut p_args)?; }
        }

        // Unchunked (for N <= ~496) or large-chunked in-place BF16 Tensor-Core Batched Attention!
        // Uses sc.pg_1024_f32 (4096 * N^2 bytes) to hold S/P_bf16 [4*cur_i, np, np] (8 * cur_i * np^2 bytes).
        let max_i_step = (sc.pg_1024_f32.bytes / (8 * np * np)).max(1).min(n);
        for i0 in (0..n).step_by(max_i_step) {
            let cur_i = (n - i0).min(max_i_step);
            let batch = 4 * cur_i;
            let off_bytes = ((i0 * 4) * np * 32 * 2) as u64;
            let q_chunk = q_pack + off_bytes;
            let k_chunk = k_pack + off_bytes;
            let v_chunk = v_pack + off_bytes;
            let o_chunk = o_pack_all + off_bytes;

            // S_bf16[batch, np, np] = Q_chunk @ K_chunk^T
            self.ctx.batched_matmul_nt_bf16(
                q_chunk,
                k_chunk,
                sc.pg_1024_f32.ptr,
                np,
                np,
                32,
                batch,
            )?;

            // In-place P_bf16[batch, np, np] = softmax(S_bf16 + TB + mask_bias)
            {
                let mut psp = sc.pg_1024_f32.ptr;
                let mut ptb = tb_pack;
                let mut pm = pair_mask_f32;
                let mut ni = n as c_int;
                let mut npi = np as c_int;
                let mut i0i = i0 as c_int;
                let mut bi = batch as c_int;
                let mut sm_args: [*mut c_void; 7] = [
                    &mut psp as *mut _ as *mut c_void,
                    &mut ptb as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                    &mut npi as *mut _ as *mut c_void,
                    &mut i0i as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(
                        "triattn_softmax_inplace_bf16",
                        (((np + 3) / 4) as u32, batch as u32, 1),
                        (128, 1, 1),
                        0,
                        &mut sm_args,
                    )?;
                }
            }

            // O_chunk[batch, np, 32] = P_bf16 @ V_chunk
            self.ctx.batched_matmul_nn_bf16(
                sc.pg_1024_f32.ptr,
                v_chunk,
                o_chunk,
                np,
                np,
                32,
                batch,
            )?;
        }

        // Unpermute O_pack_all & multiply by sigmoid(G) -> sc.z_tmp1_bf16 [N*N, 128]
        {
            let mut po = o_pack_all;
            let mut pqkv = sc.pg_516_bf16.ptr;
            let mut pout = sc.z_tmp1_bf16.ptr;
            let mut ni = n as c_int;
            let mut npi = np as c_int;
            let mut u_args: [*mut c_void; 5] = [
                &mut po as *mut _ as *mut c_void,
                &mut pqkv as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut npi as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("triattn_unpermute_gate_bf16", (grid_elem, 1, 1), (256, 1, 1), 0, &mut u_args)?; }
        }

        if starting {
            self.ctx.linear_bf16_to_f32(sc.z_tmp1_bf16.ptr, w.o_w.ptr, z_f32, nn, 128, 128, 1.0)
        } else {
            self.ctx.linear_bf16(sc.z_tmp1_bf16.ptr, w.o_w.ptr, sc.z_tmp2_bf16.ptr, nn, 128, 128, 0.0)?;
            let mut pz = z_f32;
            let mut pst = sc.z_tmp2_bf16.ptr;
            let mut ni = n as c_int;
            let mut di = 128 as c_int;
            let mut ta_args: [*mut c_void; 4] = [
                &mut pz as *mut _ as *mut c_void,
                &mut pst as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("transpose_add_2d_vec_f32_from_bf16", (grid_elem, 1, 1), (256, 1, 1), 0, &mut ta_args) }
        }
    }

    fn run_triattn_f32(
        &self,
        w: &TriAttnWeights,
        z_f32: CUdeviceptr,
        pair_mask_f32: CUdeviceptr,
        sc: &Scratch,
        n: usize,
        starting: bool,
    ) -> Result<(), String> {
        let nn = n * n;
        let grid_elem = ((nn * 128 + 255) / 256) as u32;
        let src_z = if starting {
            z_f32
        } else {
            let mut ps = z_f32;
            let mut pd = sc.z_t_f32.ptr;
            let mut ni = n as c_int;
            let mut di = 128 as c_int;
            let mut t_args: [*mut c_void; 4] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("transpose_2d_vec_f32", (grid_elem, 1, 1), (256, 1, 1), 0, &mut t_args)?; }
            sc.z_t_f32.ptr
        };

        self.ln_f32_to_f32(src_z, w.ln_w.ptr, w.ln_b.ptr, sc.z_norm_f32.ptr, nn, 128)?;
        self.ctx.linear_f32(sc.z_norm_f32.ptr, w.qkvgb_w.ptr, sc.pg_1024_f32.ptr, nn, 128, 516, 0.0)?;

        let mut pq = sc.pg_1024_f32.ptr;
        let mut pm = pair_mask_f32;
        let mut po = sc.z_tmp1_f32.ptr;
        let mut ni = n as c_int;
        let mut f_args: [*mut c_void; 4] = [
            &mut pq as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx.launch(
                "flash_tri_attn_f32",
                (n as u32, 4, ((n + 7) / 8) as u32),
                (256, 1, 1),
                0,
                &mut f_args,
            )?;
        }

        if starting {
            self.ctx.linear_f32(sc.z_tmp1_f32.ptr, w.o_w.ptr, z_f32, nn, 128, 128, 1.0)
        } else {
            self.ctx.linear_f32(sc.z_tmp1_f32.ptr, w.o_w.ptr, sc.z_tmp2_f32.ptr, nn, 128, 128, 0.0)?;
            let mut pz = z_f32;
            let mut pst = sc.z_tmp2_f32.ptr;
            let mut di = 128 as c_int;
            let mut ta_args: [*mut c_void; 4] = [
                &mut pz as *mut _ as *mut c_void,
                &mut pst as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("transpose_add_2d_vec_f32", (grid_elem, 1, 1), (256, 1, 1), 0, &mut ta_args) }
        }
    }

    fn run_pairformer_noseq_bf16(
        &self,
        w: &PairformerNoSeqWeights,
        z_f32: CUdeviceptr,
        pair_mask_f32: CUdeviceptr,
        sc: &Scratch,
        n: usize,
    ) -> Result<(), String> {
        let pd = PROF_DETAIL.load(Ordering::Relaxed);
        let t0 = Instant::now();
        self.run_trimul_bf16(&w.tri_mul_out, z_f32, pair_mask_f32, sc, n, true)?;
        self.run_trimul_bf16(&w.tri_mul_in, z_f32, pair_mask_f32, sc, n, false)?;
        if pd {
            self.ctx.synchronize()?;
            PROF_TRIMUL_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let t1 = Instant::now();
        self.run_triattn_bf16(&w.tri_att_start, z_f32, pair_mask_f32, sc, n, true)?;
        self.run_triattn_bf16(&w.tri_att_end, z_f32, pair_mask_f32, sc, n, false)?;
        if pd {
            self.ctx.synchronize()?;
            PROF_TRIATTN_US.fetch_add(t1.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let t2 = Instant::now();
        self.run_transition_bf16_add_f32(
            &w.transition_z,
            z_f32,
            sc.z_norm_bf16.ptr,
            sc.pg_516_bf16.ptr,
            sc.z_tmp1_bf16.ptr,
            n * n,
        )?;
        if pd {
            self.ctx.synchronize()?;
            PROF_TRANSZ_US.fetch_add(t2.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    fn run_pairformer_noseq_f32(
        &self,
        w: &PairformerNoSeqWeights,
        z_f32: CUdeviceptr,
        pair_mask_f32: CUdeviceptr,
        sc: &Scratch,
        n: usize,
    ) -> Result<(), String> {
        self.run_trimul_f32(&w.tri_mul_out, z_f32, pair_mask_f32, sc, n, true)?;
        self.run_trimul_f32(&w.tri_mul_in, z_f32, pair_mask_f32, sc, n, false)?;
        self.run_triattn_f32(&w.tri_att_start, z_f32, pair_mask_f32, sc, n, true)?;
        self.run_triattn_f32(&w.tri_att_end, z_f32, pair_mask_f32, sc, n, false)?;
        self.run_transition_f32_add_f32(
            &w.transition_z,
            z_f32,
            sc.z_norm_f32.ptr,
            sc.pg_1024_f32.ptr,
            sc.z_tmp1_f32.ptr,
            n * n,
        )
    }

    fn run_pairformer_layer(
        &self,
        w: &PairformerLayerWeights,
        s_f32: CUdeviceptr,
        z_f32: CUdeviceptr,
        token_mask_f32: CUdeviceptr,
        pair_mask_f32: CUdeviceptr,
        sc: &Scratch,
        n: usize,
    ) -> Result<(), String> {
        let nn = n * n;
        self.run_pairformer_noseq_bf16(&w.pairwise, z_f32, pair_mask_f32, sc, n)?;

        // Sequence stack runs in FP32 (`with torch.autocast("cuda", enabled=False)`)!
        self.ln_f32_to_f32(s_f32, w.seq_attn.pre_norm_w.ptr, w.seq_attn.pre_norm_b.ptr, sc.s_norm_f32.ptr, n, 384)?;
        let bytes_n384 = (n * 384 * 4) as u64;
        let w_stride = (384 * 384 * 4) as u64;
        let q_ptr = sc.s_qkvg_f32.ptr;
        let k_ptr = q_ptr + bytes_n384;
        let v_ptr = k_ptr + bytes_n384;
        let g_ptr = v_ptr + bytes_n384;
        self.ctx.linear_f32(sc.s_norm_f32.ptr, w.seq_attn.qkvg_w.ptr, q_ptr, n, 384, 384, 0.0)?;
        self.launch_bias("add_bias_f32", q_ptr, w.seq_attn.q_b.ptr, n, 384)?;
        self.ctx.linear_f32(sc.s_norm_f32.ptr, w.seq_attn.qkvg_w.ptr + w_stride, k_ptr, n, 384, 384, 0.0)?;
        self.ctx.linear_f32(sc.s_norm_f32.ptr, w.seq_attn.qkvg_w.ptr + 2 * w_stride, v_ptr, n, 384, 384, 0.0)?;
        self.ctx.linear_f32(sc.s_norm_f32.ptr, w.seq_attn.qkvg_w.ptr + 3 * w_stride, g_ptr, n, 384, 384, 0.0)?;

        // Pair bias: LayerNorm_128(z) -> Linear(128 -> 16) -> [N, N, 16]
        self.ln_f32_to_f32(z_f32, w.seq_attn.proj_z_ln_w.ptr, w.seq_attn.proj_z_ln_b.ptr, sc.z_norm_f32.ptr, nn, 128)?;
        self.ctx.linear_f32(sc.z_norm_f32.ptr, w.seq_attn.proj_z_w.ptr, sc.s_bias_f32.ptr, nn, 128, 16, 0.0)?;

        let mut pq = q_ptr;
        let mut pk = k_ptr;
        let mut pv = v_ptr;
        let mut pg = g_ptr;
        let mut pb = sc.s_bias_f32.ptr;
        let mut pm = token_mask_f32;
        let mut po = sc.s_tmp2_f32.ptr;
        let mut b_one = 1 as c_int;
        let mut ql = n as c_int;
        let mut kl = n as c_int;
        let mut nh = 16 as c_int;
        let mut hd = 24 as c_int;
        let mut scale = 1.0f32 / (24.0f32).sqrt();
        let mut inf_v = 1e6f32;
        let mut a_args: [*mut c_void; 14] = [
            &mut pq as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pg as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut b_one as *mut _ as *mut c_void,
            &mut ql as *mut _ as *mut c_void,
            &mut kl as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut inf_v as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx.launch(
                "attn_pair_bias_f32",
                (1, 16, ((n + 3) / 4) as u32),
                (128, 1, 1),
                0,
                &mut a_args,
            )?;
        }

        // proj_o directly adds into s_f32 (beta = 1.0)!
        self.ctx.linear_f32(sc.s_tmp2_f32.ptr, w.seq_attn.o_w.ptr, s_f32, n, 384, 384, 1.0)?;

        // transition_s in FP32
        let t_seq_res = self.run_transition_f32_add_f32(
            &w.transition_s,
            s_f32,
            sc.s_norm_f32.ptr,
            sc.s_tmp1_f32.ptr,
            sc.s_tmp2_f32.ptr,
            n,
        );
        if PROF_DETAIL.load(Ordering::Relaxed) {
            self.ctx.synchronize()?;
        }
        t_seq_res
    }

    fn run_msa_module(
        &self,
        z_f32: CUdeviceptr,
        m_init_bf16: CUdeviceptr,
        pair_mask_f32: CUdeviceptr,
        msa_mask_f32: CUdeviceptr,
        opm_num_mask_f32: CUdeviceptr,
        sc: &Scratch,
        s_rows: usize,
        n: usize,
    ) -> Result<(), String> {
        let sn = s_rows * n;
        let nn = n * n;
        // Reset m = m_init via ultra-fast device-to-device DMA (< 0.2 ms!)
        self.ctx.copy_dtod(sc.m_cur_bf16.ptr, m_init_bf16, sn * 64 * 2)?;

        for layer in &self.msa_layers {
            // Compute PairWeightedAveraging attention weights w[8, N, N] from z ONCE per layer
            self.ln_f32_to_bf16(
                z_f32,
                layer.pwa_norm_z_w.ptr,
                layer.pwa_norm_z_b.ptr,
                sc.z_norm_bf16.ptr,
                nn,
                128,
            )?;
            self.ctx.linear_bf16(sc.z_norm_bf16.ptr, layer.pwa_z_w.ptr, sc.pwa_b_bf16.ptr, nn, 128, 8, 0.0)?;
            {
                let mut pb = sc.pwa_b_bf16.ptr;
                let mut pm = pair_mask_f32;
                let mut pw = sc.pwa_w_bf16.ptr;
                let mut ni = n as c_int;
                let mut args: [*mut c_void; 4] = [
                    &mut pb as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("pwa_softmax_bf16", (n as u32, 8, 1), (32, 1, 1), 0, &mut args)?; }
            }

            // Tile MSA sequence dimension in chunks of MSA_S_CHUNK (2048) so S=8192/16384 stays < 2.8 GiB VRAM!
            let m_opm = n * 32;
            for s0 in (0..s_rows).step_by(MSA_S_CHUNK) {
                let s_chunk = (s_rows - s0).min(MSA_S_CHUNK);
                let sn_chunk = s_chunk * n;
                let m_chunk_ptr = sc.m_cur_bf16.ptr + (s0 * n * 64 * 2) as u64;
                let mask_chunk_ptr = msa_mask_f32 + (s0 * n * 4) as u64;

                // 1. PairWeightedAveraging on [s_chunk, N, 64]
                self.ln_bf16_to_bf16(
                    m_chunk_ptr,
                    layer.pwa_norm_m_w.ptr,
                    layer.pwa_norm_m_b.ptr,
                    sc.m_norm_bf16.ptr,
                    sn_chunk,
                    64,
                )?;
                self.ctx.linear_bf16(sc.m_norm_bf16.ptr, layer.pwa_vg_w.ptr, sc.m_vg_bf16.ptr, sn_chunk, 64, 512, 0.0)?;

                let grid_sn256 = ((sn_chunk * 256 + 255) / 256) as u32;
                {
                    let mut pvg = sc.m_vg_bf16.ptr;
                    let mut pvp = sc.m_vperm_bf16.ptr;
                    let mut si = s_chunk as c_int;
                    let mut ni = n as c_int;
                    let mut args: [*mut c_void; 4] = [
                        &mut pvg as *mut _ as *mut c_void,
                        &mut pvp as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch("pwa_permute_v_bf16", (grid_sn256, 1, 1), (256, 1, 1), 0, &mut args)?; }
                }

                self.ctx.batched_matmul_nn_bf16(
                    sc.pwa_w_bf16.ptr,
                    sc.m_vperm_bf16.ptr,
                    sc.m_operm_bf16.ptr,
                    n,
                    n,
                    s_chunk * 32,
                    8,
                )?;

                {
                    let mut pop = sc.m_operm_bf16.ptr;
                    let mut pvg = sc.m_vg_bf16.ptr;
                    let mut pgo = sc.m_vperm_bf16.ptr;
                    let mut si = s_chunk as c_int;
                    let mut ni = n as c_int;
                    let mut args: [*mut c_void; 5] = [
                        &mut pop as *mut _ as *mut c_void,
                        &mut pvg as *mut _ as *mut c_void,
                        &mut pgo as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch("pwa_unpermute_gate_bf16", (grid_sn256, 1, 1), (256, 1, 1), 0, &mut args)?; }
                }

                self.ctx.linear_bf16(sc.m_vperm_bf16.ptr, layer.pwa_o_w.ptr, m_chunk_ptr, sn_chunk, 256, 64, 1.0)?;

                // 2. MSA Transition [s_chunk*N, 64 -> 256 -> 64]
                self.run_transition_bf16_add_bf16(
                    &layer.msa_transition,
                    m_chunk_ptr,
                    sc.m_norm_bf16.ptr,
                    sc.m_vg_bf16.ptr,
                    sc.m_vperm_bf16.ptr,
                    sn_chunk,
                )?;

                // 3. OuterProductMean chunk accumulation into sc.pg_1024_f32 ([N*32, N*32] FP32)
                self.ln_bf16_to_bf16(
                    m_chunk_ptr,
                    layer.opm_norm_w.ptr,
                    layer.opm_norm_b.ptr,
                    sc.m_norm_bf16.ptr,
                    sn_chunk,
                    64,
                )?;
                self.ctx.linear_bf16(sc.m_norm_bf16.ptr, layer.opm_ab_w.ptr, sc.m_vg_bf16.ptr, sn_chunk, 64, 64, 0.0)?;
                {
                    let mut pab = sc.m_vg_bf16.ptr;
                    let mut pmm = mask_chunk_ptr;
                    let mut pa = sc.m_vperm_bf16.ptr; // [s_chunk, N*32] FP32
                    let mut pb = sc.m_operm_bf16.ptr; // [s_chunk, N*32] FP32
                    let mut si = s_chunk as c_int;
                    let mut ni = n as c_int;
                    let grid_sn32 = ((sn_chunk * 32 + 255) / 256) as u32;
                    let mut args: [*mut c_void; 6] = [
                        &mut pab as *mut _ as *mut c_void,
                        &mut pmm as *mut _ as *mut c_void,
                        &mut pa as *mut _ as *mut c_void,
                        &mut pb as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch("opm_split_mask_bf16_to_f32", (grid_sn32, 1, 1), (256, 1, 1), 0, &mut args)?; }
                }

                let beta = if s0 == 0 { 0.0 } else { 1.0 };
                self.ctx.matmul_tn_f32(
                    sc.m_vperm_bf16.ptr,
                    sc.m_operm_bf16.ptr,
                    sc.pg_1024_f32.ptr,
                    m_opm,
                    s_chunk,
                    m_opm,
                    beta,
                )?;
            }

            {
                let mut praw = sc.pg_1024_f32.ptr;
                let mut pnum = opm_num_mask_f32;
                let mut pflat = sc.pg_516_bf16.ptr;
                let mut ni = n as c_int;
                let grid_nn1024 = ((nn * 1024 + 255) / 256) as u32;
                let mut args: [*mut c_void; 4] = [
                    &mut praw as *mut _ as *mut c_void,
                    &mut pnum as *mut _ as *mut c_void,
                    &mut pflat as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("opm_reshape_norm_to_bf16", (grid_nn1024, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }

            // z += proj_o(opm_flat) + opm_o_b
            self.ctx.linear_bf16_to_f32(sc.pg_516_bf16.ptr, layer.opm_o_w.ptr, z_f32, nn, 1024, 128, 1.0)?;
            self.launch_bias("add_bias_f32", z_f32, layer.opm_o_b.ptr, nn, 128)?;

            // 4. PairformerNoSeqLayer on z
            self.run_pairformer_noseq_bf16(&layer.pairformer, z_f32, pair_mask_f32, sc, n)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Stage 1: AtomAttentionEncoder + InputEmbedder
    // -----------------------------------------------------------------------

    pub(crate) fn run_adaln_dim_gpu(
        &self,
        w: &AdaLnWeights,
        a_f32: CUdeviceptr,
        c_f32: CUdeviceptr,
        tmp_a_norm: CUdeviceptr,
        tmp_c_norm: CUdeviceptr,
        tmp_scale: CUdeviceptr,
        tmp_bias: CUdeviceptr,
        out_f32: CUdeviceptr,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        self.ln_f32_to_f32(a_f32, 0, 0, tmp_a_norm, rows, dim)?;
        self.ln_f32_to_f32(c_f32, w.s_norm_w.ptr, 0, tmp_c_norm, rows, dim)?;
        self.ctx.linear_f32(tmp_c_norm, w.s_scale_w.ptr, tmp_scale, rows, dim, dim, 0.0)?;
        self.launch_bias("add_bias_f32", tmp_scale, w.s_scale_b.ptr, rows, dim)?;
        self.ctx.linear_f32(tmp_c_norm, w.s_bias_w.ptr, tmp_bias, rows, dim, dim, 0.0)?;

        let mut pan = tmp_a_norm;
        let mut psc = tmp_scale;
        let mut pbi = tmp_bias;
        let mut po = out_f32;
        let mut total = (rows * dim) as i64;
        let grid = ((rows * dim + 255) / 256) as u32;
        let mut args: [*mut c_void; 5] = [
            &mut pan as *mut _ as *mut c_void,
            &mut psc as *mut _ as *mut c_void,
            &mut pbi as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut total as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch("adaln_modulate_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args) }
    }

    fn run_adaln_gpu(
        &self,
        w: &AdaLnWeights,
        a_f32: CUdeviceptr,
        c_f32: CUdeviceptr,
        tmp_a_norm: CUdeviceptr,
        tmp_c_norm: CUdeviceptr,
        tmp_scale: CUdeviceptr,
        tmp_bias: CUdeviceptr,
        out_f32: CUdeviceptr,
        rows: usize,
    ) -> Result<(), String> {
        self.run_adaln_dim_gpu(w, a_f32, c_f32, tmp_a_norm, tmp_c_norm, tmp_scale, tmp_bias, out_f32, rows, 128)
    }

    fn compute_atom_token_embedding(&self, case: &CaseInputs) -> Result<Vec<f32>, String> {
        let a = case.n_atoms;
        let n = case.n_tokens;
        let nw = a / 32;

        let atom_feats = case.build_atom_feats();
        let d_feats = self.ctx.upload_f32(&atom_feats)?;
        let d_c = self.ctx.alloc(a * 128 * 4)?;
        self.ctx.linear_f32(d_feats.ptr, self.embed_atom_w.ptr, d_c.ptr, a, 388, 128, 0.0)?;
        self.launch_bias("add_bias_f32", d_c.ptr, self.embed_atom_b.ptr, a, 128)?;

        let c_host = self.ctx.download_f32(d_c.ptr, a * 128)?;
        let biases_l = self.init_cpu.compute_atom_enc_biases(case, &c_host);

        let mask_f: Vec<f32> = case.atom_pad_mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        let key_mask_host = CaseInputs::single_to_keys_f32(&mask_f, a, 1);
        let d_key_mask = self.ctx.upload_f32(&key_mask_host)?;

        let d_q = self.ctx.upload_f32(&c_host)?;
        let t_an = self.ctx.alloc(a * 128 * 4)?;
        let t_cn = self.ctx.alloc(a * 128 * 4)?;
        let t_sc = self.ctx.alloc(a * 128 * 4)?;
        let t_bi = self.ctx.alloc(a * 128 * 4)?;
        let d_b = self.ctx.alloc(a * 128 * 4)?;
        let d_qq = self.ctx.alloc(a * 128 * 4)?;
        let d_kk = self.ctx.alloc(nw * 128 * 128 * 4)?;
        let d_vv = self.ctx.alloc(nw * 128 * 128 * 4)?;
        let d_gg = self.ctx.alloc(a * 128 * 4)?;
        let d_og = self.ctx.alloc(a * 128 * 4)?;
        let d_battn = self.ctx.alloc(a * 128 * 4)?;
        let d_swish = self.ctx.alloc(a * 512 * 4)?;
        let d_a2b = self.ctx.alloc(a * 256 * 4)?;
        let d_hmid = self.ctx.alloc(a * 256 * 4)?;

        for (l_idx, lw) in self.atom_layers.iter().enumerate() {
            self.run_adaln_gpu(&lw.adaln, d_q.ptr, d_c.ptr, t_an.ptr, t_cn.ptr, t_sc.ptr, t_bi.ptr, d_b.ptr, a)?;

            let b_host = self.ctx.download_f32(d_b.ptr, a * 128)?;
            let k_in_host = CaseInputs::single_to_keys_f32(&b_host, a, 128);
            let d_kin = self.ctx.upload_f32(&k_in_host)?;
            let d_pb = self.ctx.upload_f32(&biases_l[l_idx])?;

            self.ctx.linear_f32(d_b.ptr, lw.q_w.ptr, d_qq.ptr, a, 128, 128, 0.0)?;
            self.launch_bias("add_bias_f32", d_qq.ptr, lw.q_b.ptr, a, 128)?;
            self.ctx.linear_f32(d_kin.ptr, lw.k_w.ptr, d_kk.ptr, nw * 128, 128, 128, 0.0)?;
            self.ctx.linear_f32(d_kin.ptr, lw.v_w.ptr, d_vv.ptr, nw * 128, 128, 128, 0.0)?;
            self.ctx.linear_f32(d_b.ptr, lw.g_w.ptr, d_gg.ptr, a, 128, 128, 0.0)?;

            {
                let mut pq = d_qq.ptr;
                let mut pk = d_kk.ptr;
                let mut pv = d_vv.ptr;
                let mut pg = d_gg.ptr;
                let mut pb = d_pb.ptr;
                let mut pm = d_key_mask.ptr;
                let mut po = d_og.ptr;
                let mut bb = nw as c_int;
                let mut ql = 32 as c_int;
                let mut kl = 128 as c_int;
                let mut nh = 4 as c_int;
                let mut hd = 32 as c_int;
                let mut scale = 1.0f32 / (32.0f32).sqrt();
                let mut inf_v = 1e6f32;
                let mut args: [*mut c_void; 14] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut pg as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                    &mut ql as *mut _ as *mut c_void,
                    &mut kl as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut inf_v as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch("attn_pair_bias_f32", (nw as u32, 4, 8), (128, 1, 1), 0, &mut args)?;
                }
            }

            self.ctx.linear_f32(d_og.ptr, lw.o_w.ptr, d_battn.ptr, a, 128, 128, 0.0)?;
            self.ctx.linear_f32(d_c.ptr, lw.out_proj_w.ptr, t_sc.ptr, a, 128, 128, 0.0)?;
            self.launch_bias("add_bias_f32", t_sc.ptr, lw.out_proj_b.ptr, a, 128)?;

            let grid_a128 = ((a * 128 + 255) / 256) as u32;
            {
                let mut pq_dst = d_q.ptr;
                let mut pg_out = t_sc.ptr;
                let mut pv_out = d_battn.ptr;
                let mut total = (a * 128) as i64;
                let mut args: [*mut c_void; 4] = [
                    &mut pq_dst as *mut _ as *mut c_void,
                    &mut pg_out as *mut _ as *mut c_void,
                    &mut pv_out as *mut _ as *mut c_void,
                    &mut total as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("gated_residual_add_f32", (grid_a128, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }

            // ConditionedTransitionBlock
            self.run_adaln_gpu(&lw.tr_adaln, d_q.ptr, d_c.ptr, t_an.ptr, t_cn.ptr, t_sc.ptr, t_bi.ptr, d_b.ptr, a)?;
            self.ctx.linear_f32(d_b.ptr, lw.tr_swish_w.ptr, d_swish.ptr, a, 128, 512, 0.0)?;
            self.ctx.linear_f32(d_b.ptr, lw.tr_a2b_w.ptr, d_a2b.ptr, a, 128, 256, 0.0)?;
            {
                let mut psw = d_swish.ptr;
                let mut pab = d_a2b.ptr;
                let mut phm = d_hmid.ptr;
                let mut rows = a as c_int;
                let mut hh = 256 as c_int;
                let grid_a256 = ((a * 256 + 255) / 256) as u32;
                let mut args: [*mut c_void; 5] = [
                    &mut psw as *mut _ as *mut c_void,
                    &mut pab as *mut _ as *mut c_void,
                    &mut phm as *mut _ as *mut c_void,
                    &mut rows as *mut _ as *mut c_void,
                    &mut hh as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("cond_swiglu_mul_f32", (grid_a256, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }
            self.ctx.linear_f32(d_hmid.ptr, lw.tr_b2a_w.ptr, d_battn.ptr, a, 256, 128, 0.0)?;
            self.ctx.linear_f32(d_c.ptr, lw.tr_out_proj_w.ptr, t_sc.ptr, a, 128, 128, 0.0)?;
            self.launch_bias("add_bias_f32", t_sc.ptr, lw.tr_out_proj_b.ptr, a, 128)?;
            {
                let mut pq_dst = d_q.ptr;
                let mut pg_out = t_sc.ptr;
                let mut pv_out = d_battn.ptr;
                let mut total = (a * 128) as i64;
                let mut args: [*mut c_void; 4] = [
                    &mut pq_dst as *mut _ as *mut c_void,
                    &mut pg_out as *mut _ as *mut c_void,
                    &mut pv_out as *mut _ as *mut c_void,
                    &mut total as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch("gated_residual_add_f32", (grid_a128, 1, 1), (256, 1, 1), 0, &mut args)?; }
            }
        }

        // atom_to_token_trans (LinearNoBias 128->384 + ReLU) -> bmm with atom_to_token_mean
        let d_q_bf16 = self.ctx.alloc(a * 128 * 2)?;
        self.launch_elem2("cast_f32_to_bf16", d_q.ptr, d_q_bf16.ptr, a * 128)?;
        let d_q2a = self.ctx.alloc(a * 384 * 4)?;
        self.ctx.linear_bf16_to_f32(d_q_bf16.ptr, self.atom_to_token_w.ptr, d_q2a.ptr, a, 128, 384, 0.0)?;
        {
            let mut ptr_x = d_q2a.ptr;
            let mut total = (a * 384) as i64;
            let grid = ((a * 384 + 255) / 256) as u32;
            let mut args: [*mut c_void; 2] = [
                &mut ptr_x as *mut _ as *mut c_void,
                &mut total as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("relu_inplace_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        let q2a_host = self.ctx.download_f32(d_q2a.ptr, a * 384)?;

        let mut col_sums = vec![0.0f32; n];
        for at in 0..a {
            let row = &case.atom_to_token[at * n..(at + 1) * n];
            for tok in 0..n {
                col_sums[tok] += row[tok];
            }
        }
        let mut a_tok = vec![0.0f32; n * 384];
        for at in 0..a {
            let row = &case.atom_to_token[at * n..(at + 1) * n];
            let qrow = &q2a_host[at * 384..(at + 1) * 384];
            for tok in 0..n {
                let w = row[tok];
                if w != 0.0 {
                    let norm_w = w / (col_sums[tok] + 1e-6f32);
                    let dst = &mut a_tok[tok * 384..(tok + 1) * 384];
                    for c in 0..384 {
                        dst[c] += norm_w * qrow[c];
                    }
                }
            }
        }
        // Cast a_tok through bf16 matching `a = a.to(q)` in AtomAttentionEncoder
        for v in &mut a_tok {
            *v = f32::from_bits((f32_to_bf16_bits(*v) as u32) << 16);
        }
        Ok(a_tok)
    }

    // -----------------------------------------------------------------------
    // Stage 3: Affinity Module & Readout Head
    // -----------------------------------------------------------------------

    fn run_single_affinity_head(
        &self,
        w: &AffinityModuleWeights,
        s_inputs_aff_f32: CUdeviceptr,
        d_z_trunk: CUdeviceptr,
        d_z_work: CUdeviceptr,
        d_cross_mask: CUdeviceptr,
        d_pool_mask: CUdeviceptr,
        pool_denom: f32,
        d_dist_embed: CUdeviceptr,
        d_pool_out_128: CUdeviceptr,
        sc: &Scratch,
        n: usize,
    ) -> Result<(f32, f32), String> {
        let nn = n * n;
        let grid_128 = ((nn * 128 + 255) / 256) as u32;

        // 1. d_z_work = d_z_trunk * cross_pair_mask (100% on GPU, zero PCIe!)
        {
            let mut ps = d_z_trunk;
            let mut pm = d_cross_mask;
            let mut pd = d_z_work;
            let mut nnl = nn as i64;
            let mut di = 128 as c_int;
            let mut args: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut nnl as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("mul_mask_2d_f32", (grid_128, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }

        // 2. z = z_linear(z_norm(z)) + s_to_z_1(s_inputs)[:, None] + s_to_z_2(s_inputs)[None, :]
        self.ln_f32_to_f32(d_z_work, w.z_norm_w.ptr, w.z_norm_b.ptr, sc.z_norm_f32.ptr, nn, 128)?;
        self.ctx.linear_f32(sc.z_norm_f32.ptr, w.z_linear_w.ptr, d_z_work, nn, 128, 128, 0.0)?;

        // Reuse sc.s_tmp1_f32 ([N, 3072] FP32) for d_sz1 ([N, 128]) & d_sz2 ([N, 128]) -> zero cuMemAlloc!
        let d_sz1_ptr = sc.s_tmp1_f32.ptr;
        let d_sz2_ptr = d_sz1_ptr + (n * 128 * 4) as u64;
        self.ctx.linear_f32(s_inputs_aff_f32, w.s_to_z_in1_w.ptr, d_sz1_ptr, n, 384, 128, 0.0)?;
        self.ctx.linear_f32(s_inputs_aff_f32, w.s_to_z_in2_w.ptr, d_sz2_ptr, n, 384, 128, 0.0)?;
        {
            let mut pz = sc.z_t_f32.ptr;
            let mut p1 = d_sz1_ptr;
            let mut p2 = d_sz2_ptr;
            let mut ni = n as c_int;
            let mut di = 128 as c_int;
            let mut args: [*mut c_void; 5] = [
                &mut pz as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("outer_add_z_init_f32", (grid_128, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        self.launch_elem2("add_inplace_f32", d_z_work, sc.z_t_f32.ptr, nn * 128)?;

        // 3. PairwiseConditioning on GPU: use sc.pg_1024_f32 ([NN, 1024] FP32) for BOTH d_zcat ([NN, 256]) and d_zcat_ln ([NN, 256])!
        let d_zcat_ptr = sc.pg_1024_f32.ptr;
        let d_zcat_ln_ptr = sc.pg_1024_f32.ptr + (nn * 256 * 4) as u64;
        let d_zcond_ptr = sc.z_tmp2_f32.ptr;
        {
            let mut pa = d_z_work;
            let mut pb = d_dist_embed;
            let mut po = d_zcat_ptr;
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
        self.ln_f32_to_f32(d_zcat_ptr, w.pw_cond_ln_w.ptr, w.pw_cond_ln_b.ptr, d_zcat_ln_ptr, nn, 256)?;
        self.ctx.linear_f32(d_zcat_ln_ptr, w.pw_cond_proj_w.ptr, d_zcond_ptr, nn, 256, 128, 0.0)?;
        self.run_transition_f32_add_f32(&w.pw_cond_tr0, d_zcond_ptr, sc.z_norm_f32.ptr, sc.pg_1024_f32.ptr, sc.z_tmp1_f32.ptr, nn)?;
        self.run_transition_f32_add_f32(&w.pw_cond_tr1, d_zcond_ptr, sc.z_norm_f32.ptr, sc.pg_1024_f32.ptr, sc.z_tmp1_f32.ptr, nn)?;
        self.launch_elem2("add_inplace_f32", d_z_work, d_zcond_ptr, nn * 128)?;

        // 4. PairformerNoSeq stack (8 or 4 layers, FP32)
        for pf in &w.stack {
            self.run_pairformer_noseq_f32(pf, d_z_work, d_cross_mask, sc, n)?;
        }

        // 5. Masked off-diagonal pooling on GPU -> download ONLY 128 floats (512 bytes)!
        {
            let mut pz = d_z_work;
            let mut pm = d_pool_mask;
            let mut pg = d_pool_out_128;
            let mut nni = nn as c_int;
            let mut den = pool_denom;
            let mut args: [*mut c_void; 5] = [
                &mut pz as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut nni as *mut _ as *mut c_void,
                &mut den as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("masked_pool_128_f32", (128, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        let g128 = self.ctx.download_f32(d_pool_out_128, 128)?;

        let g_mid = cpu_linear_relu(&g128, &w.mlp_out0_w, &w.mlp_out0_b, 128, 128, true);
        let g384 = cpu_linear_relu(&g_mid, &w.mlp_out2_w, &w.mlp_out2_b, 128, 384, true);

        let v1 = cpu_linear_relu(&g384, &w.val0_w, &w.val0_b, 384, 384, true);
        let v2 = cpu_linear_relu(&v1, &w.val2_w, &w.val2_b, 384, 384, true);
        let pred_val = cpu_linear_relu(&v2, &w.val4_w, &w.val4_b, 384, 1, false)[0];

        let s1 = cpu_linear_relu(&g384, &w.scr0_w, &w.scr0_b, 384, 384, true);
        let s2 = cpu_linear_relu(&s1, &w.scr2_w, &w.scr2_b, 384, 384, true);
        let pred_scr = cpu_linear_relu(&s2, &w.scr4_w, &w.scr4_b, 384, 1, false)[0];
        let logit_bin = pred_scr * w.bin_w + w.bin_b;
        let prob_bin = 1.0f32 / (1.0f32 + (-logit_bin).exp());

        Ok((pred_val, prob_bin))
    }

    // -----------------------------------------------------------------------
    // Complete Fixed-Pose Evaluation
    // -----------------------------------------------------------------------

    pub fn score_case(
        &self,
        case: &CaseInputs,
        mut debug: Option<&mut DebugCheckpoints>,
    ) -> Result<AffinityOutput, String> {
        self.ctx.synchronize()?;
        self.ctx.reset_peak_stats();
        let t_total = Instant::now();

        let n = case.n_tokens;
        let s_rows = case.n_msa;
        let nn = n * n;
        let sn = s_rows * n;

        // 1. Stage 1: AtomAttentionEncoder + InputEmbedder + static z_init
        let a_tok = self.compute_atom_token_embedding(case)?;
        let (s_cond_trunk, s_cond_aff) = self.init_cpu.compute_token_s_terms(case);
        let s_inputs_host: Vec<f32> = a_tok.iter().zip(&s_cond_trunk).map(|(a, b)| a + b).collect();
        let s_inputs_aff_host: Vec<f32> = a_tok.iter().zip(&s_cond_aff).map(|(a, b)| a + b).collect();
        let z_static_host = self.init_cpu.compute_static_z_terms(case);
        let (cross_mask, pool_mask, dist1, dist2, pool_denom) = self.init_cpu.compute_affinity_geom(case);

        let d_s_inputs = self.ctx.upload_f32(&s_inputs_host)?;
        let d_s_inputs_aff = self.ctx.upload_f32(&s_inputs_aff_host)?;
        let d_s_inputs_bf16 = self.ctx.alloc(n * 384 * 2)?;
        self.launch_elem2("cast_f32_to_bf16", d_s_inputs.ptr, d_s_inputs_bf16.ptr, n * 384)?;

        let d_s_init = self.ctx.alloc(n * 384 * 4)?;
        self.ctx.linear_bf16_to_f32(d_s_inputs_bf16.ptr, self.s_init_w.ptr, d_s_init.ptr, n, 384, 384, 0.0)?;

        let d_z1 = self.ctx.alloc(n * 128 * 4)?;
        let d_z2 = self.ctx.alloc(n * 128 * 4)?;
        self.ctx.linear_bf16_to_f32(d_s_inputs_bf16.ptr, self.z_init1_w.ptr, d_z1.ptr, n, 384, 128, 0.0)?;
        self.ctx.linear_bf16_to_f32(d_s_inputs_bf16.ptr, self.z_init2_w.ptr, d_z2.ptr, n, 384, 128, 0.0)?;

        let d_z_init = self.ctx.alloc(nn * 128 * 4)?;
        {
            let mut pz = d_z_init.ptr;
            let mut p1 = d_z1.ptr;
            let mut p2 = d_z2.ptr;
            let mut ni = n as c_int;
            let mut di = 128 as c_int;
            let grid = ((nn * 128 + 255) / 256) as u32;
            let mut args: [*mut c_void; 5] = [
                &mut pz as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("outer_add_z_init_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        let d_z_static = self.ctx.upload_f32(&z_static_host)?;
        self.launch_elem2("add_inplace_f32", d_z_init.ptr, d_z_static.ptr, nn * 128)?;
        drop(d_z_static);

        // Build pair_mask[N, N] and precompute m_init[S, N, 64] BF16 + OPM num_mask[N, N] ONCE!
        let mut pair_mask_host = vec![0.0f32; nn];
        for i in 0..n {
            for j in 0..n {
                pair_mask_host[i * n + j] = case.token_pad_mask[i] * case.token_pad_mask[j];
            }
        }
        let d_token_mask = self.ctx.upload_f32(&case.token_pad_mask)?;
        let d_pair_mask = self.ctx.upload_f32(&pair_mask_host)?;
        let d_cross_mask = self.ctx.upload_f32(&cross_mask)?;
        let d_pool_mask = self.ctx.upload_f32(&pool_mask)?;
        let d_dist1 = self.ctx.upload_f32(&dist1)?;
        let d_dist2 = self.ctx.upload_f32(&dist2)?;
        let d_pool_out_128 = self.ctx.alloc(128 * 4)?;
        let d_msa_mask = self.ctx.upload_f32(&case.msa_mask)?;

        // opm_num_mask[N, N] = msa_mask^T @ msa_mask
        let d_opm_num_mask = self.ctx.alloc(nn * 4)?;
        self.ctx.matmul_tn_f32(d_msa_mask.ptr, d_msa_mask.ptr, d_opm_num_mask.ptr, n, s_rows, n, 0.0)?;

        // m_init[S, N, 64] BF16
        let d_s_proj_bf16 = self.ctx.alloc(n * 64 * 2)?;
        self.ctx.linear_bf16(d_s_inputs_bf16.ptr, self.msa_s_proj_w.ptr, d_s_proj_bf16.ptr, n, 384, 64, 0.0)?;
        let msa_bytes = unsafe { std::slice::from_raw_parts(case.msa.as_ptr() as *const u8, sn * 8) };
        let d_msa_tok = self.ctx.upload_bytes(msa_bytes)?;
        let d_has_del = self.ctx.upload_bytes(&case.has_deletion)?;
        let d_del_val = self.ctx.upload_f32(&case.deletion_value)?;
        let d_paired = self.ctx.upload_f32(&case.msa_paired)?;
        let d_m_init = self.ctx.alloc(sn * 64 * 2)?;
        {
            let mut p_tok = d_msa_tok.ptr;
            let mut p_hd = d_has_del.ptr;
            let mut p_dv = d_del_val.ptr;
            let mut p_mp = d_paired.ptr;
            let mut p_wm = self.msa_proj_w_f32.ptr;
            let mut p_sp = d_s_proj_bf16.ptr;
            let mut p_mo = d_m_init.ptr;
            let mut si = s_rows as c_int;
            let mut ni = n as c_int;
            let grid = ((sn * 64 + 255) / 256) as u32;
            let mut args: [*mut c_void; 9] = [
                &mut p_tok as *mut _ as *mut c_void,
                &mut p_hd as *mut _ as *mut c_void,
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_mp as *mut _ as *mut c_void,
                &mut p_wm as *mut _ as *mut c_void,
                &mut p_sp as *mut _ as *mut c_void,
                &mut p_mo as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("build_msa_init_bf16", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        drop(d_msa_tok);
        drop(d_has_del);
        drop(d_del_val);
        drop(d_paired);
        drop(d_s_proj_bf16);

        let sc = Scratch::allocate(&self.ctx, n, s_rows)?;
        let d_s = self.ctx.alloc_zeroed(n * 384 * 4)?;
        let d_z = self.ctx.alloc_zeroed(nn * 128 * 4)?;
        let d_z_pre_msa = self.ctx.alloc(nn * 128 * 4)?;

        if let Some(dbg) = debug.as_deref_mut() {
            dbg.s_inputs = s_inputs_host;
            dbg.s_inputs_aff = s_inputs_aff_host;
            dbg.s_init = self.ctx.download_f32(d_s_init.ptr, n * 384)?;
            dbg.z_init = self.ctx.download_f32(d_z_init.ptr, nn * 128)?;
        }

        self.ctx.synchronize()?;
        let init_s = t_total.elapsed().as_secs_f64();
        let t_fwd = Instant::now();
        let do_prof = std::env::var("BOLTZ_PROFILE").ok().as_deref() == Some("1");
        PROF_DETAIL.store(do_prof, Ordering::Relaxed);
        PROF_TRIMUL_US.store(0, Ordering::Relaxed);
        PROF_TRIATTN_US.store(0, Ordering::Relaxed);
        PROF_TRANSZ_US.store(0, Ordering::Relaxed);
        PROF_SEQ_US.store(0, Ordering::Relaxed);
        let (mut p_msa, mut p_pf, mut p_aff) = (0.0f64, 0.0f64, 0.0f64);

        // 2. Stage 2: 6 Recycle Passes (recycling_steps = 5 -> 6 passes)
        let d_s_norm_bf16 = self.ctx.alloc(n * 384 * 2)?;
        for cycle in 0..6 {
            let t0 = Instant::now();
            // s = s_init + s_recycle(s_norm(s))
            self.ln_f32_to_bf16(d_s.ptr, self.s_norm_w.ptr, self.s_norm_b.ptr, d_s_norm_bf16.ptr, n, 384)?;
            self.ctx.copy_dtod(d_s.ptr, d_s_init.ptr, n * 384 * 4)?;
            self.ctx.linear_bf16_to_f32(d_s_norm_bf16.ptr, self.s_recycle_w.ptr, d_s.ptr, n, 384, 384, 1.0)?;

            // z = z_init + z_recycle(z_norm(z))
            self.ln_f32_to_bf16(d_z.ptr, self.z_norm_w.ptr, self.z_norm_b.ptr, sc.z_norm_bf16.ptr, nn, 128)?;
            self.ctx.copy_dtod(d_z.ptr, d_z_init.ptr, nn * 128 * 4)?;
            self.ctx.linear_bf16_to_f32(sc.z_norm_bf16.ptr, self.z_recycle_w.ptr, d_z.ptr, nn, 128, 128, 1.0)?;

            // z = z + msa_module(z, s_inputs, feats) -> save z_before_msa and add back after run_msa_module!
            self.ctx.copy_dtod(d_z_pre_msa.ptr, d_z.ptr, nn * 128 * 4)?;
            self.run_msa_module(
                d_z.ptr,
                d_m_init.ptr,
                d_pair_mask.ptr,
                d_msa_mask.ptr,
                d_opm_num_mask.ptr,
                &sc,
                s_rows,
                n,
            )?;
            self.launch_elem2("add_inplace_f32", d_z.ptr, d_z_pre_msa.ptr, nn * 128)?;
            if do_prof {
                self.ctx.synchronize()?;
                p_msa += t0.elapsed().as_secs_f64();
            }

            if cycle == 0 {
                if let Some(dbg) = debug.as_deref_mut() {
                    dbg.z_after_msa0 = self.ctx.download_f32(d_z.ptr, nn * 128)?;
                }
            }

            let t1 = Instant::now();
            for (l_idx, layer) in self.pairformer_layers.iter().enumerate() {
                self.run_pairformer_layer(layer, d_s.ptr, d_z.ptr, d_token_mask.ptr, d_pair_mask.ptr, &sc, n)?;
                if cycle == 0 && l_idx == 0 {
                    if let Some(dbg) = debug.as_deref_mut() {
                        dbg.s_after_pf0_layer0 = self.ctx.download_f32(d_s.ptr, n * 384)?;
                        dbg.z_after_pf0_layer0 = self.ctx.download_f32(d_z.ptr, nn * 128)?;
                    }
                }
            }
            if do_prof {
                self.ctx.synchronize()?;
                p_pf += t1.elapsed().as_secs_f64();
            }
        }

        // 3. Stage 3: Two Ensemble Affinity Modules (8 + 4 FP32 PairformerNoSeq blocks + Readouts, 100% GPU!)
        let aff1 = self.aff1.as_ref().ok_or("AffinityModule1 weights were not loaded")?;
        let aff2 = self.aff2.as_ref().ok_or("AffinityModule2 weights were not loaded")?;
        let t2 = Instant::now();
        let (head1, prob1) = self.run_single_affinity_head(
            aff1,
            d_s_inputs_aff.ptr,
            d_z.ptr,
            d_z_pre_msa.ptr,
            d_cross_mask.ptr,
            d_pool_mask.ptr,
            pool_denom,
            d_dist1.ptr,
            d_pool_out_128.ptr,
            &sc,
            n,
        )?;
        let (head2, prob2) = self.run_single_affinity_head(
            aff2,
            d_s_inputs_aff.ptr,
            d_z.ptr,
            d_z_pre_msa.ptr,
            d_cross_mask.ptr,
            d_pool_mask.ptr,
            pool_denom,
            d_dist2.ptr,
            d_pool_out_128.ptr,
            &sc,
            n,
        )?;

        self.ctx.synchronize()?;
        if do_prof {
            p_aff = t2.elapsed().as_secs_f64();
            eprintln!(
                "[PROFILE] init={:.3}s | msa_6x={:.3}s | pairformer_6x64={:.3}s | aff_heads={:.3}s | trimul={:.3}s | triattn={:.3}s | trans_z={:.3}s",
                init_s,
                p_msa,
                p_pf,
                p_aff,
                PROF_TRIMUL_US.load(Ordering::Relaxed) as f64 / 1e6,
                PROF_TRIATTN_US.load(Ordering::Relaxed) as f64 / 1e6,
                PROF_TRANSZ_US.load(Ordering::Relaxed) as f64 / 1e6,
            );
        }
        let forward_s = t_fwd.elapsed().as_secs_f64();
        let total_s = t_total.elapsed().as_secs_f64();
        let mean = 0.5f32 * (head1 + head2);
        let prob_mean = 0.5f32 * (prob1 + prob2);

        Ok(AffinityOutput {
            head1,
            head2,
            affinity_pred_value: mean,
            ranking_score: -mean,
            prob1,
            prob2,
            prob_mean,
            init_s,
            forward_s,
            total_s,
            engine_peak_vram_mib: self.ctx.peak_allocated_bytes() as f64 / (1024.0 * 1024.0),
            weights_vram_mib: self.weights_vram_bytes as f64 / (1024.0 * 1024.0),
        })
    }

    /// Runs ONLY `InputEmbedder` + `(recycling_steps + 1)` passes of `MSAModule` + 64-layer `PairformerModule`
    /// and returns `(s_inputs[N, 384], s_trunk[N, 384], z_trunk[N*N, 128], rel_pos[N*N, 128], trunk_seconds)`
    /// while freeing all Trunk temporary scratch VRAM before `AtomDiffusion` allocates its workspace.
    pub(crate) fn run_trunk_only(
        &self,
        case: &CaseInputs,
        recycling_steps: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f64), String> {
        self.ctx.synchronize()?;
        let t0 = Instant::now();
        let n = case.n_tokens;
        let s_rows = case.n_msa;
        let nn = n * n;
        let sn = s_rows * n;

        let a_tok = self.compute_atom_token_embedding(case)?;
        let (s_cond_trunk, _) = self.init_cpu.compute_token_s_terms(case);
        let s_inputs_host: Vec<f32> = a_tok.iter().zip(&s_cond_trunk).map(|(a, b)| a + b).collect();
        let z_static_host = self.init_cpu.compute_static_z_terms(case);
        let rel_pos_host = self.init_cpu.compute_rel_pos_only(case);

        let d_s_inputs = self.ctx.upload_f32(&s_inputs_host)?;
        let d_s_inputs_bf16 = self.ctx.alloc(n * 384 * 2)?;
        self.launch_elem2("cast_f32_to_bf16", d_s_inputs.ptr, d_s_inputs_bf16.ptr, n * 384)?;

        let d_s_init = self.ctx.alloc(n * 384 * 4)?;
        self.ctx.linear_bf16_to_f32(d_s_inputs_bf16.ptr, self.s_init_w.ptr, d_s_init.ptr, n, 384, 384, 0.0)?;

        let d_z1 = self.ctx.alloc(n * 128 * 4)?;
        let d_z2 = self.ctx.alloc(n * 128 * 4)?;
        self.ctx.linear_bf16_to_f32(d_s_inputs_bf16.ptr, self.z_init1_w.ptr, d_z1.ptr, n, 384, 128, 0.0)?;
        self.ctx.linear_bf16_to_f32(d_s_inputs_bf16.ptr, self.z_init2_w.ptr, d_z2.ptr, n, 384, 128, 0.0)?;

        let d_z_init = self.ctx.alloc(nn * 128 * 4)?;
        {
            let mut pz = d_z_init.ptr;
            let mut p1 = d_z1.ptr;
            let mut p2 = d_z2.ptr;
            let mut ni = n as c_int;
            let mut di = 128 as c_int;
            let grid = ((nn * 128 + 255) / 256) as u32;
            let mut args: [*mut c_void; 5] = [
                &mut pz as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("outer_add_z_init_f32", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        let d_z_static = self.ctx.upload_f32(&z_static_host)?;
        self.launch_elem2("add_inplace_f32", d_z_init.ptr, d_z_static.ptr, nn * 128)?;
        drop(d_z_static);

        let mut pair_mask_host = vec![0.0f32; nn];
        for i in 0..n {
            for j in 0..n {
                pair_mask_host[i * n + j] = case.token_pad_mask[i] * case.token_pad_mask[j];
            }
        }
        let d_token_mask = self.ctx.upload_f32(&case.token_pad_mask)?;
        let d_pair_mask = self.ctx.upload_f32(&pair_mask_host)?;
        let d_msa_mask = self.ctx.upload_f32(&case.msa_mask)?;
        let d_opm_num_mask = self.ctx.alloc(nn * 4)?;
        self.ctx.matmul_tn_f32(d_msa_mask.ptr, d_msa_mask.ptr, d_opm_num_mask.ptr, n, s_rows, n, 0.0)?;

        let d_s_proj_bf16 = self.ctx.alloc(n * 64 * 2)?;
        self.ctx.linear_bf16(d_s_inputs_bf16.ptr, self.msa_s_proj_w.ptr, d_s_proj_bf16.ptr, n, 384, 64, 0.0)?;
        let msa_bytes = unsafe { std::slice::from_raw_parts(case.msa.as_ptr() as *const u8, sn * 8) };
        let d_msa_tok = self.ctx.upload_bytes(msa_bytes)?;
        let d_has_del = self.ctx.upload_bytes(&case.has_deletion)?;
        let d_del_val = self.ctx.upload_f32(&case.deletion_value)?;
        let d_paired = self.ctx.upload_f32(&case.msa_paired)?;
        let d_m_init = self.ctx.alloc(sn * 64 * 2)?;
        {
            let mut p_tok = d_msa_tok.ptr;
            let mut p_hd = d_has_del.ptr;
            let mut p_dv = d_del_val.ptr;
            let mut p_mp = d_paired.ptr;
            let mut p_wm = self.msa_proj_w_f32.ptr;
            let mut p_sp = d_s_proj_bf16.ptr;
            let mut p_mo = d_m_init.ptr;
            let mut si = s_rows as c_int;
            let mut ni = n as c_int;
            let grid = ((sn * 64 + 255) / 256) as u32;
            let mut args: [*mut c_void; 9] = [
                &mut p_tok as *mut _ as *mut c_void,
                &mut p_hd as *mut _ as *mut c_void,
                &mut p_dv as *mut _ as *mut c_void,
                &mut p_mp as *mut _ as *mut c_void,
                &mut p_wm as *mut _ as *mut c_void,
                &mut p_sp as *mut _ as *mut c_void,
                &mut p_mo as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch("build_msa_init_bf16", (grid, 1, 1), (256, 1, 1), 0, &mut args)?; }
        }
        drop(d_msa_tok);
        drop(d_has_del);
        drop(d_del_val);
        drop(d_paired);
        drop(d_s_proj_bf16);

        let sc = Scratch::allocate(&self.ctx, n, s_rows)?;
        let d_s = self.ctx.alloc_zeroed(n * 384 * 4)?;
        let d_z = self.ctx.alloc_zeroed(nn * 128 * 4)?;
        let d_z_pre_msa = self.ctx.alloc(nn * 128 * 4)?;
        let d_s_norm_bf16 = self.ctx.alloc(n * 384 * 2)?;

        for _cycle in 0..(recycling_steps + 1) {
            self.ln_f32_to_bf16(d_s.ptr, self.s_norm_w.ptr, self.s_norm_b.ptr, d_s_norm_bf16.ptr, n, 384)?;
            self.ctx.copy_dtod(d_s.ptr, d_s_init.ptr, n * 384 * 4)?;
            self.ctx.linear_bf16_to_f32(d_s_norm_bf16.ptr, self.s_recycle_w.ptr, d_s.ptr, n, 384, 384, 1.0)?;

            self.ln_f32_to_bf16(d_z.ptr, self.z_norm_w.ptr, self.z_norm_b.ptr, sc.z_norm_bf16.ptr, nn, 128)?;
            self.ctx.copy_dtod(d_z.ptr, d_z_init.ptr, nn * 128 * 4)?;
            self.ctx.linear_bf16_to_f32(sc.z_norm_bf16.ptr, self.z_recycle_w.ptr, d_z.ptr, nn, 128, 128, 1.0)?;

            self.ctx.copy_dtod(d_z_pre_msa.ptr, d_z.ptr, nn * 128 * 4)?;
            self.run_msa_module(
                d_z.ptr,
                d_m_init.ptr,
                d_pair_mask.ptr,
                d_msa_mask.ptr,
                d_opm_num_mask.ptr,
                &sc,
                s_rows,
                n,
            )?;
            self.launch_elem2("add_inplace_f32", d_z.ptr, d_z_pre_msa.ptr, nn * 128)?;

            for layer in &self.pairformer_layers {
                self.run_pairformer_layer(layer, d_s.ptr, d_z.ptr, d_token_mask.ptr, d_pair_mask.ptr, &sc, n)?;
            }
        }

        let s_trunk_host = self.ctx.download_f32(d_s.ptr, n * 384)?;
        let z_trunk_host = self.ctx.download_f32(d_z.ptr, nn * 128)?;
        self.ctx.synchronize()?;
        let trunk_s = t0.elapsed().as_secs_f64();
        Ok((s_inputs_host, s_trunk_host, z_trunk_host, rel_pos_host, trunk_s))
    }
}

fn cpu_linear_relu(x: &[f32], w: &[f32], b: &[f32], in_d: usize, out_d: usize, relu: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; out_d];
    for o in 0..out_d {
        let row = &w[o * in_d..(o + 1) * in_d];
        let mut s = b[o];
        for i in 0..in_d {
            s += x[i] * row[i];
        }
        if relu && s < 0.0 {
            s = 0.0;
        }
        out[o] = s;
    }
    out
}

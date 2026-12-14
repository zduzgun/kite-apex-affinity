// SPDX-License-Identifier: Apache-2.0
// Self-contained CUDA C kernels for Pure-Rust Boltz-2 Fixed-Pose Affinity Engine.
// Compiled offline via libnvrtc.so.12 (--gpu-architecture=compute_80) to portable PTX.
// Zero external headers required.

extern "C" {

__device__ __forceinline__ float bf16_to_f32_dev(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16_dev(float f) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float f16_to_f32_dev(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ---------------------------------------------------------------------------
// 1. Casts & Dequantization (FP16 / Q8_G32 / BF-PlaneSplit -> BF16 or FP32)
// ---------------------------------------------------------------------------

__global__ void cast_f16_to_bf16(const unsigned short* __restrict__ src, unsigned short* __restrict__ dst, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = f32_to_bf16_dev(f16_to_f32_dev(src[idx]));
    }
}

__global__ void cast_f16_to_f32(const unsigned short* __restrict__ src, float* __restrict__ dst, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = f16_to_f32_dev(src[idx]);
    }
}

__global__ void cast_f32_to_bf16(const float* __restrict__ src, unsigned short* __restrict__ dst, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = f32_to_bf16_dev(src[idx]);
    }
}

__global__ void cast_bf16_to_f32(const unsigned short* __restrict__ src, float* __restrict__ dst, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = bf16_to_f32_dev(src[idx]);
    }
}

__global__ void dequant_q8_g32_to_bf16(
    const unsigned short* __restrict__ scales_f16,
    const signed char* __restrict__ quants,
    unsigned short* __restrict__ dst_bf16,
    long long n_elems
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        float sc = f16_to_f32_dev(scales_f16[idx >> 5]);
        float val = (float)quants[idx] * sc;
        dst_bf16[idx] = f32_to_bf16_dev(val);
    }
}

__global__ void unpack_bf_m7_to_bf16(
    const unsigned char* __restrict__ exp_u8,
    const unsigned char* __restrict__ sm_u8,
    unsigned short* __restrict__ dst_bf16,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned short e = (unsigned short)exp_u8[idx];
        unsigned short sm = (unsigned short)sm_u8[idx];
        unsigned short sign = (sm >> 7) & 1;
        unsigned short mant = sm & 0x7F;
        dst_bf16[idx] = (sign << 15) | (e << 7) | mant;
    }
}

__global__ void unpack_bf_m7_to_f32(
    const unsigned char* __restrict__ exp_u8,
    const unsigned char* __restrict__ sm_u8,
    float* __restrict__ dst_f32,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned short e = (unsigned short)exp_u8[idx];
        unsigned short sm = (unsigned short)sm_u8[idx];
        unsigned short sign = (sm >> 7) & 1;
        unsigned short mant = sm & 0x7F;
        unsigned short bf = (sign << 15) | (e << 7) | mant;
        dst_f32[idx] = bf16_to_f32_dev(bf);
    }
}

__global__ void unpack_bf_m5_to_bf16(
    const unsigned char* __restrict__ exp_u8,
    const unsigned char* __restrict__ sm_packed,
    unsigned short* __restrict__ dst_bf16,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        long long grp = idx >> 2;
        int rem = (int)(idx & 3);
        const unsigned char* b = sm_packed + grp * 3;
        unsigned char sm = 0;
        if (rem == 0) sm = b[0] & 0x3F;
        else if (rem == 1) sm = ((b[0] >> 6) & 0x03) | ((b[1] & 0x0F) << 2);
        else if (rem == 2) sm = ((b[1] >> 4) & 0x0F) | ((b[2] & 0x03) << 4);
        else sm = (b[2] >> 2) & 0x3F;
        unsigned short sign = (sm >> 5) & 1;
        unsigned short mant = (sm & 0x1F) << 2;
        unsigned short e = (unsigned short)exp_u8[idx];
        dst_bf16[idx] = (sign << 15) | (e << 7) | mant;
    }
}

// ---------------------------------------------------------------------------
// 2. LayerNorm & AdaLN (1 block per row, warp reduction, exact FP32 stats)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

// Block size: 128 threads (4 warps = 4 rows per block, 1 warp per row, register-cached 1-pass, zero barriers! Supports D <= 512)
__global__ void layernorm_f32_to_f32(
    const float* __restrict__ x,
    const float* __restrict__ gamma, // nullable
    const float* __restrict__ beta,  // nullable
    float* __restrict__ y,
    int rows,
    int D,
    float eps
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    const float* xr = x + (long long)row * D;
    float* yr = y + (long long)row * D;

    float reg[16];
    float sum = 0.0f;
    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float v = xr[i];
        reg[k] = v;
        sum += v;
    }
    float mean = warp_sum(sum) / (float)D;

    float var_sum = 0.0f;
    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float d = reg[k] - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(warp_sum(var_sum) / (float)D + eps);

    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float v = (reg[k] - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        yr[i] = v;
    }
}

__global__ void layernorm_f32_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    unsigned short* __restrict__ y,
    int rows,
    int D,
    float eps
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    const float* xr = x + (long long)row * D;
    unsigned short* yr = y + (long long)row * D;

    float reg[16];
    float sum = 0.0f;
    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float v = xr[i];
        reg[k] = v;
        sum += v;
    }
    float mean = warp_sum(sum) / (float)D;

    float var_sum = 0.0f;
    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float d = reg[k] - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(warp_sum(var_sum) / (float)D + eps);

    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float v = (reg[k] - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        yr[i] = f32_to_bf16_dev(v);
    }
}

__global__ void layernorm_bf16_to_bf16(
    const unsigned short* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    unsigned short* __restrict__ y,
    int rows,
    int D,
    float eps
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    const unsigned short* xr = x + (long long)row * D;
    unsigned short* yr = y + (long long)row * D;

    float reg[16];
    float sum = 0.0f;
    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float v = bf16_to_f32_dev(xr[i]);
        reg[k] = v;
        sum += v;
    }
    float mean = warp_sum(sum) / (float)D;

    float var_sum = 0.0f;
    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float d = reg[k] - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(warp_sum(var_sum) / (float)D + eps);

    for (int k = 0, i = lane; i < D; i += 32, ++k) {
        float v = (reg[k] - mean) * inv_std;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        yr[i] = f32_to_bf16_dev(v);
    }
}

// AdaLN modulation after a_norm = LN_no_affine(a) and scale = s_scale(s_norm), bias = s_bias(s_norm)
__global__ void adaln_modulate_f32(
    const float* __restrict__ a_norm,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    float* __restrict__ out,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = sigmoid_dev(scale[idx]) * a_norm[idx] + bias[idx];
    }
}

// ---------------------------------------------------------------------------
// 3. Elementwise, Bias, SwiGLU, Gating, Transpose
// ---------------------------------------------------------------------------

__global__ void add_bias_f32(float* __restrict__ x, const float* __restrict__ bias, int rows, int D) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)rows * D) {
        x[idx] += bias[idx % D];
    }
}

__global__ void add_bias_bf16(unsigned short* __restrict__ x, const float* __restrict__ bias, int rows, int D) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)rows * D) {
        float v = bf16_to_f32_dev(x[idx]) + bias[idx % D];
        x[idx] = f32_to_bf16_dev(v);
    }
}

__global__ void add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ void add_inplace_f32_from_bf16(float* __restrict__ dst, const unsigned short* __restrict__ src, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += bf16_to_f32_dev(src[idx]);
}

__global__ void add_inplace_bf16(unsigned short* __restrict__ dst, const unsigned short* __restrict__ src, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = f32_to_bf16_dev(bf16_to_f32_dev(dst[idx]) + bf16_to_f32_dev(src[idx]));
}

__global__ void relu_inplace_f32(float* __restrict__ x, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        x[idx] = v > 0.0f ? v : 0.0f;
    }
}

// Transition: silu(fc1) * fc2, where fc1_fc2 is [rows, 2*H] (first H is fc1, second H is fc2)
__global__ void transition_silu_mul_bf16(
    const unsigned short* __restrict__ fc12,
    unsigned short* __restrict__ out,
    int rows,
    int H
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)rows * H) {
        int r = (int)(idx / H);
        int c = (int)(idx % H);
        float v1 = bf16_to_f32_dev(fc12[(long long)r * (2 * H) + c]);
        float v2 = bf16_to_f32_dev(fc12[(long long)r * (2 * H) + H + c]);
        out[idx] = f32_to_bf16_dev(silu_dev(v1) * v2);
    }
}

__global__ void transition_silu_mul_f32(
    const float* __restrict__ fc12,
    float* __restrict__ out,
    int rows,
    int H
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)rows * H) {
        int r = (int)(idx / H);
        int c = (int)(idx % H);
        float v1 = fc12[(long long)r * (2 * H) + c];
        float v2 = fc12[(long long)r * (2 * H) + H + c];
        out[idx] = silu_dev(v1) * v2;
    }
}

// ConditionedTransitionBlock: SwiGLU(swish_gate_out[rows, 2*H]) * a_to_b[rows, H]
// Note: Boltz SwiGLU splits (x, gates) = chunk(2), returns silu(gates) * x!
__global__ void cond_swiglu_mul_f32(
    const float* __restrict__ swish_gate_2h,
    const float* __restrict__ a_to_b_h,
    float* __restrict__ out_h,
    int rows,
    int H
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)rows * H) {
        int r = (int)(idx / H);
        int c = (int)(idx % H);
        float x = swish_gate_2h[(long long)r * (2 * H) + c];
        float g = swish_gate_2h[(long long)r * (2 * H) + H + c];
        out_h[idx] = (silu_dev(g) * x) * a_to_b_h[idx];
    }
}

__global__ void gated_residual_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ gate_logits,
    const float* __restrict__ val,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += sigmoid_dev(gate_logits[idx]) * val[idx];
    }
}

__global__ void gated_residual_add_f32_from_bf16(
    float* __restrict__ dst,
    const unsigned short* __restrict__ gate_logits,
    const unsigned short* __restrict__ val,
    long long n
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = sigmoid_dev(bf16_to_f32_dev(gate_logits[idx]));
        float v = bf16_to_f32_dev(val[idx]);
        dst[idx] += g * v;
    }
}

__global__ void outer_add_z_init_f32(
    float* __restrict__ z,
    const float* __restrict__ z1,
    const float* __restrict__ z2,
    int N,
    int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)N * N * D) {
        int d = (int)(idx % D);
        long long ij = idx / D;
        int j = (int)(ij % N);
        int i = (int)(ij / N);
        z[idx] = z1[(long long)i * D + d] + z2[(long long)j * D + d];
    }
}

__global__ void transpose_2d_vec_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int N,
    int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)N * N * D) {
        int d = (int)(idx % D);
        long long ij = idx / D;
        int j = (int)(ij % N);
        int i = (int)(ij / N);
        dst[((long long)j * N + i) * D + d] = src[idx];
    }
}

__global__ void transpose_add_2d_vec_f32_from_bf16(
    float* __restrict__ dst_z,
    const unsigned short* __restrict__ src_t,
    int N,
    int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)N * N * D) {
        int d = (int)(idx % D);
        long long ij = idx / D;
        int j = (int)(ij % N);
        int i = (int)(ij / N);
        dst_z[idx] += bf16_to_f32_dev(src_t[((long long)j * N + i) * D + d]);
    }
}

__global__ void transpose_add_2d_vec_f32(
    float* __restrict__ dst_z,
    const float* __restrict__ src_t,
    int N,
    int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long long)N * N * D) {
        int d = (int)(idx % D);
        long long ij = idx / D;
        int j = (int)(ij % N);
        int i = (int)(ij / N);
        dst_z[idx] += src_t[((long long)j * N + i) * D + d];
    }
}

// ---------------------------------------------------------------------------
// 4. Triangle Multiplication Split + Transpose + LayerNorm
// ---------------------------------------------------------------------------
// pg_in has shape [N*N, 512]: [0..256] is p_in (a_p[0..128], b_p[128..256]),
// [256..512] is g_in (a_g[256..384], b_g[384..512]).
// Outputs A[128, N, N] and B[128, N, N] in FP32 so batched GEMM C_d = A_d @ B_d^T
// computes Outgoing (bikd, bjkd -> bijd) or Incoming (bkid, bkjd -> bijd).
__global__ void trimul_split_bf16(
    const unsigned short* __restrict__ pg_in,
    const float* __restrict__ pair_mask,
    unsigned short* __restrict__ A,
    unsigned short* __restrict__ B,
    int N,
    int np,
    int D, // 128
    int outgoing
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)np * np * D;
    if (idx < total) {
        int d = (int)(idx % D);
        long long rc_pad = idx / D;
        int col = (int)(rc_pad % np);
        int row = (int)(rc_pad / np);
        long long plane = (long long)d * np * np;
        unsigned short aval_bf = 0;
        unsigned short bval_bf = 0;
        if (row < N && col < N) {
            long long rc = (long long)row * N + col;
            float m = pair_mask[rc];
            const unsigned short* base = pg_in + rc * (4 * D);
            float ap = bf16_to_f32_dev(base[d]);
            float bp = bf16_to_f32_dev(base[D + d]);
            float ag = sigmoid_dev(bf16_to_f32_dev(base[2 * D + d]));
            float bg = sigmoid_dev(bf16_to_f32_dev(base[3 * D + d]));
            aval_bf = f32_to_bf16_dev(ap * ag * m);
            bval_bf = f32_to_bf16_dev(bp * bg * m);
        }
        if (outgoing) {
            A[plane + (long long)row * np + col] = aval_bf;
            B[plane + (long long)row * np + col] = bval_bf;
        } else {
            A[plane + (long long)col * np + row] = aval_bf;
            B[plane + (long long)col * np + row] = bval_bf;
        }
    }
}

__global__ void trimul_transpose_layernorm_padded_to_bf16(
    const float* __restrict__ C, // [D, np*np]
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    unsigned short* __restrict__ out_bf16, // [N*N, D]
    int N,
    int np,
    int D, // 128
    float eps
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int NN = N * N;
    if (warp_global >= NN) return;
    int lane = threadIdx.x & 31;
    int row = warp_global / N;
    int col = warp_global % N;
    long long pad_ij = (long long)row * np + col;
    long long plane = (long long)np * np;

    float v0 = C[(long long)(lane) * plane + pad_ij];
    float v1 = C[(long long)(lane + 32) * plane + pad_ij];
    float v2 = C[(long long)(lane + 64) * plane + pad_ij];
    float v3 = C[(long long)(lane + 96) * plane + pad_ij];

    float mean = warp_sum(v0 + v1 + v2 + v3) / (float)D;
    float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    float inv_std = rsqrtf(warp_sum(d0*d0 + d1*d1 + d2*d2 + d3*d3) / (float)D + eps);

    unsigned short* dst = out_bf16 + (long long)warp_global * D;
    dst[lane]      = f32_to_bf16_dev(d0 * inv_std * gamma[lane]      + beta[lane]);
    dst[lane + 32] = f32_to_bf16_dev(d1 * inv_std * gamma[lane + 32] + beta[lane + 32]);
    dst[lane + 64] = f32_to_bf16_dev(d2 * inv_std * gamma[lane + 64] + beta[lane + 64]);
    dst[lane + 96] = f32_to_bf16_dev(d3 * inv_std * gamma[lane + 96] + beta[lane + 96]);
}

__global__ void trimul_split_bf16_to_f32(
    const unsigned short* __restrict__ pg_in,
    const float* __restrict__ pair_mask,
    float* __restrict__ A,
    float* __restrict__ B,
    int N,
    int D, // 128
    int outgoing
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * N * D;
    if (idx < total) {
        int d = (int)(idx % D);
        long long rc = idx / D;
        int col = (int)(rc % N);
        int row = (int)(rc / N);
        float m = pair_mask[rc];
        const unsigned short* base = pg_in + rc * (4 * D);
        float ap = bf16_to_f32_dev(base[d]);
        float bp = bf16_to_f32_dev(base[D + d]);
        float ag = sigmoid_dev(bf16_to_f32_dev(base[2 * D + d]));
        float bg = sigmoid_dev(bf16_to_f32_dev(base[3 * D + d]));
        float aval = ap * ag * m;
        float bval = bp * bg * m;
        long long plane = (long long)d * N * N;
        if (outgoing) {
            // A[d, row, col], B[d, row, col] -> A_d @ B_d^T sums over col (k)
            A[plane + (long long)row * N + col] = aval;
            B[plane + (long long)row * N + col] = bval;
        } else {
            // Incoming sums over row (k): A[d, col, row] = a(row=k, col=i, d)
            A[plane + (long long)col * N + row] = aval;
            B[plane + (long long)col * N + row] = bval;
        }
    }
}

__global__ void trimul_split_f32(
    const float* __restrict__ pg_in,
    const float* __restrict__ pair_mask,
    float* __restrict__ A,
    float* __restrict__ B,
    int N,
    int D,
    int outgoing
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * N * D;
    if (idx < total) {
        int d = (int)(idx % D);
        long long rc = idx / D;
        int col = (int)(rc % N);
        int row = (int)(rc / N);
        float m = pair_mask[rc];
        const float* base = pg_in + rc * (4 * D);
        float aval = base[d] * sigmoid_dev(base[2 * D + d]) * m;
        float bval = base[D + d] * sigmoid_dev(base[3 * D + d]) * m;
        long long plane = (long long)d * N * N;
        if (outgoing) {
            A[plane + (long long)row * N + col] = aval;
            B[plane + (long long)row * N + col] = bval;
        } else {
            A[plane + (long long)col * N + row] = aval;
            B[plane + (long long)col * N + row] = bval;
        }
    }
}

// Fused transpose C[D=128, N*N] -> [N*N, D=128] + LayerNorm!
// Launch 1 warp (32 threads) per (i, j) pair, or 4 warps = 128 threads per 4 (i, j) pairs!
__global__ void trimul_transpose_layernorm_to_bf16(
    const float* __restrict__ C, // [D, N*N]
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    unsigned short* __restrict__ out_bf16, // [N*N, D]
    int NN,
    int D, // 128
    float eps
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= NN) return;
    int lane = threadIdx.x & 31;

    // D = 128 -> each lane handles 4 channels: lane, lane+32, lane+64, lane+96
    float v0 = C[(long long)(lane) * NN + warp_global];
    float v1 = C[(long long)(lane + 32) * NN + warp_global];
    float v2 = C[(long long)(lane + 64) * NN + warp_global];
    float v3 = C[(long long)(lane + 96) * NN + warp_global];

    float mean = warp_sum(v0 + v1 + v2 + v3) / (float)D;
    float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    float inv_std = rsqrtf(warp_sum(d0*d0 + d1*d1 + d2*d2 + d3*d3) / (float)D + eps);

    unsigned short* dst = out_bf16 + (long long)warp_global * D;
    dst[lane]      = f32_to_bf16_dev(d0 * inv_std * gamma[lane]      + beta[lane]);
    dst[lane + 32] = f32_to_bf16_dev(d1 * inv_std * gamma[lane + 32] + beta[lane + 32]);
    dst[lane + 64] = f32_to_bf16_dev(d2 * inv_std * gamma[lane + 64] + beta[lane + 64]);
    dst[lane + 96] = f32_to_bf16_dev(d3 * inv_std * gamma[lane + 96] + beta[lane + 96]);
}

__global__ void trimul_transpose_layernorm_to_f32(
    const float* __restrict__ C,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out_f32,
    int NN,
    int D,
    float eps
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= NN) return;
    int lane = threadIdx.x & 31;

    float v0 = C[(long long)(lane) * NN + warp_global];
    float v1 = C[(long long)(lane + 32) * NN + warp_global];
    float v2 = C[(long long)(lane + 64) * NN + warp_global];
    float v3 = C[(long long)(lane + 96) * NN + warp_global];

    float mean = warp_sum(v0 + v1 + v2 + v3) / (float)D;
    float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    float inv_std = rsqrtf(warp_sum(d0*d0 + d1*d1 + d2*d2 + d3*d3) / (float)D + eps);

    float* dst = out_f32 + (long long)warp_global * D;
    dst[lane]      = d0 * inv_std * gamma[lane]      + beta[lane];
    dst[lane + 32] = d1 * inv_std * gamma[lane + 32] + beta[lane + 32];
    dst[lane + 64] = d2 * inv_std * gamma[lane + 64] + beta[lane + 64];
    dst[lane + 96] = d3 * inv_std * gamma[lane + 96] + beta[lane + 96];
}

// ---------------------------------------------------------------------------
// 5. Fused Flash-Triangle-Attention Kernel (Zero [N, H, N, N] VRAM allocation!)
// ---------------------------------------------------------------------------
// qkvgb has shape [N, N, 516] (BF16 or FP32):
//   [0..128]   = Q (4 heads x 32)
//   [128..256] = K (4 heads x 32)
//   [256..384] = V (4 heads x 32)
//   [384..512] = G (4 heads x 32, pre-sigmoid)
//   [512..516] = tri_bias (4 heads) -> note tri_bias[j, k, h] is at qkvgb[(j*N + k)*516 + 512 + h]!
// Grid: dim3(N, 4, (N + 7) / 8), Block: 256 threads (8 warps, 1 query j per warp, 32 lanes = D=32!)
__global__ void flash_tri_attn_bf16(
    const unsigned short* __restrict__ qkvgb,
    const float* __restrict__ mask_2d, // [N, N]
    unsigned short* __restrict__ out_bf16, // [N, N, 128]
    int N
) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.z * 8 + warp_id;

    __shared__ float sm_k[32][33];
    __shared__ float sm_v[32][33];
    __shared__ float sm_mask[32];

    const float scale = 0.17677669529663689f; // 1 / sqrt(32)
    float q_val = 0.0f;
    if (j < N) {
        long long q_base = ((long long)i * N + j) * 516;
        q_val = bf16_to_f32_dev(qkvgb[q_base + h * 32 + lane]) * scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int k_base = 0; k_base < N; k_base += 32) {
        // 8 warps load 32 keys (4 keys per warp)
        for (int r = warp_id; r < 32; r += 8) {
            int k = k_base + r;
            if (k < N) {
                long long kv_base = ((long long)i * N + k) * 516;
                sm_k[r][lane] = bf16_to_f32_dev(qkvgb[kv_base + 128 + h * 32 + lane]);
                sm_v[r][lane] = bf16_to_f32_dev(qkvgb[kv_base + 256 + h * 32 + lane]);
                if (lane == 0) {
                    float mk = mask_2d[(long long)i * N + k];
                    sm_mask[r] = 1e9f * (mk - 1.0f);
                }
            } else {
                sm_k[r][lane] = 0.0f;
                sm_v[r][lane] = 0.0f;
                if (lane == 0) sm_mask[r] = -1e9f;
            }
        }
        __syncthreads();

        if (j < N) {
            int t_end = (N - k_base) < 32 ? (N - k_base) : 32;
            for (int t = 0; t < t_end; ++t) {
                int k = k_base + t;
                float dot = warp_sum(q_val * sm_k[t][lane]);
                float tb = bf16_to_f32_dev(qkvgb[((long long)j * N + k) * 516 + 512 + h]);
                float score = dot + tb + sm_mask[t];

                float m_new = fmaxf(m_max, score);
                float alpha = expf(m_max - m_new);
                float beta_w = expf(score - m_new);
                l_sum = l_sum * alpha + beta_w;
                acc = acc * alpha + beta_w * sm_v[t][lane];
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (j < N) {
        long long g_base = ((long long)i * N + j) * 516;
        float g = sigmoid_dev(bf16_to_f32_dev(qkvgb[g_base + 384 + h * 32 + lane]));
        float o = (acc / fmaxf(l_sum, 1e-20f)) * g;
        out_bf16[((long long)i * N + j) * 128 + h * 32 + lane] = f32_to_bf16_dev(o);
    }
}

// Tensor-Core Triangle Attention Pack/Softmax/Unpermute Kernels (16-byte aligned np = (N+7)&~7)
__global__ void triattn_pack_qkv_bf16(
    const unsigned short* __restrict__ qkvgb, // [N, N, 516]
    unsigned short* __restrict__ q_pack,      // [4*N, np, 32]
    unsigned short* __restrict__ k_pack,      // [4*N, np, 32]
    unsigned short* __restrict__ v_pack,      // [4*N, np, 32]
    unsigned short* __restrict__ tb_pack,     // [4, N, N]
    int N,
    int np
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total_qkv = (long long)N * np * 128;
    if (idx < total_qkv) {
        int d = (int)(idx & 31);
        long long tmp = idx >> 5;
        int j = (int)(tmp % np);
        long long bh = tmp / np;
        int h = (int)(bh & 3);
        int i = (int)(bh >> 2);
        if (j < N) {
            const unsigned short* src = qkvgb + ((long long)i * N + j) * 516;
            float qf = bf16_to_f32_dev(src[h * 32 + d]) * 0.17677669529663689f;
            q_pack[idx] = f32_to_bf16_dev(qf);
            k_pack[idx] = src[128 + h * 32 + d];
            v_pack[idx] = src[256 + h * 32 + d];
        } else {
            q_pack[idx] = 0;
            k_pack[idx] = 0;
            v_pack[idx] = 0;
        }
    }
    long long total_tb = (long long)4 * N * N;
    if (idx < total_tb) {
        int k = (int)(idx % N);
        long long tmp2 = idx / N;
        int j = (int)(tmp2 % N);
        int h = (int)(tmp2 / N);
        tb_pack[idx] = qkvgb[((long long)j * N + k) * 516 + 512 + h];
    }
}

// In-place BF16 Softmax: sp_bf16[batch, np, np] read as scores S_bf16, overwritten in-place with P_bf16!
// Register-caches up to 16 columns per lane (N <= 512 -> 1 single global read + 1 global write per row!)
__global__ void triattn_softmax_inplace_bf16(
    unsigned short* __restrict__ sp_bf16,       // [batch, np, np] in-place!
    const unsigned short* __restrict__ tb_pack, // [4, N, N]
    const float* __restrict__ mask_2d,          // [N, N]
    int N,
    int np,
    int i0,
    int batch
) {
    int b = blockIdx.y;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp_in_blk;
    if (b >= batch || j >= np) return;

    unsigned short* row_ptr = sp_bf16 + ((long long)b * np + j) * np;
    if (j >= N) {
        for (int k = lane; k < np; k += 32) row_ptr[k] = 0;
        return;
    }

    int global_b = i0 * 4 + b;
    int i = global_b >> 2;
    int h = global_b & 3;
    const unsigned short* tb_row = tb_pack + ((long long)h * N + j) * N;
    const float* m_row = mask_2d + (long long)i * N;

    if (N <= 512) {
        float vreg[16];
        float lmax = -1e30f;
        for (int c = 0, k = lane; k < N; k += 32, ++c) {
            float v = bf16_to_f32_dev(row_ptr[k]) + bf16_to_f32_dev(tb_row[k]) + 1e9f * (m_row[k] - 1.0f);
            vreg[c] = v;
            lmax = fmaxf(lmax, v);
        }
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, off));
        }
        float lsum = 0.0f;
        for (int c = 0, k = lane; k < N; k += 32, ++c) {
            float e = expf(vreg[c] - lmax);
            vreg[c] = e;
            lsum += e;
        }
        lsum = fmaxf(warp_sum(lsum), 1e-20f);
        for (int c = 0, k = lane; k < np; k += 32, ++c) {
            row_ptr[k] = (k < N) ? f32_to_bf16_dev(vreg[c] / lsum) : 0;
        }
    } else {
        float lmax = -1e30f;
        for (int k = lane; k < N; k += 32) {
            float v = bf16_to_f32_dev(row_ptr[k]) + bf16_to_f32_dev(tb_row[k]) + 1e9f * (m_row[k] - 1.0f);
            lmax = fmaxf(lmax, v);
        }
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, off));
        }
        float lsum = 0.0f;
        for (int k = lane; k < N; k += 32) {
            float v = bf16_to_f32_dev(row_ptr[k]) + bf16_to_f32_dev(tb_row[k]) + 1e9f * (m_row[k] - 1.0f);
            lsum += expf(v - lmax);
        }
        lsum = fmaxf(warp_sum(lsum), 1e-20f);
        for (int k = lane; k < np; k += 32) {
            if (k < N) {
                float v = bf16_to_f32_dev(row_ptr[k]) + bf16_to_f32_dev(tb_row[k]) + 1e9f * (m_row[k] - 1.0f);
                row_ptr[k] = f32_to_bf16_dev(expf(v - lmax) / lsum);
            } else {
                row_ptr[k] = 0;
            }
        }
    }
}

// Grid: dim3((np + 3) / 4, batch, 1), Block: 128 threads (4 warps, 1 (b, j) row per warp)
__global__ void triattn_softmax_to_bf16(
    const float* __restrict__ s_f32,          // [batch, np, np]
    const unsigned short* __restrict__ tb_pack, // [4, N, N]
    const float* __restrict__ mask_2d,        // [N, N]
    unsigned short* __restrict__ p_bf16,      // [batch, np, np]
    int N,
    int np,
    int i0,
    int batch
) {
    int b = blockIdx.y;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp_in_blk;
    if (b >= batch || j >= np) return;

    unsigned short* dst_row = p_bf16 + ((long long)b * np + j) * np;
    if (j >= N) {
        for (int k = lane; k < np; k += 32) dst_row[k] = 0;
        return;
    }

    int global_b = i0 * 4 + b;
    int i = global_b >> 2;
    int h = global_b & 3;
    const float* s_row = s_f32 + ((long long)b * np + j) * np;
    const unsigned short* tb_row = tb_pack + ((long long)h * N + j) * N;
    const float* m_row = mask_2d + (long long)i * N;

    float lmax = -1e30f;
    for (int k = lane; k < N; k += 32) {
        float v = s_row[k] + bf16_to_f32_dev(tb_row[k]) + 1e9f * (m_row[k] - 1.0f);
        lmax = fmaxf(lmax, v);
    }
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, off));
    }

    float lsum = 0.0f;
    for (int k = lane; k < N; k += 32) {
        float v = s_row[k] + bf16_to_f32_dev(tb_row[k]) + 1e9f * (m_row[k] - 1.0f);
        lsum += expf(v - lmax);
    }
    lsum = fmaxf(warp_sum(lsum), 1e-20f);

    for (int k = lane; k < np; k += 32) {
        if (k < N) {
            float v = s_row[k] + bf16_to_f32_dev(tb_row[k]) + 1e9f * (m_row[k] - 1.0f);
            dst_row[k] = f32_to_bf16_dev(expf(v - lmax) / lsum);
        } else {
            dst_row[k] = 0;
        }
    }
}

__global__ void triattn_unpermute_gate_bf16(
    const unsigned short* __restrict__ o_pack, // [4*N, np, 32]
    const unsigned short* __restrict__ qkvgb,  // [N, N, 516]
    unsigned short* __restrict__ out_bf16,     // [N, N, 128]
    int N,
    int np
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * N * 128;
    if (idx < total) {
        int hd = (int)(idx & 127);
        int h = hd >> 5;
        int d = hd & 31;
        long long ij = idx >> 7;
        int j = (int)(ij % N);
        int i = (int)(ij / N);
        float o = bf16_to_f32_dev(o_pack[(((long long)i * 4 + h) * np + j) * 32 + d]);
        float g = sigmoid_dev(bf16_to_f32_dev(qkvgb[ij * 516 + 384 + hd]));
        out_bf16[idx] = f32_to_bf16_dev(o * g);
    }
}

__global__ void flash_tri_attn_f32(
    const float* __restrict__ qkvgb,
    const float* __restrict__ mask_2d,
    float* __restrict__ out_f32,
    int N
) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.z * 8 + warp_id;

    __shared__ float sm_k[32][33];
    __shared__ float sm_v[32][33];
    __shared__ float sm_tb[8][33];
    __shared__ float sm_mask[32];

    const float scale = 0.17677669529663689f;
    float q_val = 0.0f;
    if (j < N) {
        long long q_base = ((long long)i * N + j) * 516;
        q_val = qkvgb[q_base + h * 32 + lane] * scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int k_base = 0; k_base < N; k_base += 32) {
        for (int r = warp_id; r < 32; r += 8) {
            int k = k_base + r;
            if (k < N) {
                long long kv_base = ((long long)i * N + k) * 516;
                sm_k[r][lane] = qkvgb[kv_base + 128 + h * 32 + lane];
                sm_v[r][lane] = qkvgb[kv_base + 256 + h * 32 + lane];
                if (lane == 0) {
                    float mk = mask_2d[(long long)i * N + k];
                    sm_mask[r] = 1e9f * (mk - 1.0f);
                }
            } else {
                sm_k[r][lane] = 0.0f;
                sm_v[r][lane] = 0.0f;
                if (lane == 0) sm_mask[r] = -1e9f;
            }
        }
        // Coalesced preload of 32 tri_bias values per warp (1 per lane)!
        int k_lane = k_base + lane;
        sm_tb[warp_id][lane] = (j < N && k_lane < N)
            ? qkvgb[((long long)j * N + k_lane) * 516 + 512 + h]
            : 0.0f;
        __syncthreads();

        if (j < N) {
            int t_end = (N - k_base) < 32 ? (N - k_base) : 32;
            for (int t = 0; t < t_end; ++t) {
                float dot = warp_sum(q_val * sm_k[t][lane]);
                float score = dot + sm_tb[warp_id][t] + sm_mask[t];

                float m_new = fmaxf(m_max, score);
                float alpha = expf(m_max - m_new);
                float beta_w = expf(score - m_new);
                l_sum = l_sum * alpha + beta_w;
                acc = acc * alpha + beta_w * sm_v[t][lane];
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (j < N) {
        long long g_base = ((long long)i * N + j) * 516;
        float g = sigmoid_dev(qkvgb[g_base + 384 + h * 32 + lane]);
        float o = (acc / fmaxf(l_sum, 1e-20f)) * g;
        out_f32[((long long)i * N + j) * 128 + h * 32 + lane] = o;
    }
}

// ---------------------------------------------------------------------------
// 6. Token / Atom-Window AttentionPairBias (FP32, D <= 32, e.g. D=24 or D=32)
// ---------------------------------------------------------------------------
// q: [B, Q_len, H*D], k: [B, K_len, H*D], v: [B, K_len, H*D],
// g_raw: [B, Q_len, H*D], pair_bias: [B, Q_len, K_len, H] (row-major before rearrange!),
// key_mask: [B, K_len] (1.0 valid, 0.0 pad).
// Grid: dim3(B, H, (Q_len + 3) / 4), Block: 128 threads (4 warps, 1 query per warp)
__global__ void attn_pair_bias_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g_raw,
    const float* __restrict__ pair_bias_bqkh,
    const float* __restrict__ key_mask,
    float* __restrict__ out_gated,
    int B,
    int Q_len,
    int K_len,
    int H,
    int D,
    float scale,
    float inf_val
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qi = blockIdx.z * 4 + warp_id;
    int HD = H * D;

    if (qi >= Q_len) return;

    float q_val = (lane < D) ? q[((long long)b * Q_len + qi) * HD + h * D + lane] : 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int kj = 0; kj < K_len; ++kj) {
        float k_val = (lane < D) ? k[((long long)b * K_len + kj) * HD + h * D + lane] : 0.0f;
        float v_val = (lane < D) ? v[((long long)b * K_len + kj) * HD + h * D + lane] : 0.0f;
        float dot = warp_sum(q_val * k_val) * scale;
        float pb = pair_bias_bqkh[(((long long)b * Q_len + qi) * K_len + kj) * H + h];
        float km = key_mask[(long long)b * K_len + kj];
        float score = dot + pb + (1.0f - km) * (-inf_val);

        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta_w = expf(score - m_new);
        l_sum = l_sum * alpha + beta_w;
        acc = acc * alpha + beta_w * v_val;
        m_max = m_new;
    }

    if (lane < D) {
        long long out_idx = ((long long)b * Q_len + qi) * HD + h * D + lane;
        float g = sigmoid_dev(g_raw[out_idx]);
        out_gated[out_idx] = (acc / fmaxf(l_sum, 1e-20f)) * g;
    }
}

// ---------------------------------------------------------------------------
// 7. MSA Module Kernels (Zero one-hot expansion, PairWeightedAveraging, OPM)
// ---------------------------------------------------------------------------

// Builds m_init[S, N, 64] (BF16) directly from integer msa[S, N] + 3 scalar features + s_proj[N, 64]!
// w_msa has shape [64, 36] (BF16 or FP32 -> passed as FP32 [64, 36]).
__global__ void build_msa_init_bf16(
    const long long* __restrict__ msa_tokens,   // [S, N]
    const unsigned char* __restrict__ has_del,  // [S, N] bool
    const float* __restrict__ del_val,          // [S, N]
    const float* __restrict__ msa_paired,       // [S, N]
    const float* __restrict__ w_msa,            // [64, 36]
    const unsigned short* __restrict__ s_proj,  // [N, 64] BF16
    unsigned short* __restrict__ m_out,         // [S, N, 64] BF16
    int S,
    int N
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)S * N * 64;
    if (idx < total) {
        int c = (int)(idx & 63);
        long long sn = idx >> 6;
        int n = (int)(sn % N);
        int tok = (int)msa_tokens[sn];
        float hd = has_del[sn] ? 1.0f : 0.0f;
        float dv = del_val[sn];
        float mp = msa_paired[sn];

        const float* wc = w_msa + c * 36;
        float val = ((tok >= 0 && tok < 33) ? wc[tok] : 0.0f)
                  + hd * wc[33]
                  + dv * wc[34]
                  + mp * wc[35];
        // Match BF16 Linear output addition: bf16(msa_proj) + bf16(s_proj)
        float m_bf = bf16_to_f32_dev(f32_to_bf16_dev(val));
        float s_bf = bf16_to_f32_dev(s_proj[(long long)n * 64 + c]);
        m_out[idx] = f32_to_bf16_dev(m_bf + s_bf);
    }
}

// b_in: [N, N, 8] BF16, pair_mask: [N, N] FP32 -> w_out: [8, N, N] BF16 (softmax over j, FP32 internal)
// Grid: dim3(N, 8), Block: 32 threads (1 warp per (i, h))
__global__ void pwa_softmax_bf16(
    const unsigned short* __restrict__ b_in,
    const float* __restrict__ pair_mask,
    unsigned short* __restrict__ w_out,
    int N
) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (i >= N || h >= 8) return;

    float local_max = -1e30f;
    for (int j = lane; j < N; j += 32) {
        float b = bf16_to_f32_dev(b_in[((long long)i * N + j) * 8 + h]);
        float m = pair_mask[(long long)i * N + j];
        float v = b + (1.0f - m) * (-1e6f);
        local_max = fmaxf(local_max, v);
    }
    // Warp max
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }

    float local_sum = 0.0f;
    for (int j = lane; j < N; j += 32) {
        float b = bf16_to_f32_dev(b_in[((long long)i * N + j) * 8 + h]);
        float m = pair_mask[(long long)i * N + j];
        float v = b + (1.0f - m) * (-1e6f);
        local_sum += expf(v - local_max);
    }
    local_sum = fmaxf(warp_sum(local_sum), 1e-20f);

    unsigned short* dst = w_out + ((long long)h * N + i) * N;
    for (int j = lane; j < N; j += 32) {
        float b = bf16_to_f32_dev(b_in[((long long)i * N + j) * 8 + h]);
        float m = pair_mask[(long long)i * N + j];
        float v = b + (1.0f - m) * (-1e6f);
        dst[j] = f32_to_bf16_dev(expf(v - local_max) / local_sum);
    }
}

// Permute vg_in[S, N, 512] (first 256 is V [8, 32], next 256 is G [8, 32]) -> V_perm[8, N, S*32] BF16
__global__ void pwa_permute_v_bf16(
    const unsigned short* __restrict__ vg_in,
    unsigned short* __restrict__ v_perm,
    int S,
    int N
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)S * N * 256;
    if (idx < total) {
        int hd = (int)(idx & 255);
        int h = hd >> 5;
        int d = hd & 31;
        long long sn = idx >> 8;
        int j = (int)(sn % N);
        int s = (int)(sn / N);
        long long dst_idx = (((long long)h * N + j) * S + s) * 32 + d;
        v_perm[dst_idx] = vg_in[sn * 512 + hd];
    }
}

// Unpermute O_perm[8, N, S*32] BF16 and multiply by sigmoid(G) from vg_in[S, N, 256..512] -> GO[S, N, 256] BF16
__global__ void pwa_unpermute_gate_bf16(
    const unsigned short* __restrict__ o_perm,
    const unsigned short* __restrict__ vg_in,
    unsigned short* __restrict__ go_out,
    int S,
    int N
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)S * N * 256;
    if (idx < total) {
        int hd = (int)(idx & 255);
        int h = hd >> 5;
        int d = hd & 31;
        long long sn = idx >> 8;
        int i = (int)(sn % N);
        int s = (int)(sn / N);
        long long src_idx = (((long long)h * N + i) * S + s) * 32 + d;
        float o = bf16_to_f32_dev(o_perm[src_idx]);
        float g = sigmoid_dev(bf16_to_f32_dev(vg_in[sn * 512 + 256 + hd]));
        go_out[idx] = f32_to_bf16_dev(g * o);
    }
}

// OuterProductMean: ab_in[S, N, 64] BF16 + msa_mask[S, N] FP32 -> A_f32[S, N*32], B_f32[S, N*32]
__global__ void opm_split_mask_bf16_to_f32(
    const unsigned short* __restrict__ ab_in,
    const float* __restrict__ msa_mask,
    float* __restrict__ a_out,
    float* __restrict__ b_out,
    int S,
    int N
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)S * N * 32;
    if (idx < total) {
        int c = (int)(idx & 31);
        long long sn = idx >> 5;
        float m = msa_mask[sn];
        a_out[idx] = bf16_to_f32_dev(ab_in[sn * 64 + c]) * m;
        b_out[idx] = bf16_to_f32_dev(ab_in[sn * 64 + 32 + c]) * m;
    }
}

// OuterProductMean: z_raw[(N*32), (N*32)] FP32 (layout [i, c, j, d]) / clamp(num_mask[i, j], 1.0) -> z_flat[N*N, 1024] BF16
__global__ void opm_reshape_norm_to_bf16(
    const float* __restrict__ z_raw,
    const float* __restrict__ num_mask, // [N, N]
    unsigned short* __restrict__ z_flat,
    int N
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * N * 1024;
    if (idx < total) {
        int cd = (int)(idx & 1023);
        int c = cd >> 5;
        int d = cd & 31;
        long long ij = idx >> 10;
        int j = (int)(ij % N);
        int i = (int)(ij / N);
        float denom = fmaxf(num_mask[ij], 1.0f);
        long long raw_idx = ((long long)(i * 32 + c) * (N * 32)) + (j * 32 + d);
        z_flat[idx] = f32_to_bf16_dev(z_raw[raw_idx] / denom);
    }
}

// Fused 2D transpose (j*N + i -> i*N + j) + 1-warp LayerNorm F32 -> BF16 (D <= 512)
__global__ void layernorm_transpose_f32_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    unsigned short* __restrict__ y,
    int N,
    int D,
    float eps
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int NN = N * N;
    if (row >= NN) return;
    int lane = threadIdx.x & 31;
    int i = row / N;
    int j = row % N;
    const float* xr = x + ((long long)j * N + i) * D;
    unsigned short* yr = y + (long long)row * D;

    float reg[16];
    float sum = 0.0f;
    for (int k = 0, c = lane; c < D; c += 32, ++k) {
        float v = xr[c];
        reg[k] = v;
        sum += v;
    }
    float mean = warp_sum(sum) / (float)D;
    float var_sum = 0.0f;
    for (int k = 0, c = lane; c < D; c += 32, ++k) {
        float d = reg[k] - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(warp_sum(var_sum) / (float)D + eps);
    for (int k = 0, c = lane; c < D; c += 32, ++k) {
        float v = (reg[k] - mean) * inv_std;
        if (gamma) v *= gamma[c];
        if (beta) v += beta[c];
        yr[c] = f32_to_bf16_dev(v);
    }
}

// Reads g_out from pgg_in[rc * 640 + 512 + d] and adds sigmoid(g_out) * pv_out[idx] into dst_z_f32[idx]
__global__ void gated_residual_add_trimul_bf16(
    float* __restrict__ dst_z,
    const unsigned short* __restrict__ pgg_in,
    const unsigned short* __restrict__ pv_out,
    long long NN,
    int D // 128
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = NN * D;
    if (idx < total) {
        long long rc = idx / D;
        int d = (int)(idx % D);
        float g = sigmoid_dev(bf16_to_f32_dev(pgg_in[rc * (5 * D) + 4 * D + d]));
        float v = bf16_to_f32_dev(pv_out[idx]);
        dst_z[idx] += g * v;
    }
}

// Affinity GPU helpers (eliminate all 26 MB PCIe GPU<->CPU round-trips in AffinityModule!)
__global__ void mul_mask_2d_f32(
    const float* __restrict__ src_z,
    const float* __restrict__ mask_2d,
    float* __restrict__ dst_z,
    long long NN,
    int D
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < NN * D) {
        dst_z[idx] = src_z[idx] * mask_2d[idx / D];
    }
}

__global__ void cat_128_128_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out_256,
    long long NN
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < NN * 256) {
        long long ij = idx >> 8;
        int c = (int)(idx & 255);
        out_256[idx] = (c < 128) ? a[(ij << 7) + c] : b[(ij << 7) + (c - 128)];
    }
}

// 128 blocks (1 block of 256 threads per channel c in 0..128) reduces z_final[NN, 128] * pool_mask[NN] / denom -> g_out[128]
__global__ void masked_pool_128_f32(
    const float* __restrict__ z_final,
    const float* __restrict__ pool_mask,
    float* __restrict__ g_out,
    int NN,
    float denom
) {
    int c = blockIdx.x;
    if (c >= 128) return;
    float sum = 0.0f;
    for (int ij = threadIdx.x; ij < NN; ij += blockDim.x) {
        float m = pool_mask[ij];
        if (m != 0.0f) {
            sum += z_final[((long long)ij << 7) + c] * m;
        }
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum = warp_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    float total = (threadIdx.x < 8) ? smem[lane] : 0.0f;
    if (wid == 0) total = warp_sum(total);
    if (threadIdx.x == 0) g_out[c] = total / denom;
}

} // extern "C"

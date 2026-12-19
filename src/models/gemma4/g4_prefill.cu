// src/models/gemma4/g4_prefill.cu - Queue 10 Milestone 5 (M5):
// Standalone Chunked Batched Prefill Engine for Gemma 4 26B-A4B.
#include "g4_prefill.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "slender/prefill/gemm.hpp"
#include "slender/prefill/moe_mmq.hpp"

#include "g4_prefill_attn.hpp"

namespace slender::models::gemma4 {

namespace {

constexpr int kMmqGroup = 8;          // matches half of G4Tier's 16-slab staging buffer
constexpr size_t kMmqTail = 4096;     // zeroed tail after each MMQ group buffer (over-read safety)
constexpr size_t kAlign = 256;

inline size_t align_up(size_t v, size_t a = kAlign) { return (v + a - 1) / a * a; }

inline size_t row_bytes_ggml(int type, int cols) {
    switch (type) {
    case gpu::T_F32:  return (size_t) cols * 4u;
    case gpu::T_F16:
    case gpu::T_BF16: return (size_t) cols * 2u;
    case 2:           return (size_t) (cols / 32) * 18u;    // Q4_0
    case 3:           return (size_t) (cols / 32) * 20u;    // Q4_1
    case 6:           return (size_t) (cols / 32) * 22u;    // Q5_0
    case gpu::T_Q5_1: return (size_t) (cols / 32) * 24u;    // Q5_1
    case gpu::T_Q8_0: return (size_t) (cols / 32) * 34u;    // Q8_0
    case 10:          return (size_t) (cols / 256) * 84u;   // Q2_K
    case 11:          return (size_t) (cols / 256) * 110u;  // Q3_K
    case gpu::T_Q4_K: return (size_t) (cols / 256) * 144u;  // Q4_K
    case 13:          return (size_t) (cols / 256) * 176u;  // Q5_K
    case gpu::T_Q6_K: return (size_t) (cols / 256) * 210u;  // Q6_K
    default:
        if (slender::prefill::mmq::built()) {
            return slender::prefill::mmq::matrix_bytes(type, 1, cols);
        }
        return 0;
    }
}

inline bool ck_cuda(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("g4_prefill: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

/// Exact FP32 GEMM `Y[T, N_out] = X[T, K_in] * W[N_out, K_in]^T` (used only for the small F32 router `gate_inp`
/// `[2816 -> 128]`), eliminating the redundant second `cublasHandle_t` (~16-32 MiB VRAM saved).
__global__ void __launch_bounds__(256) k_prefill_f32_gemm_nt(const float* __restrict__ X, const float* __restrict__ W,
                                                             float* __restrict__ Y, int T, int N_out, int K_in) {
    constexpr int BM = 32, BN = 32, BK = 16;
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];
    const int tx = (int) threadIdx.x;   // 0..15
    const int ty = (int) threadIdx.y;   // 0..15
    const int tid = ty * 16 + tx;       // 0..255
    const int m0 = (int) blockIdx.y * BM;
    const int n0 = (int) blockIdx.x * BN;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    const int lr = tid >> 4;            // 0..15 -> k offset in tile
    const int lc = tid & 15;            // 0..15 -> m/n half-tile index
    for (int k0 = 0; k0 < K_in; k0 += BK) {
        const int gk = k0 + lr;
        const int gm0 = m0 + lc;
        const int gm1 = m0 + lc + 16;
        const int gn0 = n0 + lc;
        const int gn1 = n0 + lc + 16;
        As[lr][lc]      = (gk < K_in && gm0 < T)     ? X[(size_t) gm0 * (size_t) K_in + (size_t) gk] : 0.0f;
        As[lr][lc + 16] = (gk < K_in && gm1 < T)     ? X[(size_t) gm1 * (size_t) K_in + (size_t) gk] : 0.0f;
        Bs[lr][lc]      = (gk < K_in && gn0 < N_out) ? W[(size_t) gn0 * (size_t) K_in + (size_t) gk] : 0.0f;
        Bs[lr][lc + 16] = (gk < K_in && gn1 < N_out) ? W[(size_t) gn1 * (size_t) K_in + (size_t) gk] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float a0 = As[k][ty];
            const float a1 = As[k][ty + 16];
            const float b0 = Bs[k][tx];
            const float b1 = Bs[k][tx + 16];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }
    const int r0 = m0 + ty, r1 = m0 + ty + 16;
    const int c0 = n0 + tx, c1 = n0 + tx + 16;
    if (r0 < T && c0 < N_out) Y[(size_t) r0 * (size_t) N_out + (size_t) c0] = acc00;
    if (r0 < T && c1 < N_out) Y[(size_t) r0 * (size_t) N_out + (size_t) c1] = acc01;
    if (r1 < T && c0 < N_out) Y[(size_t) r1 * (size_t) N_out + (size_t) c0] = acc10;
    if (r1 < T && c1 < N_out) Y[(size_t) r1 * (size_t) N_out + (size_t) c1] = acc11;
}

// ---------------------------------------------------------------------------------------------------- device helpers

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float ld_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return (uint16_t) ((u >> 16) | 0x0040u);
    }
    const uint32_t rb = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + rb) >> 16);
}

// ---------------------------------------------------------------------------------------------------- batch kernels

__global__ void k_batch_embed_rows_bp422(const uint8_t* __restrict__ w, int N, int n_out,
                                         const int32_t* __restrict__ toks, int n_tok,
                                         float scale, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (t >= n_tok || i >= N) return;
    const int nb = N >> 5;
    const int blk = i >> 5;
    const int l = i & 31;
    const int sub = l >> 2;
    const int j = l & 3;
    const size_t total_blk = (size_t) n_out * (size_t) nb;
    const size_t rb = (size_t) toks[t] * (size_t) nb + (size_t) blk;
    const uint8_t* p0 = w + rb * 26u;
    const uint16_t d_u16 = *reinterpret_cast<const uint16_t*>(p0);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p0 + 2 + sub * 2);
    const uint8_t mid = p0[18 + sub];
    const uint8_t lo = (w + total_blk * 26u)[rb * 8u + (size_t) sub];
    const uint8_t q_u8 = (uint8_t) ((((hi >> (4 * j)) & 0xFu) << 4) | (((mid >> (2 * j)) & 0x3u) << 2) |
                                    ((lo >> (2 * j)) & 0x3u));
    out[(size_t) t * (size_t) N + (size_t) i] =
        __half2float(__ushort_as_half(d_u16)) * (float) (int8_t) q_u8 * scale;
}

/// Gather `n_tok` rows of `embd` (scaled by `sqrt(N)`) into `out[n_tok, N]`.
template <int T>
__global__ void k_batch_embed_rows(const uint8_t* __restrict__ w, size_t row_bytes,
                                   const int32_t* __restrict__ toks, int n_tok, int N,
                                   float scale, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (t >= n_tok || i >= N) return;
    const uint8_t* r = w + (size_t) toks[t] * row_bytes;
    float val = 0.0f;
    if constexpr (T == gpu::T_F32) {
        val = reinterpret_cast<const float*>(r)[i];
    } else if constexpr (T == gpu::T_F16) {
        val = ld_f16(r + (size_t) i * 2u);
    } else if constexpr (T == gpu::T_BF16) {
        const uint16_t h = *reinterpret_cast<const uint16_t*>(r + (size_t) i * 2u);
        val = __uint_as_float((uint32_t) h << 16);
    } else if constexpr (T == gpu::T_Q8_0) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 34u;
        val = ld_f16(bp) * (float) reinterpret_cast<const int8_t*>(bp + 2)[l];
    } else if constexpr (T == gpu::T_Q5_1) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 24u;
        const float d = ld_f16(bp), m = ld_f16(bp + 2);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(bp + 4);
        const int j = l & 15;
        const uint8_t qs = bp[8 + j];
        const int q = (l < 16) ? ((qs & 0x0F) | (((qh >> j) << 4) & 0x10))
                               : ((qs >> 4) | ((qh >> (j + 12)) & 0x10));
        val = (float) q * d + m;
    } else if constexpr (T == gpu::T_Q4_K) {
        const int sb = i >> 8;
        const int rem = i & 255;
        const int j = rem >> 5;
        const int l = rem & 31;
        const uint8_t* bp = r + (size_t) sb * 144u;
        const float d = ld_f16(bp), dmin = ld_f16(bp + 2);
        int sc, m;
        scale_min_k4(j, bp + 4, sc, m);
        const uint8_t qs = bp[16 + 32 * (j >> 1) + l];
        const int q = (j & 1) ? (qs >> 4) : (qs & 0xF);
        val = (d * (float) sc) * (float) q - (dmin * (float) m);
    } else if constexpr (T == gpu::T_Q6_K) {
        const int sb = i >> 8;
        const int rem = i & 255;
        const int j = rem >> 5;
        const int l = rem & 31;
        const int n2 = j >> 2;
        const int r4 = j & 3;
        const uint8_t* bp = r + (size_t) sb * 210u;
        const uint8_t* ql = bp + 64 * n2;
        const uint8_t* qh = bp + 128 + 32 * n2;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192) + 8 * n2;
        const float d = ld_f16(bp + 208);
        const int is = l >> 4;
        int q;
        if (r4 == 0)      q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        else if (r4 == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        else if (r4 == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else              q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        val = d * (float) sc[is + 2 * r4] * (float) (q - 32);
    }
    out[(size_t) t * (size_t) N + (size_t) i] = val * scale;
}

/// Fused batch RMSNorm -> FP16 (and optional FP32 output when `y32 != nullptr`).
__global__ void k_batch_rms_f16(const float* __restrict__ x, const float* __restrict__ w,
                                __half* __restrict__ y16, float* __restrict__ y32,
                                int N, float eps) {
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row = (size_t) blockIdx.x * (size_t) N;
    const float* xr = x + row;
    __half* y16r = y16 + row;
    float* y32r = y32 ? (y32 + row) : nullptr;

    float s = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = xr[i];
        s = fmaf(v, v, s);
    }
    s = warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r = s_inv;
    for (int i = tid; i < N; i += 256) {
        const float v = xr[i] * r * w[i];
        y16r[i] = __float2half_rn(v);
        if (y32r) y32r[i] = v;
    }
}

/// In-place batch RMSNorm on FP32 `[T, N]`.
__global__ void k_batch_rms_inplace(float* __restrict__ y, const float* __restrict__ w, int N, float eps) {
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* yr = y + (size_t) blockIdx.x * (size_t) N;

    float s = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = yr[i];
        s = fmaf(v, v, s);
    }
    s = warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r = s_inv;
    for (int i = tid; i < N; i += 256) {
        yr[i] = yr[i] * r * w[i];
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

__global__ void k_f32_to_bf16(const float* __restrict__ x, uint16_t* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (i < n) y[i] = f32_to_bf16_rn(x[i]);
}

__global__ void k_f16_to_bf16(const __half* __restrict__ x, uint16_t* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (i < n) y[i] = f32_to_bf16_rn(__half2float(x[i]));
}

/// Fused post-attention norm + residual + dense FFN / router / MoE pre-norms for all T tokens.
__global__ void k_batch_post_attn_pre_ffn(
    const float* __restrict__ x, const float* __restrict__ y,
    const float* __restrict__ post_attn_norm, const float* __restrict__ ffn_norm,
    const float* __restrict__ gate_inp_scale, const float* __restrict__ pre_ffw_norm_2,
    float* __restrict__ x1, __half* __restrict__ h16, float* __restrict__ h32,
    float* __restrict__ rt, float* __restrict__ he, int N, float eps) {
    extern __shared__ float sx1[];
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row = (size_t) blockIdx.x * (size_t) N;

    const float* xr = x + row;
    const float* yr = y + row;
    float* x1r = x1 + row;
    __half* h16r = h16 + row;
    float* h32r = h32 ? (h32 + row) : nullptr;
    float* rtr = rt + row;
    float* her = he + row;

    float sy = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = yr[i];
        sy = fmaf(v, v, sy);
    }
    sy = warp_sum(sy);
    if (lane == 0) sh[warp] = sy;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float ry = s_inv;

    float sx = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = xr[i] + yr[i] * ry * post_attn_norm[i];
        x1r[i] = v;
        sx1[i] = v;
        sx = fmaf(v, v, sx);
    }
    sx = warp_sum(sx);
    if (lane == 0) sh[warp] = sx;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float rx1 = s_inv;
    const float inv_sqrt_n = rsqrtf((float) N);
    for (int i = tid; i < N; i += 256) {
        const float vn = sx1[i] * rx1;
        const float hv = vn * ffn_norm[i];
        h16r[i] = __float2half_rn(hv);
        if (h32r) h32r[i] = hv;
        rtr[i] = (vn * inv_sqrt_n) * gate_inp_scale[i];
        her[i] = vn * pre_ffw_norm_2[i];
    }
}

/// Fused dense GeGLU (`gelu_tanh(g) * u`) -> FP16 (and optional FP32).
__global__ void k_batch_gelu_mul_f16(const float* __restrict__ g, const float* __restrict__ u,
                                     __half* __restrict__ h16, float* __restrict__ h32, size_t n) {
    const size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (i < n) {
        const float v = gelu_tanh(g[i]) * u[i];
        h16[i] = __float2half_rn(v);
        if (h32) h32[i] = v;
    }
}

/// Batched Gemma 4 router: 1 warp per token (4 warps/CTA), FP64 softmax sum, deterministic lowest-id tie-break,
/// top-k renormalization * `down_scale[id]`.
__global__ void k_batch_router_topk(const float* __restrict__ logits, const float* __restrict__ down_scale,
                                    int32_t* __restrict__ ids, float* __restrict__ wts,
                                    int T, int n_expert, int top_k) {
    const int warp_in_cta = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int t = (int) blockIdx.x * 4 + warp_in_cta;
    if (t >= T) return;

    const float* rl = logits + (size_t) t * (size_t) n_expert;
    int32_t* out_ids = ids + (size_t) t * (size_t) top_k;
    float* out_wts = wts + (size_t) t * (size_t) top_k;

    const int i0 = lane;
    const int i1 = lane + 32;
    const int i2 = lane + 64;
    const int i3 = lane + 96;
    float v0 = i0 < n_expert ? rl[i0] : -INFINITY;
    float v1 = i1 < n_expert ? rl[i1] : -INFINITY;
    float v2 = i2 < n_expert ? rl[i2] : -INFINITY;
    float v3 = i3 < n_expert ? rl[i3] : -INFINITY;

    float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    v0 = i0 < n_expert ? (float) exp((double) (v0 - mx)) : 0.0f;
    v1 = i1 < n_expert ? (float) exp((double) (v1 - mx)) : 0.0f;
    v2 = i2 < n_expert ? (float) exp((double) (v2 - mx)) : 0.0f;
    v3 = i3 < n_expert ? (float) exp((double) (v3 - mx)) : 0.0f;

    const double sd = warp_sum_f64(((double) v0 + (double) v1) + ((double) v2 + (double) v3));

    v0 = i0 < n_expert ? (float) ((double) v0 / sd) : -INFINITY;
    v1 = i1 < n_expert ? (float) ((double) v1 / sd) : -INFINITY;
    v2 = i2 < n_expert ? (float) ((double) v2 / sd) : -INFINITY;
    v3 = i3 < n_expert ? (float) ((double) v3 / sd) : -INFINITY;

    __shared__ float sh_p[4][kMaxTopK];
    __shared__ int32_t sh_id[4][kMaxTopK];

    for (int r = 0; r < top_k; ++r) {
        float bv = v0;
        int bi = i0;
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
        if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi == i0)      v0 = -INFINITY;
        else if (bi == i1) v1 = -INFINITY;
        else if (bi == i2) v2 = -INFINITY;
        else if (bi == i3) v3 = -INFINITY;
        if (lane == 0) {
            sh_p[warp_in_cta][r] = bv;
            sh_id[warp_in_cta][r] = bi;
        }
    }
    __syncwarp();
    if (lane == 0) {
        float ws = 0.0f;
        for (int r = 0; r < top_k; ++r) ws += sh_p[warp_in_cta][r];
        for (int r = 0; r < top_k; ++r) {
            const int32_t id = sh_id[warp_in_cta][r];
            out_ids[r] = id;
            out_wts[r] = (sh_p[warp_in_cta][r] / ws) * down_scale[id];
        }
    }
}

/// Single-block counting sort over all `T * K` pairs into `inv_order[expert_id]` buckets
/// (resident buckets `0 .. n_res - 1` contiguous first, cold buckets `n_res .. E - 1` contiguous next).
__global__ void k_batch_expert_sort(const int32_t* __restrict__ ids, const float* __restrict__ wts,
                                    const int32_t* __restrict__ inv_order,
                                    int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
                                    int32_t* __restrict__ src_tok, int32_t* __restrict__ slot,
                                    float* __restrict__ row_wt, int T, int K, int E) {
    __shared__ int32_t sh_cnt[kMaxExperts];
    __shared__ int32_t sh_off[kMaxExperts + 1];
    __shared__ int32_t sh_cur[kMaxExperts];
    const int tid = (int) threadIdx.x;
    const int n_pairs = T * K;

    if (tid < E) sh_cnt[tid] = 0;
    __syncthreads();

    for (int p = tid; p < n_pairs; p += 256) {
        const int b = inv_order[ids[p]];
        atomicAdd(&sh_cnt[b], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int b = 0; b < E; ++b) {
            sh_off[b] = sum;
            sh_cur[b] = sum;
            sum += sh_cnt[b];
        }
        sh_off[E] = sum;
    }
    __syncthreads();

    if (tid < E) counts[tid] = sh_cnt[tid];
    if (tid <= E) offsets[tid] = sh_off[tid];

    for (int p = tid; p < n_pairs; p += 256) {
        const int b = inv_order[ids[p]];
        const int r = atomicAdd(&sh_cur[b], 1);
        src_tok[r] = p / K;
        slot[p] = r;
        row_wt[r] = wts[p];
    }
}

/// Gather FP32 `he[T, N]` into expert-sorted FP16 `xs16[n_rows, N]` (used by FP16 TC MoE fallback).
__global__ void k_gather_rows_f16(const float* __restrict__ he, const int32_t* __restrict__ src_tok,
                                  __half* __restrict__ xs16, int n_rows, int N) {
    const int r = (int) blockIdx.x;
    if (r >= n_rows) return;
    const float* src = he + (size_t) src_tok[r] * (size_t) N;
    __half* dst = xs16 + (size_t) r * (size_t) N;
    for (int i = (int) threadIdx.x; i < N; i += 256) {
        dst[i] = __float2half_rn(src[i]);
    }
}

/// Expert split GeGLU (`gate[0..FE)` followed by `up[0..FE)`) -> FP32 (for MMQ down quantizer).
__global__ void k_batch_geglu_f32(const float* __restrict__ gu, float* __restrict__ h, int nr, int FE) {
    const size_t total = (size_t) nr * (size_t) FE;
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (idx >= total) return;
    const size_t r = idx / (size_t) FE;
    const size_t k = idx - r * (size_t) FE;
    const float* row = gu + r * (size_t) (2 * FE);
    h[idx] = gelu_tanh(row[k]) * row[(size_t) FE + k];
}

/// Expert split GeGLU -> FP16 (for FP16 TC MoE fallback).
__global__ void k_batch_geglu_f16(const float* __restrict__ gu, __half* __restrict__ h16, int nr, int FE) {
    const size_t total = (size_t) nr * (size_t) FE;
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (idx >= total) return;
    const size_t r = idx / (size_t) FE;
    const size_t k = idx - r * (size_t) FE;
    const float* row = gu + r * (size_t) (2 * FE);
    h16[idx] = __float2half_rn(gelu_tanh(row[k]) * row[(size_t) FE + k]);
}

__global__ void k_iota_sub(int32_t* __restrict__ dst, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) dst[i] = i;
}

/// Weighted scatter-add of expert outputs `dm[nr, N]` into `my[T, N]`.
__global__ void k_scatter_add_weighted(const float* __restrict__ dm, const int32_t* __restrict__ src_tok,
                                       const float* __restrict__ row_wt, float* __restrict__ my,
                                       int nr, int N) {
    const int r = (int) blockIdx.x;
    if (r >= nr) return;
    const int tok = src_tok[r];
    const float w = row_wt[r];
    const float* src = dm + (size_t) r * (size_t) N;
    float* dst = my + (size_t) tok * (size_t) N;
    for (int i = (int) threadIdx.x; i < N; i += 256) {
        atomicAdd(&dst[i], w * src[i]);
    }
}

/// Fused post-MoE norm + add dense FFN + post-FFN norm + residual + layer output scale for all T tokens.
__global__ void k_batch_post_moe_combine(
    const float* __restrict__ x1, const float* __restrict__ dy, const float* __restrict__ my,
    const float* __restrict__ post_ffw_norm_2, const float* __restrict__ post_ffw_norm,
    const float* __restrict__ out_scale, float* __restrict__ x, int N, float eps) {
    extern __shared__ float sm[];
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row = (size_t) blockIdx.x * (size_t) N;

    const float* x1r = x1 + row;
    const float* dyr = dy + row;
    const float* myr = my + row;
    float* xr = x + row;

    float s_my = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = myr[i];
        s_my = fmaf(v, v, s_my);
    }
    s_my = warp_sum(s_my);
    if (lane == 0) sh[warp] = s_my;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r_my = s_inv;

    float s_y = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = dyr[i] + myr[i] * r_my * post_ffw_norm_2[i];
        sm[i] = v;
        s_y = fmaf(v, v, s_y);
    }
    s_y = warp_sum(s_y);
    if (lane == 0) sh[warp] = s_y;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r_y = s_inv;
    const float osc = out_scale[0];
    for (int i = tid; i < N; i += 256) {
        xr[i] = (x1r[i] + sm[i] * r_y * post_ffw_norm[i]) * osc;
    }
}

// ---------------------------------------------------------------------------------------------------- arena planner

struct ArenaLayout {
    int chunk_T = 0;
    int sub_T = 0;
    int group_cap = 0;
    size_t ws_bytes = 0;
    int64_t dequant_elems = 0;
    size_t total_bytes = 0;

    // Persistent across chunk (`d_x` is reused in-place for router `rt` and MoE accumulator `my`)
    size_t off_x = 0, off_x1 = 0, off_dy = 0, off_he = 0;
    size_t off_k16_full = 0;
    size_t off_cublas_ws = 0;
    size_t off_dequant = 0;
    // Metadata
    size_t off_toks = 0, off_rl = 0, off_ids = 0, off_wts = 0;
    size_t off_counts = 0, off_offsets = 0, off_src_tok = 0, off_slot = 0, off_row_wt = 0;
    size_t off_inv_order = 0, off_bounds = 0, off_ident = 0, off_gu_ids = 0;
    size_t max_bounds_ints = 0;

    // Shared phase arena base & sub-offsets (relative to `off_phase`)
    size_t off_phase = 0;
    // Phase A (Attention, sized to `sub_T`)
    size_t a_q = 0, a_k = 0, a_v = 0, a_att = 0, a_q16 = 0, a_k16_chunk = 0, a_v16_chunk = 0;
    size_t a_h16 = 0, a_h32 = 0, a_att16 = 0, a_y = 0;
    // Phase B (Dense FFN, sized to `sub_T`)
    size_t b_h16 = 0, b_h32 = 0, b_dg = 0, b_du = 0, b_dh16 = 0, b_dh32 = 0;
    // Phase C (MoE - MMQ, sized to `chunk_T` / `group_cap`)
    size_t c_xq = 0, c_grp_gu = 0, c_grp_d = 0, c_gu = 0, c_h = 0, c_hq = 0, c_dm = 0;
    // Phase C (MoE - FP16 fallback)
    size_t c_xs16 = 0, c_gu1 = 0, c_h16_1 = 0, c_dm1 = 0;
    // Optional BF16 activation conversion scratch (overlaps `off_phase` safely only when needed)
    size_t bf16_tmp = 0;
};

struct ActiveExpert {
    int expert_id = 0;
    int offset = 0;
    int count = 0;
};

ArenaLayout plan_layout(const G4PrefillModelView& mv, int chunk_T, int total_ctx_need,
                        int max_kv_global, int max_kv_d, int max_kv_non_keqv, int max_hd_non_keqv,
                        size_t max_gu_bytes, size_t max_d_bytes,
                        bool has_keqv, bool fused_keqv, bool any_mmq, bool any_f16_moe,
                        bool any_qkv_f32, bool any_ffn_gu_f32, bool any_ffn_dn_f32, bool any_bf16_dense,
                        size_t ws_bytes, int64_t dequant_elems, int min_sub_T = 1024) {
    ArenaLayout L{};
    L.chunk_T = chunk_T;
    const int sub_cap = (std::max)(1024, min_sub_T);
    L.sub_T = (std::min)(chunk_T, sub_cap);
    L.group_cap = (std::min)(chunk_T * mv.top_k, (std::max)(chunk_T, 1024));
    L.ws_bytes = ws_bytes;
    L.dequant_elems = dequant_elems;

    const int sub_T = L.sub_T;
    const int N = mv.N;
    const int K = mv.top_k;
    const int E = mv.n_expert;
    const int FE = mv.n_ff_exp;
    const int hd_max = (std::max)(mv.hd_full, mv.hd_swa);
    const int HDQ = mv.n_head * hd_max;
    const size_t n_pairs = (size_t) chunk_T * (size_t) K;

    size_t cur = 0;
    auto alloc = [&](size_t bytes) -> size_t {
        const size_t r = cur;
        cur += align_up(bytes);
        return r;
    };

    // 1. Persistent chunk tensors (4 buffers: `d_x` is reused in-place for router `rt` and MoE `my`)
    const size_t tn_f32 = (size_t) chunk_T * (size_t) N * sizeof(float);
    L.off_x = alloc(tn_f32);
    L.off_x1 = alloc(tn_f32);
    L.off_dy = alloc(tn_f32);
    L.off_he = alloc(tn_f32);

    if (has_keqv && !fused_keqv && max_kv_global > 0 && total_ctx_need > 0) {
        L.off_k16_full = alloc((size_t) max_kv_global * (size_t) total_ctx_need * (size_t) mv.hd_full * sizeof(__half));
    }
    L.off_cublas_ws = alloc(ws_bytes);
    L.off_dequant = alloc((size_t) dequant_elems * sizeof(uint16_t));

    // 2. Metadata
    L.off_toks = alloc((size_t) chunk_T * sizeof(int32_t));
    L.off_rl = alloc((size_t) chunk_T * (size_t) E * sizeof(float));
    L.off_ids = alloc(n_pairs * sizeof(int32_t));
    L.off_wts = alloc(n_pairs * sizeof(float));
    L.off_counts = alloc((size_t) E * sizeof(int32_t));
    L.off_offsets = alloc((size_t) (E + 1) * sizeof(int32_t));
    L.off_src_tok = alloc(n_pairs * sizeof(int32_t));
    L.off_slot = alloc(n_pairs * sizeof(int32_t));
    L.off_row_wt = alloc(n_pairs * sizeof(float));
    L.off_inv_order = alloc((size_t) mv.n_layers * (size_t) E * sizeof(int32_t));
    L.max_bounds_ints = (size_t) (4 * (E + 1) + 256);
    L.off_bounds = alloc(L.max_bounds_ints * sizeof(int32_t));
    L.off_ident = alloc((size_t) L.group_cap * sizeof(int32_t));
    L.off_gu_ids = alloc(n_pairs * sizeof(int32_t));

    // 3. Shared Phase Arena
    L.off_phase = cur;

    // ---- Phase B (Dense FFN, sized to `sub_T`)
    const size_t sub_y_bytes = align_up((size_t) sub_T * (size_t) N * sizeof(float));
    const size_t sub_h16_bytes = align_up((size_t) sub_T * (size_t) N * sizeof(__half));
    size_t pb = 0;
    L.b_h16 = pb;
    pb += sub_h16_bytes;
    L.b_dg = pb;
    pb += align_up((size_t) sub_T * (size_t) mv.n_ff * sizeof(float));
    L.b_du = pb;
    pb += align_up((size_t) sub_T * (size_t) mv.n_ff * sizeof(float));
    L.b_dh16 = pb;
    pb += align_up((size_t) sub_T * (size_t) mv.n_ff * sizeof(__half));
    if (any_ffn_dn_f32) {
        L.b_dh32 = pb;
        pb += align_up((size_t) sub_T * (size_t) mv.n_ff * sizeof(float));
    }

    // ---- Phase A (Attention, sized to `sub_T`, compact lifetime-disjoint overlay):
    //   Steps 1-2: `a_h16`/`a_h32` at [q+2kv, ...) -> `a_q, a_k, a_v` at [0, q+2kv)
    //   Step 3a:   `a_q, a_k, a_v` [0, q+2kv) -> `a_q16, a_k16_chunk, a_v16_chunk` at [q+2kv, ...)
    //   Step 3b:   `a_q16, a_k16_chunk, a_v16_chunk` [q+2kv, ...) -> `a_att` at [0, q)
    //   Step 4:    `a_att` [0, q) -> `a_att16` [q, q+att16) -> `a_y` [max(q+att16, h16), ...)
    //   Step 5:    `a_y` -> `b_h16` [0, h16) (+ optional `b_h32` strictly after `a_y`)
    const size_t q_bytes = align_up((size_t) sub_T * (size_t) HDQ * sizeof(float));
    const size_t kv_bytes = align_up((size_t) sub_T * (size_t) max_kv_d * sizeof(float));
    const size_t att16_bytes = align_up((size_t) sub_T * (size_t) HDQ * sizeof(__half));
    const size_t qkv_end = q_bytes + 2u * kv_bytes;

    L.a_q = 0;
    L.a_k = q_bytes;
    L.a_v = L.a_k + kv_bytes;
    L.a_att = 0;
    L.a_att16 = q_bytes;
    L.a_y = (std::max)(q_bytes + att16_bytes, sub_h16_bytes);
    if (any_ffn_gu_f32) {
        L.b_h32 = (std::max)(pb, L.a_y + sub_y_bytes);
        pb = L.b_h32 + sub_y_bytes;
    }

    L.a_h16 = qkv_end;
    size_t h_end = qkv_end + sub_h16_bytes;
    if (any_qkv_f32) {
        L.a_h32 = h_end;
        h_end += sub_y_bytes;
    }
    L.a_q16 = qkv_end;
    size_t pa_kv16 = L.a_q16 + att16_bytes;
    const size_t chunk_kv16 = (max_kv_non_keqv > 0 && max_hd_non_keqv > 0)
                                  ? align_up((size_t) max_kv_non_keqv * (size_t) sub_T *
                                             (size_t) max_hd_non_keqv * sizeof(__half))
                                  : 0u;
    L.a_k16_chunk = pa_kv16;
    pa_kv16 += chunk_kv16;
    L.a_v16_chunk = pa_kv16;
    pa_kv16 += chunk_kv16;
    const size_t pa = (std::max)((std::max)(L.a_y + sub_y_bytes, h_end), pa_kv16);

    // ---- Phase C (MoE - MMQ): `c_gu` sized to `group_cap` (8x smaller than `n_pairs`!), `c_dm` aliases dead `c_gu+c_h`
    size_t pc_mmq = 0;
    if (any_mmq) {
        L.c_xq = pc_mmq;
        pc_mmq += align_up(slender::prefill::mmq::q8_bytes((int64_t) n_pairs, N));
        L.c_grp_gu = pc_mmq;
        pc_mmq += align_up((size_t) kMmqGroup * max_gu_bytes + kMmqTail);
        L.c_grp_d = pc_mmq;
        pc_mmq += align_up((size_t) kMmqGroup * max_d_bytes + kMmqTail);
        L.c_hq = pc_mmq;
        pc_mmq += align_up(slender::prefill::mmq::q8_bytes((int64_t) L.group_cap, FE));
        const size_t gu_buf_bytes = align_up((size_t) L.group_cap * (size_t) (2 * FE) * sizeof(float));
        const size_t h_buf_bytes = align_up((size_t) L.group_cap * (size_t) FE * sizeof(float));
        const size_t dm_buf_bytes = align_up((size_t) L.group_cap * (size_t) N * sizeof(float));
        L.c_gu = pc_mmq;
        L.c_h = pc_mmq + gu_buf_bytes;
        L.c_dm = pc_mmq;
        pc_mmq += (std::max)(gu_buf_bytes + h_buf_bytes, dm_buf_bytes);
    }

    // ---- Phase C (MoE - FP16 TC fallback)
    size_t pc_f16 = 0;
    if (any_f16_moe) {
        L.c_xs16 = pc_f16;
        pc_f16 += align_up(n_pairs * (size_t) N * sizeof(__half));
        L.c_gu1 = pc_f16;
        pc_f16 += align_up((size_t) chunk_T * (size_t) (2 * FE) * sizeof(float));
        L.c_h16_1 = pc_f16;
        pc_f16 += align_up((size_t) chunk_T * (size_t) FE * sizeof(__half));
        L.c_dm1 = pc_f16;
        pc_f16 += align_up(tn_f32);
    }

    size_t phase_bytes = (std::max)((std::max)(pa, pb), (std::max)(pc_mmq, pc_f16));
    if (any_bf16_dense) {
        // Place BF16 conversion buffer at end of phase arena so it never aliases any live tensor.
        const int max_k = (std::max)((std::max)(N, mv.n_ff), HDQ);
        L.bf16_tmp = phase_bytes;
        phase_bytes += align_up((size_t) sub_T * (size_t) max_k * sizeof(uint16_t));
    }

    cur += phase_bytes;
    L.total_bytes = cur;
    return L;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- G4PrefillWorkspace

G4PrefillWorkspace::~G4PrefillWorkspace() {
    release();
    delete gemm_;
    gemm_ = nullptr;
    if (own_copy_stream_) {
        cudaStreamDestroy((cudaStream_t) own_copy_stream_);
        own_copy_stream_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (ev_dma_done_[i]) {
            cudaEventDestroy((cudaEvent_t) ev_dma_done_[i]);
            ev_dma_done_[i] = nullptr;
        }
        if (ev_stage_free_[i]) {
            cudaEventDestroy((cudaEvent_t) ev_stage_free_[i]);
            ev_stage_free_[i] = nullptr;
        }
    }
    if (ev_counts_ready_) {
        cudaEventDestroy((cudaEvent_t) ev_counts_ready_);
        ev_counts_ready_ = nullptr;
    }
    if (h_toks_) {
        cudaFreeHost(h_toks_);
        h_toks_ = nullptr;
    }
    if (h_counts_) {
        cudaFreeHost(h_counts_);
        h_counts_ = nullptr;
    }
    if (h_bounds_) {
        cudaFreeHost(h_bounds_);
        h_bounds_ = nullptr;
    }
}

void G4PrefillWorkspace::release() {
    if (last_compute_stream_) {
        (void) cudaStreamSynchronize((cudaStream_t) last_compute_stream_);
    } else if (arena_) {
        (void) cudaStreamSynchronize(nullptr);
    }
    if (last_copy_stream_ && last_copy_stream_ != last_compute_stream_) {
        (void) cudaStreamSynchronize((cudaStream_t) last_copy_stream_);
    }
    if (gemm_) {
        gemm_->rebind(nullptr, 0, nullptr, 0);
    }
    if (mmq_ctx_) {
        delete mmq_ctx_;
        mmq_ctx_ = nullptr;
    }
    if (arena_) {
        if (!arena_borrowed_) (void) cudaFree(arena_);
        arena_ = nullptr;
    }
    arena_borrowed_ = false;
    arena_bytes_ = 0;
    last_compute_stream_ = nullptr;
    last_copy_stream_ = nullptr;
}

bool G4PrefillWorkspace::warm_handles(void* compute_stream, void* copy_stream, std::string& err) {
    // Warm K-quant MMQ library (slender_kq, when SLENDER_MMQ_KQ=1) before G4Tier sizes its VRAM arena.
    if (slender::prefill::mmq::built()) {
        (void) slender::prefill::mmq::supported(12);   // GGML_TYPE_Q4_K
    }
    return ensure_handles(compute_stream, copy_stream, nullptr, 0, nullptr, 0, false, err);
}

void* G4PrefillWorkspace::cublas_handle() const {
    return gemm_ ? gemm_->cublas_handle() : nullptr;
}

bool G4PrefillWorkspace::ensure_handles(void* compute_stream, void* copy_stream,
                                        uint16_t* dequant_scratch, int64_t dequant_elems,
                                        void* cublas_ws, size_t ws_bytes,
                                        bool need_mmq, std::string& err) {
    if (!gemm_ || gemm_stream_ != compute_stream) {
        delete gemm_;
        gemm_ = new slender::prefill::Gemm();
        gemm_stream_ = compute_stream;
        if (!gemm_->init_external(compute_stream, dequant_scratch, dequant_elems, cublas_ws, ws_bytes, err)) {
            delete gemm_;
            gemm_ = nullptr;
            gemm_stream_ = nullptr;
            return false;
        }
    } else {
        gemm_->rebind(dequant_scratch, dequant_elems, cublas_ws, ws_bytes);
    }

    if (need_mmq && !mmq_ctx_) {
        mmq_ctx_ = new slender::prefill::mmq::Context();
    }

    if (!copy_stream && !own_copy_stream_) {
        cudaStream_t s = nullptr;
        if (!ck_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(copy)", err)) {
            return false;
        }
        own_copy_stream_ = s;
    }

    for (int i = 0; i < 2; ++i) {
        if (!ev_dma_done_[i]) {
            cudaEvent_t e = nullptr;
            if (!ck_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate(dma_done)", err)) {
                return false;
            }
            ev_dma_done_[i] = e;
        }
        if (!ev_stage_free_[i]) {
            cudaEvent_t e = nullptr;
            if (!ck_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate(stage_free)", err)) {
                return false;
            }
            ev_stage_free_[i] = e;
        }
    }
    if (!ev_counts_ready_) {
        cudaEvent_t e = nullptr;
        if (!ck_cuda(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate(counts_ready)", err)) {
            return false;
        }
        ev_counts_ready_ = e;
    }
    return true;
}

bool G4PrefillWorkspace::ensure_host_buffers(size_t tok_cap, size_t bounds_cap, std::string& err) {
    if (!h_counts_) {
        if (!ck_cuda(cudaHostAlloc((void**) &h_counts_, (size_t) kMaxExperts * sizeof(int32_t), cudaHostAllocDefault),
                     "cudaHostAlloc(h_counts)", err)) {
            return false;
        }
    }
    if (tok_cap > h_toks_cap_) {
        if (h_toks_) {
            (void) cudaFreeHost(h_toks_);
            h_toks_ = nullptr;
            h_toks_cap_ = 0;
        }
        if (!ck_cuda(cudaHostAlloc((void**) &h_toks_, tok_cap * sizeof(int32_t), cudaHostAllocDefault),
                     "cudaHostAlloc(h_toks)", err)) {
            return false;
        }
        h_toks_cap_ = tok_cap;
    }
    if (bounds_cap > h_bounds_cap_) {
        if (h_bounds_) {
            (void) cudaFreeHost(h_bounds_);
            h_bounds_ = nullptr;
            h_bounds_cap_ = 0;
        }
        if (!ck_cuda(cudaHostAlloc((void**) &h_bounds_, bounds_cap * sizeof(int32_t), cudaHostAllocDefault),
                     "cudaHostAlloc(h_bounds)", err)) {
            return false;
        }
        h_bounds_cap_ = bounds_cap;
    }
    return true;
}

bool G4PrefillWorkspace::run(const G4PrefillModelView& mv, const G4KvLayer* kv,
                             const float2* rope_swa_lo, const float2* rope_swa_hi, int rope_swa_pairs,
                             const float2* rope_full_lo, const float2* rope_full_hi, int rope_full_pairs,
                             const int32_t* toks, int n_tok, int pos0,
                             float* out_x_last, size_t reserve_bytes,
                             void* compute_stream, void* copy_stream, std::string& err,
                             const G4PrefillImageSpan* image_spans, int n_image_spans,
                             void* borrowed_arena, size_t borrowed_bytes) {
    if (n_tok <= 0) return true;
    if (mv.n_layers <= 0 || mv.N <= 0 || mv.n_head <= 0 || mv.n_expert <= 0 || mv.n_expert > kMaxExperts ||
        mv.top_k <= 0 || mv.top_k > kMaxTopK || mv.window <= 0 || !kv || !toks) {
        err = "g4_prefill: invalid model view or arguments";
        return false;
    }
    if ((size_t) mv.N * sizeof(float) > 48u * 1024u) {
        err = "g4_prefill: embedding width N exceeds 48 KiB shared-memory bound";
        return false;
    }

    // Collect image spans overlapping [pos0, pos0 + n_tok), validated and sorted.
    std::vector<G4PrefillImageSpan> active_spans;
    int max_span_len = 0;
    if (image_spans != nullptr && n_image_spans > 0) {
        active_spans.reserve((size_t) n_image_spans);
        for (int i = 0; i < n_image_spans; ++i) {
            const G4PrefillImageSpan& sp = image_spans[i];
            if (sp.n_rows <= 0 || sp.d_embd == nullptr) continue;
            if (sp.pos < pos0 + n_tok && sp.pos + sp.n_rows > pos0) {
                active_spans.push_back(sp);
                max_span_len = (std::max)(max_span_len, sp.n_rows);
            }
        }
        std::sort(active_spans.begin(), active_spans.end(),
                  [](const G4PrefillImageSpan& a, const G4PrefillImageSpan& b) { return a.pos < b.pos; });
    }

    // RAII guard ensures transient VRAM is always returned even on early error exit.
    struct ReleaseGuard {
        G4PrefillWorkspace* self;
        ~ReleaseGuard() { self->release(); }
    } release_guard{this};

    // Release any leftover arena from a previous call before probing free VRAM.
    if (arena_) release();

    const int n_layers = mv.n_layers;
    const int N = mv.N;
    const int H = mv.n_head;
    const int E = mv.n_expert;
    const int K = mv.top_k;
    const int FE = mv.n_ff_exp;
    const int n_ff = mv.n_ff;

    // 1. Inspect per-layer geometry, MMQ availability, and dense weight types.
    std::vector<bool> layer_mmq((size_t) n_layers, false);
    std::vector<size_t> layer_gu_bytes((size_t) n_layers, 0);
    std::vector<size_t> layer_d_bytes((size_t) n_layers, 0);
    std::vector<size_t> layer_down_off((size_t) n_layers, 0);
    bool has_keqv = false;
    bool any_mmq = false;
    bool any_f16_moe = false;
    bool any_qkv_f32 = false;
    bool any_ffn_gu_f32 = false;
    bool any_ffn_dn_f32 = false;
    bool any_bf16_dense = false;
    int max_kv_global = 0;
    int max_kv_d = 0;
    int max_kv_non_keqv = 0;
    int max_hd_non_keqv = 0;
    size_t max_gu_bytes = 0;
    size_t max_d_bytes = 0;

    for (int l = 0; l < n_layers; ++l) {
        const bool sw = mv.swa[l] != 0;
        const int hkv = mv.n_kv[l];
        const int d = sw ? mv.hd_swa : mv.hd_full;
        const bool k_eq_v = (mv.wv[l].d == nullptr);
        max_kv_d = (std::max)(max_kv_d, hkv * d);
        if (k_eq_v) {
            has_keqv = true;
            max_kv_global = (std::max)(max_kv_global, hkv);
        } else {
            max_kv_non_keqv = (std::max)(max_kv_non_keqv, hkv);
            max_hd_non_keqv = (std::max)(max_hd_non_keqv, d);
        }

        const int gt = mv.gu_type[l];
        const int dt = mv.d_type[l];
        const size_t gub = (size_t) (2 * FE) * row_bytes_ggml(gt, N);
        const size_t db = (size_t) N * row_bytes_ggml(dt, FE);
        layer_gu_bytes[(size_t) l] = gub;
        layer_d_bytes[(size_t) l] = db;
        layer_down_off[(size_t) l] = (mv.tier == nullptr && mv.gate_up && mv.down && mv.down[l].d >= mv.gate_up[l].d)
                                         ? (size_t) (mv.down[l].d - mv.gate_up[l].d)
                                         : align_up(gub, 256);
        max_gu_bytes = (std::max)(max_gu_bytes, gub);
        max_d_bytes = (std::max)(max_d_bytes, db);

        const bool ok_mmq = slender::prefill::mmq::built() &&
                            slender::prefill::mmq::fits(gt, 2 * FE) &&
                            slender::prefill::mmq::fits(dt, N) &&
                            gub > 0 && db > 0;
        layer_mmq[(size_t) l] = ok_mmq;
        any_mmq = any_mmq || ok_mmq;
        any_f16_moe = any_f16_moe || !ok_mmq;

        if (mv.wq[l].type == gpu::T_F32 || mv.wk[l].type == gpu::T_F32 ||
            (mv.wv[l].d && mv.wv[l].type == gpu::T_F32)) {
            any_qkv_f32 = true;
        }
        if (mv.ffn_gate[l].type == gpu::T_F32 || mv.ffn_up[l].type == gpu::T_F32) any_ffn_gu_f32 = true;
        if (mv.ffn_down[l].type == gpu::T_F32) any_ffn_dn_f32 = true;
        if (mv.wq[l].type == gpu::T_BF16 || mv.wk[l].type == gpu::T_BF16 ||
            (mv.wv[l].d && mv.wv[l].type == gpu::T_BF16) || mv.wo[l].type == gpu::T_BF16 ||
            mv.ffn_gate[l].type == gpu::T_BF16 || mv.ffn_up[l].type == gpu::T_BF16 ||
            mv.ffn_down[l].type == gpu::T_BF16 || mv.gate_inp[l].type == gpu::T_BF16) {
            any_bf16_dense = true;
        }
    }

    // 2. Dynamic VRAM-aware chunk_T selection (respects Windows DXGI local VRAM budget & reserve_bytes,
    //    and reuses G4Tier::slru_arena_ when borrowed so transient prefill adds 0 new WDDM allocation pressure).
    size_t tot_b = 0;
    const size_t free_b = g4_effective_vram_free(&tot_b, nullptr);

    // G4Tier packs resident experts down to ~reserve_bytes (typically 576-1024 MiB) free. Keep a hard safety floor
    // free *during* transient prefill so the driver never spills; full reserve_bytes is restored on release().
    const size_t floor_min = (size_t) (128ull << 20);
    const size_t floor_max = (size_t) (256ull << 20);
    const size_t safety_floor = (std::min)(floor_max, (std::max)(reserve_bytes / 4u, floor_min));
    const size_t avail_b = (free_b > safety_floor) ? (free_b - safety_floor) : 0u;

    const bool fused_keqv = [&]() {
        if (mv.hd_full != 512) return false;
        const char* ev = std::getenv("SLENDER_G4_PREFILL_KEQV_FUSED");
        return !(ev && ev[0] == '0' && ev[1] == '\0');
    }();
    int max_chunk_cap = 8192;
    if (const char* ev = std::getenv("SLENDER_G4_PREFILL_MAX_CHUNK"); ev && *ev) {
        const int v = std::atoi(ev);
        if (v >= 16) max_chunk_cap = v;
    }
    const int max_chunk = (std::min)(max_chunk_cap, n_tok);
    std::vector<int> candidates = {8192, 6144, 4096, 3072, 2048, 1536, 1024, 512, 256, 128, 64, 32, 16};
    if (max_span_len > 0 && max_span_len <= max_chunk) {
        candidates.push_back(max_span_len);
        std::sort(candidates.begin(), candidates.end(), std::greater<int>());
    }
    const int total_ctx_need = pos0 + n_tok;

    ArenaLayout L{};
    bool allocated = false;
    for (int pass = 0; pass < 2 && !allocated; ++pass) {
        // Pass 0: full 16 MiB cuBLAS WS + 16 MiB dequant scratch (fits ffn_down + expert weights without slicing).
        // Pass 1 (tight VRAM): 8 MiB cuBLAS WS + 8 MiB dequant scratch.
        const size_t ws_bytes = (pass == 0) ? (16ull << 20) : (8ull << 20);
        const int64_t dq_elems = (pass == 0) ? (8ll << 20) : (4ll << 20);
        int last_tried = -1;
        for (int c : candidates) {
            const int try_T = (std::min)(c, max_chunk);
            if (try_T <= 0 || try_T == last_tried) continue;
            last_tried = try_T;
            const ArenaLayout cand = plan_layout(
                mv, try_T, total_ctx_need, max_kv_global, max_kv_d, max_kv_non_keqv, max_hd_non_keqv,
                max_gu_bytes, max_d_bytes, has_keqv, fused_keqv, any_mmq, any_f16_moe,
                any_qkv_f32, any_ffn_gu_f32, any_ffn_dn_f32, any_bf16_dense, ws_bytes, dq_elems,
                (std::max)(1024, max_span_len));
            if (borrowed_arena != nullptr && cand.total_bytes <= borrowed_bytes) {
                arena_ = static_cast<uint8_t*>(borrowed_arena);
                arena_bytes_ = cand.total_bytes;
                arena_borrowed_ = true;
                L = cand;
                allocated = true;
                break;
            }
            if (cand.total_bytes > avail_b) continue;
            uint8_t* ptr = nullptr;
            if (cudaMalloc((void**) &ptr, cand.total_bytes) == cudaSuccess) {
                arena_ = ptr;
                arena_bytes_ = cand.total_bytes;
                arena_borrowed_ = false;
                L = cand;
                allocated = true;
                break;
            }
            (void) cudaGetLastError();
        }
    }
    if (!allocated) {
        err = "g4_prefill: insufficient free VRAM for transient prefill scratch (" +
              std::to_string(free_b >> 20) + " MiB effective free, " +
              std::to_string(borrowed_bytes >> 20) + " MiB borrowed SLRU, need >= " +
              std::to_string(safety_floor >> 20) + " MiB safety floor)";
        return false;
    }

    const int chunk_T = L.chunk_T;
    const int sub_T = L.sub_T;
    auto at_ptr = [&](size_t off) -> uint8_t* { return arena_ + off; };
    auto ph_ptr = [&](size_t off) -> uint8_t* { return arena_ + L.off_phase + off; };

    float* const d_x = reinterpret_cast<float*>(at_ptr(L.off_x));
    float* const d_x1 = reinterpret_cast<float*>(at_ptr(L.off_x1));
    float* const d_dy = reinterpret_cast<float*>(at_ptr(L.off_dy));
    float* const d_he = reinterpret_cast<float*>(at_ptr(L.off_he));
    // `d_x` is dead after Step 5 (until Step 8 overwrites it), so it safely doubles as router `rt` and MoE `my`.
    float* const d_rt_my = d_x;
    void* const d_k16_full = (has_keqv && !fused_keqv) ? static_cast<void*>(at_ptr(L.off_k16_full)) : nullptr;
    void* const d_cublas_ws = static_cast<void*>(at_ptr(L.off_cublas_ws));
    uint16_t* const d_dequant = reinterpret_cast<uint16_t*>(at_ptr(L.off_dequant));

    int32_t* const d_toks = reinterpret_cast<int32_t*>(at_ptr(L.off_toks));
    float* const d_rl = reinterpret_cast<float*>(at_ptr(L.off_rl));
    int32_t* const d_ids = reinterpret_cast<int32_t*>(at_ptr(L.off_ids));
    float* const d_wts = reinterpret_cast<float*>(at_ptr(L.off_wts));
    int32_t* const d_counts = reinterpret_cast<int32_t*>(at_ptr(L.off_counts));
    int32_t* const d_offsets = reinterpret_cast<int32_t*>(at_ptr(L.off_offsets));
    int32_t* const d_src_tok = reinterpret_cast<int32_t*>(at_ptr(L.off_src_tok));
    int32_t* const d_slot = reinterpret_cast<int32_t*>(at_ptr(L.off_slot));
    float* const d_row_wt = reinterpret_cast<float*>(at_ptr(L.off_row_wt));
    int32_t* const d_inv_order = reinterpret_cast<int32_t*>(at_ptr(L.off_inv_order));
    int32_t* const d_bounds = reinterpret_cast<int32_t*>(at_ptr(L.off_bounds));
    int32_t* const d_ident = reinterpret_cast<int32_t*>(at_ptr(L.off_ident));
    int32_t* const d_gu_ids = reinterpret_cast<int32_t*>(at_ptr(L.off_gu_ids));

    // Phase A views
    float* const a_q = reinterpret_cast<float*>(ph_ptr(L.a_q));
    float* const a_k = reinterpret_cast<float*>(ph_ptr(L.a_k));
    float* const a_v = reinterpret_cast<float*>(ph_ptr(L.a_v));
    float* const a_att = reinterpret_cast<float*>(ph_ptr(L.a_att));
    __half* const a_q16 = reinterpret_cast<__half*>(ph_ptr(L.a_q16));
    __half* const a_k16_chunk = (max_kv_non_keqv > 0) ? reinterpret_cast<__half*>(ph_ptr(L.a_k16_chunk)) : nullptr;
    __half* const a_v16_chunk = (max_kv_non_keqv > 0) ? reinterpret_cast<__half*>(ph_ptr(L.a_v16_chunk)) : nullptr;
    __half* const a_h16 = reinterpret_cast<__half*>(ph_ptr(L.a_h16));
    float* const a_h32 = any_qkv_f32 ? reinterpret_cast<float*>(ph_ptr(L.a_h32)) : nullptr;
    __half* const a_att16 = reinterpret_cast<__half*>(ph_ptr(L.a_att16));
    float* const a_y = reinterpret_cast<float*>(ph_ptr(L.a_y));

    // Phase B views
    __half* const b_h16 = reinterpret_cast<__half*>(ph_ptr(L.b_h16));
    float* const b_h32 = any_ffn_gu_f32 ? reinterpret_cast<float*>(ph_ptr(L.b_h32)) : nullptr;
    float* const b_dg = reinterpret_cast<float*>(ph_ptr(L.b_dg));
    float* const b_du = reinterpret_cast<float*>(ph_ptr(L.b_du));
    __half* const b_dh16 = reinterpret_cast<__half*>(ph_ptr(L.b_dh16));
    float* const b_dh32 = any_ffn_dn_f32 ? reinterpret_cast<float*>(ph_ptr(L.b_dh32)) : nullptr;

    // Phase C views (MMQ)
    void* const c_xq = any_mmq ? static_cast<void*>(ph_ptr(L.c_xq)) : nullptr;
    uint8_t* const c_grp_gu = any_mmq ? ph_ptr(L.c_grp_gu) : nullptr;
    uint8_t* const c_grp_d = any_mmq ? ph_ptr(L.c_grp_d) : nullptr;
    float* const c_gu = any_mmq ? reinterpret_cast<float*>(ph_ptr(L.c_gu)) : nullptr;
    float* const c_h = any_mmq ? reinterpret_cast<float*>(ph_ptr(L.c_h)) : nullptr;
    void* const c_hq = any_mmq ? static_cast<void*>(ph_ptr(L.c_hq)) : nullptr;
    float* const c_dm = any_mmq ? reinterpret_cast<float*>(ph_ptr(L.c_dm)) : nullptr;

    // Phase C views (FP16 fallback)
    __half* const c_xs16 = any_f16_moe ? reinterpret_cast<__half*>(ph_ptr(L.c_xs16)) : nullptr;
    float* const c_gu1 = any_f16_moe ? reinterpret_cast<float*>(ph_ptr(L.c_gu1)) : nullptr;
    __half* const c_h16_1 = any_f16_moe ? reinterpret_cast<__half*>(ph_ptr(L.c_h16_1)) : nullptr;
    float* const c_dm1 = any_f16_moe ? reinterpret_cast<float*>(ph_ptr(L.c_dm1)) : nullptr;

    uint16_t* const d_bf16_tmp = any_bf16_dense ? reinterpret_cast<uint16_t*>(ph_ptr(L.bf16_tmp)) : nullptr;

    // 3. Initialize handles, streams, events, and pinned host staging.
    if (!ensure_handles(compute_stream, copy_stream, d_dequant, L.dequant_elems, d_cublas_ws, L.ws_bytes,
                        any_mmq, err)) {
        return false;
    }
    if (!ensure_host_buffers((size_t) chunk_T, L.max_bounds_ints, err)) return false;

    const cudaStream_t cs = reinterpret_cast<cudaStream_t>(compute_stream);
    const cudaStream_t cp = reinterpret_cast<cudaStream_t>(copy_stream ? copy_stream : own_copy_stream_);
    last_compute_stream_ = cs;
    last_copy_stream_ = cp;

    if (any_mmq) {
        slender::prefill::mmq::iota(d_ident, (int64_t) L.group_cap, cs);
    }

    // 4. Precompute static per-layer resident-first expert permutation & upload `d_inv_order`.
    std::vector<int32_t> h_res_first((size_t) n_layers * (size_t) E, 0);
    std::vector<int32_t> h_inv_order((size_t) n_layers * (size_t) E, 0);
    std::vector<int> layer_n_res((size_t) n_layers, 0);
    for (int l = 0; l < n_layers; ++l) {
        int pos = 0;
        if (mv.tier != nullptr) {
            for (int e = 0; e < E; ++e) {
                if (mv.tier->slot(l, e).dev != nullptr) {
                    h_res_first[(size_t) l * (size_t) E + (size_t) pos] = e;
                    h_inv_order[(size_t) l * (size_t) E + (size_t) e] = pos;
                    ++pos;
                }
            }
            layer_n_res[(size_t) l] = pos;
            for (int e = 0; e < E; ++e) {
                if (mv.tier->slot(l, e).dev == nullptr) {
                    h_res_first[(size_t) l * (size_t) E + (size_t) pos] = e;
                    h_inv_order[(size_t) l * (size_t) E + (size_t) e] = pos;
                    ++pos;
                }
            }
        } else {
            for (int e = 0; e < E; ++e) {
                h_res_first[(size_t) l * (size_t) E + (size_t) e] = e;
                h_inv_order[(size_t) l * (size_t) E + (size_t) e] = e;
            }
            layer_n_res[(size_t) l] = E;
        }
    }
    if (!ck_cuda(cudaMemcpyAsync(d_inv_order, h_inv_order.data(), h_inv_order.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, cs),
                 "cudaMemcpyAsync(d_inv_order)", err)) {
        return false;
    }

    // Helper: dense linear projection Y[T, N_out] = X[T, K_in] * W[N_out, K_in]^T.
    auto dense_proj = [&](const gpu::W& w, const float* x_f32, const __half* x_f16, float* y_f32,
                          int T) -> bool {
        const int K_in = w.n_in;
        const int N_out = w.n_out;
        if (w.type == gpu::T_F32) {
            const dim3 grid((unsigned) ((N_out + 31) / 32), (unsigned) ((T + 31) / 32));
            const dim3 blk(16, 16);
            k_prefill_f32_gemm_nt<<<grid, blk, 0, cs>>>(x_f32, reinterpret_cast<const float*>(w.d), y_f32,
                                                        T, N_out, K_in);
            return ck_cuda(cudaGetLastError(), "k_prefill_f32_gemm_nt", err);
        }
        if (w.type == gpu::T_F16) {
            gemm_->f16(reinterpret_cast<const uint16_t*>(x_f16), reinterpret_cast<const uint16_t*>(w.d),
                       y_f32, T, N_out, K_in);
            return true;
        }
        if (w.type == gpu::T_BF16) {
            const size_t elems = (size_t) T * (size_t) K_in;
            if (x_f32) {
                k_f32_to_bf16<<<(unsigned) ((elems + 255u) / 256u), 256, 0, cs>>>(x_f32, d_bf16_tmp, elems);
            } else {
                k_f16_to_bf16<<<(unsigned) ((elems + 255u) / 256u), 256, 0, cs>>>(x_f16, d_bf16_tmp, elems);
            }
            gemm_->bf16(d_bf16_tmp, reinterpret_cast<const uint16_t*>(w.d), y_f32, T, N_out, K_in);
            return true;
        }
        // All quantized GGML types (Q8_0 with K % 256 == 0 hits zero-dequant INT8 TC `q8tc` automatically).
        gemm_->native(reinterpret_cast<const uint16_t*>(x_f16), w.type, w.d, y_f32, T, N_out, K_in);
        return true;
    };

    // Determine G4Tier staging half-width (always 8 slabs/half on G4Tier's 16-slab staging buffer).
    int cold_half_slabs = kMmqGroup;
    uint8_t* tier_stage = nullptr;
    size_t tier_stage_stride = 0;
    if (mv.tier != nullptr) {
        tier_stage = mv.tier->stage(0);
        tier_stage_stride = mv.tier->stage_stride();
        if (tier_stage != nullptr && tier_stage_stride > 0) {
            const int total_slabs = (int) (mv.tier->stage_bytes() / tier_stage_stride);
            cold_half_slabs = (std::max)(1, (std::min)(kMmqGroup, total_slabs / 2));
        }
    }

    bool stage_in_use[2] = {false, false};
    std::vector<ActiveExpert> act_res;
    std::vector<ActiveExpert> act_cold;
    act_res.reserve((size_t) E);
    act_cold.reserve((size_t) E);

    const float embd_scale = std::sqrt((float) N);
    const size_t smem_n_bytes = (size_t) N * sizeof(float);

    // 5. Chunk loop over prompt tokens (never splitting a bidirectional image span when it fits in chunk_T).
    for (int offset = 0; offset < n_tok;) {
        int T = (std::min)(chunk_T, n_tok - offset);
        const int cur_pos = pos0 + offset;
        if (!active_spans.empty()) {
            const int end_pos = cur_pos + T;
            for (const G4PrefillImageSpan& sp : active_spans) {
                if (sp.pos > cur_pos && sp.pos < end_pos && sp.pos + sp.n_rows > end_pos) {
                    T = sp.pos - cur_pos;
                    break;
                }
            }
        }
        const int n_pairs = T * K;

        // Upload this chunk's token IDs via pinned staging buffer.
        std::memcpy(h_toks_, toks + offset, (size_t) T * sizeof(int32_t));
        if (!ck_cuda(cudaMemcpyAsync(d_toks, h_toks_, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, cs),
                     "cudaMemcpyAsync(d_toks)", err)) {
            return false;
        }

        // Embed text tokens (scaled by sqrt(N)) -> `d_x[T, N]`
        {
            const dim3 grid((unsigned) ((N + 255) / 256), (unsigned) T);
            switch (mv.embd.type) {
            case gpu::T_F32:
                k_batch_embed_rows<gpu::T_F32><<<grid, 256, 0, cs>>>(mv.embd.d, mv.embd.row_bytes, d_toks, T, N, embd_scale, d_x);
                break;
            case gpu::T_F16:
                k_batch_embed_rows<gpu::T_F16><<<grid, 256, 0, cs>>>(mv.embd.d, mv.embd.row_bytes, d_toks, T, N, embd_scale, d_x);
                break;
            case gpu::T_BF16:
                k_batch_embed_rows<gpu::T_BF16><<<grid, 256, 0, cs>>>(mv.embd.d, mv.embd.row_bytes, d_toks, T, N, embd_scale, d_x);
                break;
            case gpu::T_Q5_1:
                k_batch_embed_rows<gpu::T_Q5_1><<<grid, 256, 0, cs>>>(mv.embd.d, mv.embd.row_bytes, d_toks, T, N, embd_scale, d_x);
                break;
            case gpu::T_Q8_0:
                k_batch_embed_rows<gpu::T_Q8_0><<<grid, 256, 0, cs>>>(mv.embd.d, mv.embd.row_bytes, d_toks, T, N, embd_scale, d_x);
                break;
            case gpu::T_Q4_K:
                k_batch_embed_rows<gpu::T_Q4_K><<<grid, 256, 0, cs>>>(mv.embd.d, mv.embd.row_bytes, d_toks, T, N, embd_scale, d_x);
                break;
            case gpu::T_Q6_K:
                k_batch_embed_rows<gpu::T_Q6_K><<<grid, 256, 0, cs>>>(mv.embd.d, mv.embd.row_bytes, d_toks, T, N, embd_scale, d_x);
                break;
            case gpu::T_Q8_0_BP422:
                k_batch_embed_rows_bp422<<<grid, 256, 0, cs>>>(mv.embd.d, N, mv.embd.n_out, d_toks, T, embd_scale, d_x);
                break;
            default:
                err = "g4_prefill: unsupported token_embd ggml type " + std::to_string(mv.embd.type);
                return false;
            }
        }

        // Overlay Gemma 4 unscaled vision embeddings directly on `<|image|>` positions (NO sqrt(N) scaling).
        if (!active_spans.empty()) {
            for (const G4PrefillImageSpan& sp : active_spans) {
                const int ov_s = (std::max)(sp.pos, cur_pos);
                const int ov_e = (std::min)(sp.pos + sp.n_rows, cur_pos + T);
                if (ov_s < ov_e) {
                    const int dst_row = ov_s - cur_pos;
                    const int src_row = ov_s - sp.pos;
                    const int cnt_rows = ov_e - ov_s;
                    if (!ck_cuda(cudaMemcpyAsync(d_x + (size_t) dst_row * (size_t) N,
                                                 sp.d_embd + (size_t) src_row * (size_t) N,
                                                 (size_t) cnt_rows * (size_t) N * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, cs),
                                 "cudaMemcpyAsync(vision_embd_overlay)", err)) {
                        return false;
                    }
                }
            }
        }

        // ---- 30 transformer layers
        for (int l = 0; l < n_layers; ++l) {
            const bool sw = mv.swa[l] != 0;
            const int HKV = mv.n_kv[l];
            const int D = sw ? mv.hd_swa : mv.hd_full;
            const bool has_v = (mv.wv[l].d != nullptr);
            const bool k_eq_v = !has_v;
            const G4KvLayer& c = kv[l];

            // ---- Steps 1..6 + Router projection: sub-chunked at `sub_T <= 1024` so Phase A+B VRAM stays tiny
            //      while Step 7 (MoE) amortizes cold-expert PCIe streaming over the full `chunk_T` (up to 8192)!
            const float2* r_lo = sw ? rope_swa_lo : rope_full_lo;
            const float2* r_hi = sw ? rope_swa_hi : rope_full_hi;
            const int r_pairs = sw ? rope_swa_pairs : rope_full_pairs;

            for (int s0 = 0; s0 < T;) {
                int st = (std::min)(sub_T, T - s0);
                const int sub_pos = cur_pos + s0;
                gpu::G4ImageSpan sub_spans[gpu::kMaxFa2ImageSpans];
                int n_sub_spans = 0;
                if (!active_spans.empty()) {
                    int sub_end = sub_pos + st;
                    for (const G4PrefillImageSpan& sp : active_spans) {
                        if (sp.pos > sub_pos && sp.pos < sub_end && sp.pos + sp.n_rows > sub_end) {
                            st = sp.pos - sub_pos;
                            sub_end = sp.pos;
                            break;
                        }
                    }
                    if (sw && !k_eq_v) {
                        for (const G4PrefillImageSpan& sp : active_spans) {
                            if (sp.pos < sub_end && sp.pos + sp.n_rows > sub_pos) {
                                if (n_sub_spans >= gpu::kMaxFa2ImageSpans) {
                                    if (sp.pos > sub_pos) {
                                        st = sp.pos - sub_pos;
                                        sub_end = sp.pos;
                                    }
                                    break;
                                }
                                sub_spans[n_sub_spans++] = {sp.pos, sp.pos + sp.n_rows};
                            }
                        }
                    }
                }
                float* const sx = d_x + (size_t) s0 * (size_t) N;
                float* const sx1 = d_x1 + (size_t) s0 * (size_t) N;
                float* const sdy = d_dy + (size_t) s0 * (size_t) N;
                float* const she = d_he + (size_t) s0 * (size_t) N;
                float* const srl = d_rl + (size_t) s0 * (size_t) E;

                // ---- Step 1: Attention RMSNorm -> FP16 (+ optional FP32)
                k_batch_rms_f16<<<(unsigned) st, 256, 0, cs>>>(sx, mv.attn_norm[l], a_h16, a_h32, N, mv.eps);

                // ---- Step 2: Q, K, V projections
                if (!dense_proj(mv.wq[l], a_h32, a_h16, a_q, st)) return false;
                if (!dense_proj(mv.wk[l], a_h32, a_h16, a_k, st)) return false;
                if (has_v) {
                    if (!dense_proj(mv.wv[l], a_h32, a_h16, a_v, st)) return false;
                }

                // ---- Step 3: QKV prep (per-head RMSNorm + 2-table NEOX RoPE + KV store) + Tensor-Core FA2
                gpu::prefill_qkv_prep(a_q, a_k, has_v ? a_v : nullptr, mv.q_norm[l], mv.k_norm[l],
                                      st, sub_pos, H, HKV, D, r_lo, r_hi, r_pairs, k_eq_v, mv.eps, c,
                                      a_q16, k_eq_v ? nullptr : a_k16_chunk, k_eq_v ? nullptr : a_v16_chunk, cs);
                if (k_eq_v && !fused_keqv) {
                    gpu::prefill_derive_k16(c, sub_pos + st, mv.k_norm[l], r_lo, r_hi, r_pairs, d_k16_full, cs);
                }
                gpu::prefill_attn_fa2(c, a_q16,
                                      k_eq_v ? (fused_keqv ? nullptr : d_k16_full) : static_cast<const void*>(a_k16_chunk),
                                      k_eq_v ? nullptr : static_cast<const void*>(a_v16_chunk),
                                      a_att, st, sub_pos, H, D, mv.window, sw, k_eq_v, cs,
                                      (k_eq_v && fused_keqv) ? mv.k_norm[l] : nullptr,
                                      (k_eq_v && fused_keqv) ? r_lo : nullptr,
                                      (k_eq_v && fused_keqv) ? r_hi : nullptr,
                                      (k_eq_v && fused_keqv) ? r_pairs : 0,
                                      n_sub_spans > 0 ? sub_spans : nullptr, n_sub_spans);

                // ---- Step 4: Attention output projection (`wo`)
                {
                    const size_t att_elems = (size_t) st * (size_t) H * (size_t) D;
                    if (mv.wo[l].type != gpu::T_F32) {
                        k_f32_to_f16<<<(unsigned) ((att_elems + 255u) / 256u), 256, 0, cs>>>(a_att, a_att16, att_elems);
                    }
                    if (!dense_proj(mv.wo[l], a_att, a_att16, a_y, st)) return false;
                }

                // ---- Step 5: Fused post-attn norm + residual + dense/router/expert pre-norms (`rt` writes in-place into `sx`)
                k_batch_post_attn_pre_ffn<<<(unsigned) st, 256, smem_n_bytes, cs>>>(
                    sx, a_y, mv.post_attn_norm[l], mv.ffn_norm[l], mv.gate_inp_scale[l], mv.pre_ffw_norm_2[l],
                    sx1, b_h16, b_h32, sx, she, N, mv.eps);

                // ---- Step 6: Dense FFN (`ffn_gate`, `ffn_up`, GeGLU, `ffn_down`, `post_ffw_norm_1`)
                if (!dense_proj(mv.ffn_gate[l], b_h32, b_h16, b_dg, st)) return false;
                if (!dense_proj(mv.ffn_up[l], b_h32, b_h16, b_du, st)) return false;
                {
                    const size_t ff_elems = (size_t) st * (size_t) n_ff;
                    k_batch_gelu_mul_f16<<<(unsigned) ((ff_elems + 255u) / 256u), 256, 0, cs>>>(
                        b_dg, b_du, b_dh16, b_dh32, ff_elems);
                }
                if (!dense_proj(mv.ffn_down[l], b_dh32, b_dh16, sdy, st)) return false;
                k_batch_rms_inplace<<<(unsigned) st, 256, 0, cs>>>(sdy, mv.post_ffw_norm_1[l], N, mv.eps);

                // ---- Step 7a (part 1): Router projection (`sx` holds `rt`, dead right after this!)
                if (mv.gate_inp[l].type != gpu::T_F32) {
                    const size_t rt_elems = (size_t) st * (size_t) N;
                    k_f32_to_f16<<<(unsigned) ((rt_elems + 255u) / 256u), 256, 0, cs>>>(sx, b_h16, rt_elems);
                }
                if (!dense_proj(mv.gate_inp[l], sx, b_h16, srl, st)) return false;
                s0 += st;
            }

            // ---- Step 7a (part 2): Top-K + 1-block counting sort over the full `T` chunk (resident-first buckets)
            k_batch_router_topk<<<(unsigned) ((T + 3) / 4), 128, 0, cs>>>(
                d_rl, mv.down_scale[l], d_ids, d_wts, T, E, K);

            k_batch_expert_sort<<<1, 256, 0, cs>>>(
                d_ids, d_wts, d_inv_order + (size_t) l * (size_t) E,
                d_counts, d_offsets, d_src_tok, d_slot, d_row_wt, T, K, E);

            // Kick off tiny 512-byte D2H readback of bucket counts BEFORE launching activation quantize/gather,
            // so the GPU stays busy quantizing `he` while the CPU prepares active expert groups.
            if (!ck_cuda(cudaMemcpyAsync(h_counts_, d_counts, (size_t) E * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, cs),
                         "cudaMemcpyAsync(h_counts)", err)) {
                return false;
            }
            if (!ck_cuda(cudaEventRecord((cudaEvent_t) ev_counts_ready_, cs), "cudaEventRecord(counts_ready)", err)) {
                return false;
            }

            // `d_rt_my` is no longer needed for router; zero it now to accumulate MoE `my[T, N]`.
            if (!ck_cuda(cudaMemsetAsync(d_rt_my, 0, (size_t) T * (size_t) N * sizeof(float), cs),
                         "cudaMemsetAsync(my)", err)) {
                return false;
            }

            const bool use_mmq = layer_mmq[(size_t) l];
            const int gu_type = mv.gu_type[l];
            const int d_type = mv.d_type[l];
            const size_t gu_bytes = layer_gu_bytes[(size_t) l];
            const size_t d_bytes = layer_d_bytes[(size_t) l];
            const size_t down_off = layer_down_off[(size_t) l];

            if (use_mmq) {
                slender::prefill::mmq::quantize_scatter(d_he, d_slot, d_src_tok, c_xq, gu_type, N, N, T, K, cs);
            } else {
                k_gather_rows_f16<<<(unsigned) n_pairs, 256, 0, cs>>>(d_he, d_src_tok, c_xs16, n_pairs, N);
            }

            // Wait for 512-byte bucket counts and build resident + cold active lists.
            if (!ck_cuda(cudaEventSynchronize((cudaEvent_t) ev_counts_ready_), "cudaEventSynchronize(counts)", err)) {
                return false;
            }

            act_res.clear();
            act_cold.clear();
            const int n_res_layer = layer_n_res[(size_t) l];
            int run_off = 0;
            for (int b = 0; b < E; ++b) {
                const int cnt = h_counts_[b];
                if (cnt > 0) {
                    const int eid = h_res_first[(size_t) l * (size_t) E + (size_t) b];
                    if (b < n_res_layer) act_res.push_back({eid, run_off, cnt});
                    else                 act_cold.push_back({eid, run_off, cnt});
                    run_off += cnt;
                }
            }

            // ---- Step 7b: Prepare MMQ bounds table (one async H2D upload per layer)
            struct SubBatch {
                int a = 0;
                int b = 0;
                int rel_off = 0;
                int maxr = 0;
            };
            std::vector<SubBatch> res_subs;
            std::vector<SubBatch> cold_subs;
            std::vector<int> res_sub_start;
            std::vector<int> cold_sub_start;
            const int n_act_res = (int) act_res.size();
            const int n_act_cold = (int) act_cold.size();
            const int n_act = n_act_res + n_act_cold;
            const int cold_grp_sz = (mv.tier != nullptr) ? cold_half_slabs : kMmqGroup;

            if (use_mmq && n_act > 0) {
                size_t bi = 0;
                for (int i = 0; i < n_act_res; ++i) h_bounds_[bi++] = act_res[(size_t) i].offset;
                for (int i = 0; i < n_act_cold; ++i) h_bounds_[bi++] = act_cold[(size_t) i].offset;
                h_bounds_[bi++] = n_pairs;

                auto build_group_subs = [&](const std::vector<ActiveExpert>& list, int grp_sz,
                                            std::vector<SubBatch>& subs, std::vector<int>& grp_start) {
                    const int n = (int) list.size();
                    const int ng = (n + grp_sz - 1) / grp_sz;
                    grp_start.resize((size_t) (ng + 1), 0);
                    for (int g = 0; g < ng; ++g) {
                        grp_start[(size_t) g] = (int) subs.size();
                        const int g0 = g * grp_sz;
                        const int g1 = (std::min)(n, g0 + grp_sz);
                        for (int a = g0; a < g1;) {
                            int b = a + 1;
                            int sum = list[(size_t) a].count;
                            int mx = sum;
                            while (b < g1 && sum + list[(size_t) b].count <= L.group_cap) {
                                sum += list[(size_t) b].count;
                                mx = (std::max)(mx, list[(size_t) b].count);
                                ++b;
                            }
                            const int rel_off = (int) bi;
                            int acc = 0;
                            h_bounds_[bi++] = 0;
                            for (int i = a; i < b; ++i) {
                                acc += list[(size_t) i].count;
                                h_bounds_[bi++] = acc;
                            }
                            subs.push_back({a - g0, b - g0, rel_off, mx});
                            a = b;
                        }
                    }
                    grp_start[(size_t) ng] = (int) subs.size();
                };

                build_group_subs(act_res, kMmqGroup, res_subs, res_sub_start);
                build_group_subs(act_cold, cold_grp_sz, cold_subs, cold_sub_start);

                if (!ck_cuda(cudaMemcpyAsync(d_bounds, h_bounds_, bi * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, cs),
                             "cudaMemcpyAsync(d_bounds)", err)) {
                    return false;
                }
            }

            // Helper: enqueue cold batch `cb` (up to `cold_grp_sz` cold experts) on `cp` into `stage_` half `cb & 1`.
            const int n_cold_batches = (n_act_cold + cold_grp_sz - 1) / cold_grp_sz;
            const size_t blob_bytes = mv.exp_bytes[l];
            auto enqueue_cold_dma = [&](int cb) -> bool {
                if (mv.tier == nullptr || cb < 0 || cb >= n_cold_batches) return true;
                const int half = cb & 1;
                if (stage_in_use[half]) {
                    if (!ck_cuda(cudaStreamWaitEvent(cp, (cudaEvent_t) ev_stage_free_[half], 0),
                                 "cudaStreamWaitEvent(cp, stage_free)", err)) {
                        return false;
                    }
                }
                const int c0 = cb * cold_grp_sz;
                const int c1 = (std::min)(n_act_cold, c0 + cold_grp_sz);
                for (int q = 0; q < c1 - c0; ++q) {
                    const int eid = act_cold[(size_t) (c0 + q)].expert_id;
                    const G4TierSlot& sl = mv.tier->slot(l, eid);
                    uint8_t* dst_slab = tier_stage + (size_t) (half * cold_half_slabs + q) * tier_stage_stride;
                    if (!ck_cuda(cudaMemcpyAsync(dst_slab, sl.host, blob_bytes, cudaMemcpyHostToDevice, cp),
                                 "cudaMemcpyAsync(cold expert DMA)", err)) {
                        return false;
                    }
                }
                return ck_cuda(cudaEventRecord((cudaEvent_t) ev_dma_done_[half], cp),
                               "cudaEventRecord(dma_done)", err);
            };

            // Helper: run MMQ `gate_up -> GeGLU -> quantize -> down -> scatter_add` over a gathered group.
            auto run_mmq_group = [&](const std::vector<ActiveExpert>& list, int g0, int global_base,
                                     const std::vector<SubBatch>& subs, int s0, int s1) {
                for (int si = s0; si < s1; ++si) {
                    const SubBatch& sb = subs[(size_t) si];
                    const int nx = sb.b - sb.a;
                    const int idx_a = g0 + sb.a;
                    const int idx_b = g0 + sb.b;
                    const int r0 = list[(size_t) idx_a].offset;
                    const int r1 = list[(size_t) (idx_b - 1)].offset + list[(size_t) (idx_b - 1)].count;
                    const int nr = r1 - r0;

                    k_iota_sub<<<(unsigned) ((nr + 255) / 256), 256, 0, cs>>>(d_gu_ids + r0, nr);

                    slender::prefill::mmq::Product gu;
                    gu.w = c_grp_gu + (size_t) sb.a * gu_bytes;
                    gu.type = gu_type;
                    gu.w_rows = 2 * FE;
                    gu.w_cols = N;
                    gu.expert_bytes = gu_bytes;
                    gu.n = nx;
                    gu.xq = c_xq;
                    gu.bounds = d_bounds + global_base + idx_a;
                    gu.ids = d_gu_ids;
                    gu.total_rows = n_pairs;
                    gu.max_rows = sb.maxr;
                    gu.dst = c_gu;
                    gu.ld_dst = 2 * FE;
                    mmq_ctx_->run(gu, cs);

                    const size_t geglu_n = (size_t) nr * (size_t) FE;
                    k_batch_geglu_f32<<<(unsigned) ((geglu_n + 255u) / 256u), 256, 0, cs>>>(
                        c_gu, c_h, nr, FE);
                    slender::prefill::mmq::quantize(c_h, nullptr, c_hq, d_type, FE, FE, nr, cs);

                    slender::prefill::mmq::Product dn;
                    dn.w = c_grp_d + (size_t) sb.a * d_bytes;
                    dn.type = d_type;
                    dn.w_rows = N;
                    dn.w_cols = FE;
                    dn.expert_bytes = d_bytes;
                    dn.n = nx;
                    dn.xq = c_hq;
                    dn.bounds = d_bounds + sb.rel_off;
                    dn.ids = d_ident;
                    dn.total_rows = nr;
                    dn.max_rows = sb.maxr;
                    dn.dst = c_dm;
                    dn.ld_dst = N;
                    mmq_ctx_->run(dn, cs);

                    k_scatter_add_weighted<<<(unsigned) nr, 256, 0, cs>>>(
                        c_dm, d_src_tok + r0, d_row_wt + r0, d_rt_my, nr, N);
                }
            };

            // Helper: gather a group of `cnt` device expert blobs into `c_grp_gu` / `c_grp_d` with zeroed tail.
            auto gather_group = [&](const slender::prefill::mmq::GatherGroup& gg) {
                if (!slender::prefill::mmq::gather_native_group(
                        gg, gu_bytes / 2u, gu_bytes / 2u, down_off, d_bytes,
                        c_grp_gu, gu_bytes, c_grp_d, d_bytes, cs, 0, nullptr, kMmqTail)) {
                    for (int q = gg.first; q < gg.n; ++q) {
                        const uint8_t* b = gg.blob[q];
                        slender::prefill::mmq::gather_native(
                            b, b + gu_bytes / 2u, gu_bytes / 2u, b + down_off, d_bytes,
                            c_grp_gu + (size_t) q * gu_bytes, c_grp_d + (size_t) q * d_bytes, cs,
                            nullptr, nullptr, (q + 1 == gg.n) ? kMmqTail : 0u);
                    }
                }
            };

            // Helper: FP16 Tensor-Core fallback for a single expert blob on device.
            auto run_f16_expert = [&](const uint8_t* blob_dev, int r0, int nr) {
                gemm_->native(reinterpret_cast<const uint16_t*>(c_xs16 + (size_t) r0 * (size_t) N),
                              gu_type, blob_dev, c_gu1, nr, 2 * FE, N);
                const size_t geglu_n = (size_t) nr * (size_t) FE;
                k_batch_geglu_f16<<<(unsigned) ((geglu_n + 255u) / 256u), 256, 0, cs>>>(c_gu1, c_h16_1, nr, FE);
                gemm_->native(reinterpret_cast<const uint16_t*>(c_h16_1),
                              d_type, blob_dev + down_off, c_dm1, nr, N, FE);
                k_scatter_add_weighted<<<(unsigned) nr, 256, 0, cs>>>(
                    c_dm1, d_src_tok + r0, d_row_wt + r0, d_rt_my, nr, N);
            };

            // ---- Step 7c: Prime PCIe DMA for first two cold batches BEFORE running resident experts!
            if (mv.tier != nullptr && n_cold_batches > 0) {
                if (!enqueue_cold_dma(0)) return false;
                if (n_cold_batches > 1) {
                    if (!enqueue_cold_dma(1)) return false;
                }
            }

            // ---- Step 7d: Process RESIDENT active experts first (zero staging copy, overlapped with cold DMA!)
            if (use_mmq) {
                const int n_res_grps = (n_act_res + kMmqGroup - 1) / kMmqGroup;
                for (int g = 0; g < n_res_grps; ++g) {
                    const int g0 = g * kMmqGroup;
                    const int g1 = (std::min)(n_act_res, g0 + kMmqGroup);
                    slender::prefill::mmq::GatherGroup gg;
                    gg.first = 0;
                    gg.n = g1 - g0;
                    for (int q = 0; q < gg.n; ++q) {
                        const int eid = act_res[(size_t) (g0 + q)].expert_id;
                        gg.blob[q] = (mv.tier != nullptr)
                                         ? mv.tier->slot(l, eid).dev
                                         : (mv.gate_up[l].d + (size_t) eid * mv.gate_up[l].expert_bytes);
                    }
                    gather_group(gg);
                    run_mmq_group(act_res, g0, 0, res_subs, res_sub_start[(size_t) g], res_sub_start[(size_t) (g + 1)]);
                }
            } else {
                for (int i = 0; i < n_act_res; ++i) {
                    const ActiveExpert& ae = act_res[(size_t) i];
                    const uint8_t* blob_dev =
                        (mv.tier != nullptr)
                            ? mv.tier->slot(l, ae.expert_id).dev
                            : (mv.gate_up[l].d + (size_t) ae.expert_id * mv.gate_up[l].expert_bytes);
                    run_f16_expert(blob_dev, ae.offset, ae.count);
                }
            }

            // ---- Step 7e: Ping-pong COLD active experts across the two halves of `G4Tier::stage_`!
            for (int cb = 0; cb < n_cold_batches; ++cb) {
                const int half = cb & 1;
                const int c0 = cb * cold_grp_sz;
                const int c1 = (std::min)(n_act_cold, c0 + cold_grp_sz);
                const int cnt = c1 - c0;

                if (mv.tier != nullptr) {
                    if (!ck_cuda(cudaStreamWaitEvent(cs, (cudaEvent_t) ev_dma_done_[half], 0),
                                 "cudaStreamWaitEvent(cs, dma_done)", err)) {
                        return false;
                    }
                }

                if (use_mmq) {
                    slender::prefill::mmq::GatherGroup gg;
                    gg.first = 0;
                    gg.n = cnt;
                    for (int q = 0; q < cnt; ++q) {
                        gg.blob[q] = tier_stage + (size_t) (half * cold_half_slabs + q) * tier_stage_stride;
                    }
                    gather_group(gg);
                    // Staging half is free as soon as `gather_group` finishes (~60 us), so release it and kick off
                    // batch `cb + 2` DMA immediately to overlap 100% of PCIe transfer with MMQ compute!
                    if (mv.tier != nullptr) {
                        if (!ck_cuda(cudaEventRecord((cudaEvent_t) ev_stage_free_[half], cs),
                                     "cudaEventRecord(stage_free)", err)) {
                            return false;
                        }
                        stage_in_use[half] = true;
                        if (cb + 2 < n_cold_batches) {
                            if (!enqueue_cold_dma(cb + 2)) return false;
                        }
                    }
                    run_mmq_group(act_cold, c0, n_act_res, cold_subs,
                                  cold_sub_start[(size_t) cb], cold_sub_start[(size_t) (cb + 1)]);
                } else {
                    for (int q = 0; q < cnt; ++q) {
                        const ActiveExpert& ae = act_cold[(size_t) (c0 + q)];
                        const uint8_t* slab = tier_stage + (size_t) (half * cold_half_slabs + q) * tier_stage_stride;
                        run_f16_expert(slab, ae.offset, ae.count);
                    }
                    if (mv.tier != nullptr) {
                        if (!ck_cuda(cudaEventRecord((cudaEvent_t) ev_stage_free_[half], cs),
                                     "cudaEventRecord(stage_free)", err)) {
                            return false;
                        }
                        stage_in_use[half] = true;
                        if (cb + 2 < n_cold_batches) {
                            if (!enqueue_cold_dma(cb + 2)) return false;
                        }
                    }
                }
            }

            // ---- Step 8: Fused post-MoE norm + add dense FFN + post-FFN norm + residual * layer_output_scale
            k_batch_post_moe_combine<<<(unsigned) T, 256, smem_n_bytes, cs>>>(
                d_x1, d_dy, d_rt_my, mv.post_ffw_norm_2[l], mv.post_ffw_norm[l], mv.out_scale[l], d_x, N, mv.eps);
        }

        // Copy only the final prompt token's post-layer-29 residual into `out_x_last`.
        if (offset + T == n_tok && out_x_last != nullptr) {
            if (!ck_cuda(cudaMemcpyAsync(out_x_last, d_x + (size_t) (T - 1) * (size_t) N,
                                         (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, cs),
                         "cudaMemcpyAsync(out_x_last)", err)) {
                return false;
            }
        }
        offset += T;
    }

    if (!ck_cuda(cudaGetLastError(), "final kernel launch check", err)) return false;
    // `release_guard` syncs streams and frees `arena_` + `mmq_ctx_` on exit so decode keeps full reserve_bytes.
    return true;
}

}  // namespace slender::models::gemma4

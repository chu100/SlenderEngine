// MR-7c P7b: DSpark speculative drafter (`mtp.safetensors`) — 100% sm_89 + sm_120 portable CUDA implementation.

#include "ink2_dspark.hpp"
#include "ink2_kernels.hpp"
#include "ink2_nvfp4.hpp"
#include "memory/detail.hpp"

#include <slender/artifact/safetensors_reader.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
#define DS_DP4A(a, b, c) __dp4a((a), (b), (c))
#else
__device__ __forceinline__ int ds_dp4a_sw(int a, int b, int c) {
    int s = c;
    s += (int) (signed char) (a & 0xFF) * (int) (signed char) (b & 0xFF);
    s += (int) (signed char) ((a >> 8) & 0xFF) * (int) (signed char) ((b >> 8) & 0xFF);
    s += (int) (signed char) ((a >> 16) & 0xFF) * (int) (signed char) ((b >> 16) & 0xFF);
    s += (int) (signed char) ((a >> 24) & 0xFF) * (int) (signed char) ((b >> 24) & 0xFF);
    return s;
}
#define DS_DP4A(a, b, c) ds_dp4a_sw((a), (b), (c))
#endif

namespace slender::ink2gpu {
namespace {

constexpr float kDsEps = 1e-6f;
constexpr float kDsRopeTheta = 1000000.0f;
constexpr int kProxyBlocks = NE / 128;        // 18 blocks of 128 elements per vocab row
constexpr int kProxyRowU2 = NE / 32;          // 72 uint2s (576 B) of 2-bit codes per vocab row (8-byte aligned!)
constexpr int kFoldBlocks = kDsRank / 128;    // 2 blocks of 128 elements per vocab row for fold_proxy
constexpr int kFoldRowU2 = kDsRank / 32;      // 8 uint2s (64 B) of 2-bit codes per vocab row (8-byte aligned!)
constexpr int kFoldBuildRows = 8;             // vocab rows per block in fused ds_build_fold_proxy_kernel
constexpr int kScreenTopK = 128;              // candidates passed from 2-bit screen to exact Q8_0 rescore
constexpr int kScreenChunks = 128;            // blocks screening vocab; each emits its top-1 -> 128 candidates!
constexpr int kDsSplits = 16;                 // split-K partitions for DSpark full-attention layer (layers[1])

struct Q8_1Blk {
    __half d;
    __half s;
    signed char qs[32];
};
static_assert(sizeof(Q8_1Blk) == 36, "Q8_1Blk 36B");

struct Q8_0Blk {
    __half d;
    signed char qs[32];
};
static_assert(sizeof(Q8_0Blk) == 34, "Q8_0Blk 34B");

struct NvFp4Blk {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(NvFp4Blk) == 36, "NvFp4Blk 36B");

struct NvFp4Mat {
    uint8_t* dev = nullptr;
    float scale = 1.0f;
    int n_out = 0;
    int n_in = 0;
    size_t bytes = 0;
};

__device__ __constant__ signed char kDsFp4Tab[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__device__ __forceinline__ float ds_warp_sum(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float ds_ue4m3_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu, m = x & 0x7u;
    return e == 0 ? (float) m * 0.0009765625f : __uint_as_float(((e + 119u) << 23) | (m << 20));
}

__device__ __forceinline__ int2 ds_kv_expand(int q4) {
    const uint32_t* t32 = (const uint32_t*) kDsFp4Tab;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t32[0], t32[1], q4 >> sh);
        const uint32_t hi = __byte_perm(t32[2], t32[3], q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ void ds_warp_store_q8_1(float v, Q8_1Blk* dst, int lane) {
    float amax = fabsf(v);
    for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
    int q = (int) lrintf(v * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    dst->qs[lane] = (signed char) q;
    float s = ds_warp_sum((float) q * d);
    if (lane == 0) {
        dst->d = __float2half(d);
        dst->s = __float2half(s);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Multi-column (1..8) NVFP4 x Q8_1 GEMM (`dp4a`, reads weight row ONCE for all `ncols` tokens!)
// Grid: (n_out / 4, 1), Block: 128 (4 warps = 4 output rows/block).
// ---------------------------------------------------------------------------------------------------------------
template <int MaxCols>
__global__ void ds_nvfp4_mat_q8_kernel(const NvFp4Blk* __restrict__ w, int nb64, float w_scale,
                                       const Q8_1Blk* __restrict__ xq, int ncols,
                                       float* __restrict__ out, int n_out, bool add_to_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_out) return;

    const NvFp4Blk* wr = w + (size_t) row * nb64;
    const int nk = nb64 * 2;
    const int xq_stride = nb64 * 2;  // Q8_1 blocks per row (n_in / 32)
    float acc[MaxCols];
#pragma unroll
    for (int c = 0; c < MaxCols; ++c) acc[c] = 0.0f;

    for (int k = lane; k < nk; k += 32) {
        const int kbx = k >> 1, iqs = 4 * (k & 1);
        int2 v0[2], v1[2];
        float sc[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
            v0[i] = ds_kv_expand(*(const int*) (wr[kbx].qs + 4 * iqs0));
            v1[i] = ds_kv_expand(*(const int*) (wr[kbx].qs + 4 * iqs1));
            sc[i] = ds_ue4m3_half(wr[kbx].d[is]);
        }
#pragma unroll
        for (int c = 0; c < MaxCols; ++c) {
            if (c >= ncols) break;
            const Q8_1Blk* bq0 = xq + (size_t) c * xq_stride + kbx * 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int is = (iqs + 2 * i) >> 1;
                const Q8_1Blk* bq8 = bq0 + (is >> 1);
                const int i8 = (is & 1) << 2;
                int sumi = DS_DP4A(v0[i].x, *(const int*) (bq8->qs + 4 * (i8 + 0)), 0);
                sumi = DS_DP4A(v0[i].y, *(const int*) (bq8->qs + 4 * (i8 + 2)), sumi);
                sumi = DS_DP4A(v1[i].x, *(const int*) (bq8->qs + 4 * (i8 + 1)), sumi);
                sumi = DS_DP4A(v1[i].y, *(const int*) (bq8->qs + 4 * (i8 + 3)), sumi);
                acc[c] += sc[i] * __low2float(*reinterpret_cast<const half2*>(&bq8->d)) * (float) sumi;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MaxCols; ++c) {
        if (c >= ncols) break;
        const float v = ds_warp_sum(acc[c]) * w_scale;
        if (lane == 0) {
            if (add_to_out) out[(size_t) c * n_out + row] += v;
            else out[(size_t) c * n_out + row] = v;
        }
    }
}

void ds_nvfp4_mat_q8(const NvFp4Mat& m, const Q8_1Blk* xq, int ncols, float* out, bool add_to_out, cudaStream_t s) {
    const int nb64 = m.n_in / 64;
    const unsigned blocks = (unsigned) ((m.n_out + 3) / 4);
    if (ncols <= 1) {
        ds_nvfp4_mat_q8_kernel<1><<<blocks, 128, 0, s>>>((const NvFp4Blk*) m.dev, nb64, m.scale, xq, ncols, out, m.n_out, add_to_out);
    } else if (ncols <= 4) {
        ds_nvfp4_mat_q8_kernel<4><<<blocks, 128, 0, s>>>((const NvFp4Blk*) m.dev, nb64, m.scale, xq, ncols, out, m.n_out, add_to_out);
    } else {
        ds_nvfp4_mat_q8_kernel<8><<<blocks, 128, 0, s>>>((const NvFp4Blk*) m.dev, nb64, m.scale, xq, ncols, out, m.n_out, add_to_out);
    }
}

// Fused RMSNorm -> Q8_1 (and optional F32 output) for `ncols` rows of width `e`.
__global__ void ds_rmsnorm_q8_kernel(const float* x, const float* __restrict__ w,
                                     float* out_f32, Q8_1Blk* __restrict__ out_q8,
                                     int e, int ncols) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sh_x[NE];
    __shared__ float sh_red[8];
    const int e4 = e >> 2;
    const float4* x4 = (const float4*) (x + (size_t) col * e);
    float ss = 0.0f;
    for (int i = tid; i < e4; i += 256) {
        const float4 v = x4[i];
        ((float4*) sh_x)[i] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = ds_warp_sum(ss);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < 8 ? sh_red[lane] : 0.0f;
        t = ds_warp_sum(t);
        if (lane == 0) sh_red[0] = rsqrtf(t / (float) e + kDsEps);
    }
    __syncthreads();
    const float iv = sh_red[0];
    const float4* w4 = (const float4*) w;
    for (int i = tid; i < e4; i += 256) {
        float4 v = ((const float4*) sh_x)[i];
        const float4 wv = w4[i];
        v.x *= iv * wv.x; v.y *= iv * wv.y; v.z *= iv * wv.z; v.w *= iv * wv.w;
        ((float4*) sh_x)[i] = v;
    }
    __syncthreads();
    if (out_f32 != nullptr) {
        float4* dst4 = (float4*) (out_f32 + (size_t) col * e);
        for (int i = tid; i < e4; i += 256) dst4[i] = ((const float4*) sh_x)[i];
    }
    if (out_q8 != nullptr) {
        const int nb = e >> 5;
        Q8_1Blk* qdst = out_q8 + (size_t) col * nb;
        for (int b = warp; b < nb; b += 8) ds_warp_store_q8_1(sh_x[b * 32 + lane], qdst + b, lane);
    }
}

// Quantize F32 [ncols][e] -> Q8_1 (1 warp per 32-elem block).
__global__ void ds_quant_q8_kernel(const float* __restrict__ x, Q8_1Blk* __restrict__ q, int e, int ncols) {
    const int nb = e >> 5;
    const int col = blockIdx.y;
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    if (col >= ncols || b >= nb) return;
    const float v = x[(size_t) col * e + b * 32 + lane];
    ds_warp_store_q8_1(v, q + (size_t) col * nb + b, lane);
}

// SwiGLU (silu(g) * u) -> Q8_1 directly! Grid: (kDsMlp/32, ncols), Block: 32.
__global__ void ds_swiglu_q8_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                    Q8_1Blk* __restrict__ out_q8, int n_ff, int ncols) {
    const int col = blockIdx.y;
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const int nb = n_ff >> 5;
    if (col >= ncols || b >= nb) return;
    const size_t idx = (size_t) col * n_ff + b * 32 + lane;
    const float gv = g[idx];
    const float v = (gv / (1.0f + expf(-gv))) * u[idx];
    ds_warp_store_q8_1(v, out_q8 + (size_t) col * nb + b, lane);
}

// Fuse 4 target taps with `alpha[mix][0..3]`, apply RMSNorm * norm_w -> F32 (and optional Q8_1).
// Grid: (ncols, 1), Block: 256.
__global__ void ds_mix_taps_kernel(const float* __restrict__ t0, const float* __restrict__ t1,
                                   const float* __restrict__ t2, const float* __restrict__ t3,
                                   const float* __restrict__ alpha4, const float* __restrict__ norm_w,
                                   float* __restrict__ out_f32, Q8_1Blk* __restrict__ out_q8,
                                   int ring_pos0, int ring_cap, int ncols) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float a0 = alpha4[0], a1 = alpha4[1], a2 = alpha4[2], a3 = alpha4[3];
    __shared__ float sh_x[NE];
    __shared__ float sh_red[8];
    const int e4 = NE >> 2;
    const size_t off4 = (size_t) col * e4;
    const float4* p0 = (const float4*) t0 + off4;
    const float4* p1 = (const float4*) t1 + off4;
    const float4* p2 = (const float4*) t2 + off4;
    const float4* p3 = (const float4*) t3 + off4;
    float ss = 0.0f;
    for (int i = tid; i < e4; i += 256) {
        const float4 v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i];
        float4 m;
        m.x = a0 * v0.x + a1 * v1.x + a2 * v2.x + a3 * v3.x;
        m.y = a0 * v0.y + a1 * v1.y + a2 * v2.y + a3 * v3.y;
        m.z = a0 * v0.z + a1 * v1.z + a2 * v2.z + a3 * v3.z;
        m.w = a0 * v0.w + a1 * v1.w + a2 * v2.w + a3 * v3.w;
        ((float4*) sh_x)[i] = m;
        ss += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
    }
    ss = ds_warp_sum(ss);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < 8 ? sh_red[lane] : 0.0f;
        t = ds_warp_sum(t);
        if (lane == 0) sh_red[0] = rsqrtf(t / (float) NE + kDsEps);
    }
    __syncthreads();
    const float iv = sh_red[0];
    const float4* w4 = (const float4*) norm_w;
    for (int i = tid; i < e4; i += 256) {
        float4 v = ((const float4*) sh_x)[i];
        const float4 wv = w4[i];
        v.x *= iv * wv.x; v.y *= iv * wv.y; v.z *= iv * wv.z; v.w *= iv * wv.w;
        ((float4*) sh_x)[i] = v;
    }
    __syncthreads();
    if (out_f32 != nullptr) {
        const int dst_row = ring_cap > 0 ? ((ring_pos0 + col) % ring_cap) : col;
        float4* dst4 = (float4*) (out_f32 + (size_t) dst_row * NE);
        for (int i = tid; i < e4; i += 256) dst4[i] = ((const float4*) sh_x)[i];
    }
    if (out_q8 != nullptr) {
        const int nb = NE >> 5;
        Q8_1Blk* qdst = out_q8 + (size_t) col * nb;
        for (int b = warp; b < nb; b += 8) ds_warp_store_q8_1(sh_x[b * 32 + lane], qdst + b, lane);
    }
}

// Per-head RMSNorm + NeoX RoPE (half-split: pair `(d, d + 64)`) + optional per-head int8 KV cache store!
// Grid: dim3(n_heads, ncols), Block: 64 (each thread handles pair `(d, d + 64)`!).
__global__ void ds_head_norm_rope_kernel(float* __restrict__ x, const float* __restrict__ norm_w,
                                         int8_t* __restrict__ cache_k, __half* __restrict__ cache_ks,
                                         const float* __restrict__ src_v,
                                         int8_t* __restrict__ cache_v, __half* __restrict__ cache_vs,
                                         int n_heads, int pos0, const int32_t* __restrict__ pos0_d,
                                         int cap, int ncols) {
    const int h = blockIdx.x;
    const int col = blockIdx.y;
    const int d = threadIdx.x;  // 0..63
    if (h >= n_heads || col >= ncols) return;

    float* xp = x + (size_t) col * n_heads * HD + (size_t) h * HD;
    const float a0 = xp[d];
    const float a1 = xp[d + 64];
    float ss = a0 * a0 + a1 * a1;
    // 64 threads = 2 warps
    __shared__ float sh_ss[2];
    const int warp = d >> 5, lane = d & 31;
    ss = ds_warp_sum(ss);
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    const float iv = rsqrtf((sh_ss[0] + sh_ss[1]) / (float) HD + kDsEps);
    const float v0 = a0 * iv * norm_w[d];
    const float v1 = a1 * iv * norm_w[d + 64];

    const int pos = (pos0_d != nullptr ? *pos0_d : pos0) + col;
    const float inv_freq = powf(kDsRopeTheta, -2.0f * (float) d / (float) HD);
    const float ang = (float) pos * inv_freq;
    float s, c;
    sincosf(ang, &s, &c);
    const float r0 = v0 * c - v1 * s;
    const float r1 = v0 * s + v1 * c;

    if (cache_k != nullptr) {
        const int cell = pos % cap;
        // Per-head symmetric int8 quantization for K (`r0, r1`)
        float km = fmaxf(fabsf(r0), fabsf(r1));
        for (int off = 16; off; off >>= 1) km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
        if (lane == 0) sh_ss[warp] = km;
        __syncthreads();
        const float kmax = fmaxf(sh_ss[0], sh_ss[1]);
        const float kd = kmax * (1.0f / 127.0f);
        const float kinv = kd > 0.0f ? (1.0f / kd) : 0.0f;
        int8_t* ck = cache_k + (size_t) cell * n_heads * HD + (size_t) h * HD;
        int q0 = (int) lrintf(r0 * kinv), q1 = (int) lrintf(r1 * kinv);
        ck[d] = (int8_t) (q0 < -127 ? -127 : (q0 > 127 ? 127 : q0));
        ck[d + 64] = (int8_t) (q1 < -127 ? -127 : (q1 > 127 ? 127 : q1));
        if (d == 0) cache_ks[(size_t) cell * n_heads + h] = __float2half_rn(kd);
        if (cache_v != nullptr && src_v != nullptr) {
            const float* vp = src_v + (size_t) col * n_heads * HD + (size_t) h * HD;
            const float vv0 = vp[d], vv1 = vp[d + 64];
            float vm = fmaxf(fabsf(vv0), fabsf(vv1));
            for (int off = 16; off; off >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
            if (lane == 0) sh_ss[warp] = vm;
            __syncthreads();
            const float vmax = fmaxf(sh_ss[0], sh_ss[1]);
            const float vd = vmax * (1.0f / 127.0f);
            const float vinv = vd > 0.0f ? (1.0f / vd) : 0.0f;
            int8_t* cv = cache_v + (size_t) cell * n_heads * HD + (size_t) h * HD;
            int vq0 = (int) lrintf(vv0 * vinv), vq1 = (int) lrintf(vv1 * vinv);
            cv[d] = (int8_t) (vq0 < -127 ? -127 : (vq0 > 127 ? 127 : vq0));
            cv[d + 64] = (int8_t) (vq1 < -127 ? -127 : (vq1 > 127 ? 127 : vq1));
            if (d == 0) cache_vs[(size_t) cell * n_heads + h] = __float2half_rn(vd);
        }
    } else {
        xp[d] = r0;
        xp[d + 64] = r1;
    }
}

// DFlare cross+self attention for all 8 block rows:
// Every block row `r` (0..7) attends to context cells `[lo, pos0)` in per-head int8 KV cache AND all 8 block rows `0..7` (F32).
// Grid: dim3(NHEADS=24, kDsBlock=8), Block: 128 (4 warps; 1 thread per head dim for V accumulation!).
__global__ void ds_block_attn_kernel(const float* __restrict__ q_blk,
                                     const float* __restrict__ k_blk, const float* __restrict__ v_blk,
                                     const int8_t* __restrict__ ck_ctx, const __half* __restrict__ cks_ctx,
                                     const int8_t* __restrict__ cv_ctx, const __half* __restrict__ cvs_ctx,
                                     float* __restrict__ out, const int32_t* __restrict__ pos0_d,
                                     int is_local, int cap) {
    const int pos0 = *pos0_d;
    const int win = is_local ? kDsWindow : (cap - 16);
    const int lo = pos0 > win ? (pos0 - win) : 0;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127 (== HD!)
    const int warp = tid >> 5, lane = tid & 31;
    const int kvh = h / (NHEADS / NKVH);
    const float* qh = q_blk + (size_t) row * NHEADS * HD + (size_t) h * HD;
    constexpr float kScale = 0.08838834764831844f;  // 1/sqrt(128)

    __shared__ float sh_q[HD];
    __shared__ float sh_sc[128];
    __shared__ float sh_red[4];
    __shared__ float sh_m;
    __shared__ float sh_sum;

    sh_q[tid] = qh[tid];
    __syncthreads();

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc = 0.0f;

    // 1. Context cells [lo, pos0) in tiles of 128
    for (int t0 = lo; t0 < pos0; t0 += 128) {
        const int nt = (pos0 - t0 < 128) ? (pos0 - t0) : 128;
        // 4 warps compute scores for nt keys (each warp computes 1 key at a time across 32 lanes = 4 dims/lane)
        for (int j = warp; j < nt; j += 4) {
            const int cell = (t0 + j) % cap;
            const int8_t* kh = ck_ctx + (size_t) cell * NKVH * HD + (size_t) kvh * HD;
            const float ks = __half2float(cks_ctx[(size_t) cell * NKVH + kvh]);
            float dot = 0.0f;
            const int d0 = lane * 4;
            dot += sh_q[d0 + 0] * (float) kh[d0 + 0];
            dot += sh_q[d0 + 1] * (float) kh[d0 + 1];
            dot += sh_q[d0 + 2] * (float) kh[d0 + 2];
            dot += sh_q[d0 + 3] * (float) kh[d0 + 3];
            dot = ds_warp_sum(dot) * ks;
            if (lane == 0) sh_sc[j] = dot * kScale;
        }
        __syncthreads();
        // Compute block max cleanly:
        float lm = (tid < nt) ? sh_sc[tid] : -1e30f;
        for (int off = 16; off; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, off));
        if (lane == 0) sh_red[warp] = lm;
        __syncthreads();
        if (tid == 0) {
            float mx = m_run;
            for (int w = 0; w < 4; ++w) mx = fmaxf(mx, sh_red[w]);
            sh_m = mx;
        }
        __syncthreads();
        const float m_new = sh_m;
        const float corr = expf(m_run - m_new);
        float p = (tid < nt) ? expf(sh_sc[tid] - m_new) : 0.0f;
        if (tid < nt) sh_sc[tid] = p;
        const float wsum = ds_warp_sum(p);
        if (lane == 0) sh_red[warp] = wsum;
        __syncthreads();
        if (tid == 0) sh_sum = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
        __syncthreads();
        l_run = l_run * corr + sh_sum;
        acc *= corr;
        for (int j = 0; j < nt; ++j) {
            const int cell = (t0 + j) % cap;
            const int8_t* vh = cv_ctx + (size_t) cell * NKVH * HD + (size_t) kvh * HD;
            const float vs = __half2float(cvs_ctx[(size_t) cell * NKVH + kvh]);
            acc += (sh_sc[j] * vs) * (float) vh[tid];
        }
        m_run = m_new;
        __syncthreads();
    }

    // 2. All 8 block rows [0..7] (non-causal)
    for (int j = warp; j < kDsBlock; j += 4) {
        const float* kh = k_blk + (size_t) j * NKVH * HD + (size_t) kvh * HD;
        const int d0 = lane * 4;
        float dot = sh_q[d0 + 0] * kh[d0 + 0] + sh_q[d0 + 1] * kh[d0 + 1] +
                    sh_q[d0 + 2] * kh[d0 + 2] + sh_q[d0 + 3] * kh[d0 + 3];
        dot = ds_warp_sum(dot);
        if (lane == 0) sh_sc[j] = dot * kScale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = m_run;
        for (int j = 0; j < kDsBlock; ++j) mx = fmaxf(mx, sh_sc[j]);
        sh_m = mx;
    }
    __syncthreads();
    const float m_new = sh_m;
    const float corr = expf(m_run - m_new);
    if (tid == 0) {
        float s = 0.0f;
        for (int j = 0; j < kDsBlock; ++j) {
            sh_sc[j] = expf(sh_sc[j] - m_new);
            s += sh_sc[j];
        }
        sh_sum = s;
    }
    __syncthreads();
    l_run = l_run * corr + sh_sum;
    acc *= corr;
    for (int j = 0; j < kDsBlock; ++j) {
        const float* vh = v_blk + (size_t) j * NKVH * HD + (size_t) kvh * HD;
        acc += sh_sc[j] * vh[tid];
    }
    out[(size_t) row * NHEADS * HD + (size_t) h * HD + tid] = acc / l_run;
}

// MR-7c P7b Tier 2b: Split-K + GQA-3 + 8-row shared-KV attention for DSpark's full-attention layer (layers[1]).
// Reads each 50K int8 KV row ONCE coalesced across 32 lanes for ALL 3 GQA heads x 8 block rows (24x less KV BW)
// and partitions the context across kDsSplits=16 blocks per KV head (128 blocks total -> 3.5 blocks/SM).
__global__ void ds_block_attn_splitk_kernel(const float* __restrict__ q_blk,
                                            const int8_t* __restrict__ ck_ctx, const __half* __restrict__ cks_ctx,
                                            const int8_t* __restrict__ cv_ctx, const __half* __restrict__ cvs_ctx,
                                            float* __restrict__ partial, const int32_t* __restrict__ pos0_d,
                                            int cap) {
    constexpr int kGqa = NHEADS / NKVH;  // 3
    constexpr float kScale = 0.08838834764831844f;  // 1/sqrt(128)
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int h0 = kvh * kGqa;
    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5, lane = tid & 31;
    const int d0 = lane * 4;

    const int pos0 = *pos0_d;
    const int win = cap - 16;
    const int lo = pos0 > win ? (pos0 - win) : 0;
    const int total_k = pos0 - lo;
    const int split_len = (total_k + kDsSplits - 1) / kDsSplits;
    const int s0 = lo + split * split_len;
    int s1 = s0 + split_len;
    if (s1 > pos0) s1 = pos0;

    __shared__ float sh_q[kGqa][kDsBlock][HD];
    __shared__ float sh_sc[kGqa][kDsBlock][128];
    __shared__ float sh_vred[4][HD];
    __shared__ float sh_red[kGqa * kDsBlock][4];
    __shared__ float sh_m[kGqa * kDsBlock];
    __shared__ float sh_m_run[kGqa * kDsBlock];
    __shared__ float sh_sum[kGqa * kDsBlock];

    for (int g = 0; g < kGqa; ++g) {
        const int h = h0 + g;
        for (int r = 0; r < kDsBlock; ++r) {
            sh_q[g][r][tid] = q_blk[((size_t) r * NHEADS + h) * HD + tid];
        }
    }
    if (tid < kGqa * kDsBlock) sh_m_run[tid] = -1e30f;
    __syncthreads();

    float l_run[kGqa][kDsBlock];
    float acc[kGqa][kDsBlock][4];
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
#pragma unroll
        for (int r = 0; r < kDsBlock; ++r) {
            l_run[g][r] = 0.0f;
            acc[g][r][0] = acc[g][r][1] = acc[g][r][2] = acc[g][r][3] = 0.0f;
        }
    }

    for (int t0 = s0; t0 < s1; t0 += 128) {
        const int nt = (s1 - t0 < 128) ? (s1 - t0) : 128;
        // 1. Coalesced vectorized int8 K load shared across 3 GQA heads x 8 block rows
        for (int j = warp; j < nt; j += 4) {
            const int cell = (t0 + j) % cap;
            const int8_t* kh = ck_ctx + (size_t) cell * NKVH * HD + (size_t) kvh * HD;
            const float ks = __half2float(cks_ctx[(size_t) cell * NKVH + kvh]) * kScale;
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kh + d0));
            const float k0 = (float) (int8_t) (k4 & 0xFFu);
            const float k1 = (float) (int8_t) ((k4 >> 8) & 0xFFu);
            const float k2 = (float) (int8_t) ((k4 >> 16) & 0xFFu);
            const float k3 = (float) (int8_t) ((k4 >> 24) & 0xFFu);
#pragma unroll
            for (int g = 0; g < kGqa; ++g) {
#pragma unroll
                for (int r = 0; r < kDsBlock; ++r) {
                    const float dot = ds_warp_sum(sh_q[g][r][d0 + 0] * k0 + sh_q[g][r][d0 + 1] * k1 +
                                                  sh_q[g][r][d0 + 2] * k2 + sh_q[g][r][d0 + 3] * k3);
                    if (lane == 0) sh_sc[g][r][j] = dot * ks;
                }
            }
        }
        __syncthreads();

        // 2. Batched online softmax (only 4 __syncthreads() total!)
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
#pragma unroll
            for (int r = 0; r < kDsBlock; ++r) {
                float lm = (tid < nt) ? sh_sc[g][r][tid] : -1e30f;
                for (int off = 16; off; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, off));
                if (lane == 0) sh_red[g * kDsBlock + r][warp] = lm;
            }
        }
        __syncthreads();
        if (tid < kGqa * kDsBlock) {
            float mx = sh_m_run[tid];
            for (int w = 0; w < 4; ++w) mx = fmaxf(mx, sh_red[tid][w]);
            sh_m[tid] = mx;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
#pragma unroll
            for (int r = 0; r < kDsBlock; ++r) {
                const float m_new = sh_m[g * kDsBlock + r];
                float p = (tid < nt) ? expf(sh_sc[g][r][tid] - m_new) : 0.0f;
                if (tid < nt) sh_sc[g][r][tid] = p;
                const float wsum = ds_warp_sum(p);
                if (lane == 0) sh_red[g * kDsBlock + r][warp] = wsum;
            }
        }
        __syncthreads();
        if (tid < kGqa * kDsBlock) {
            sh_sum[tid] = sh_red[tid][0] + sh_red[tid][1] + sh_red[tid][2] + sh_red[tid][3];
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
#pragma unroll
            for (int r = 0; r < kDsBlock; ++r) {
                const float m_new = sh_m[g * kDsBlock + r];
                const float m_old = sh_m_run[g * kDsBlock + r];
                const float corr = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
                l_run[g][r] = l_run[g][r] * corr + sh_sum[g * kDsBlock + r];
                acc[g][r][0] *= corr;
                acc[g][r][1] *= corr;
                acc[g][r][2] *= corr;
                acc[g][r][3] *= corr;
            }
        }
        __syncthreads();
        if (tid < kGqa * kDsBlock) sh_m_run[tid] = sh_m[tid];

        // 3. ZERO-BARRIER coalesced 4-warp register V pass!
        for (int j = warp; j < nt; j += 4) {
            const int cell = (t0 + j) % cap;
            const int8_t* vh = cv_ctx + (size_t) cell * NKVH * HD + (size_t) kvh * HD;
            const float vs = __half2float(cvs_ctx[(size_t) cell * NKVH + kvh]);
            const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(vh + d0));
            const float v0 = vs * (float) (int8_t) (v4 & 0xFFu);
            const float v1 = vs * (float) (int8_t) ((v4 >> 8) & 0xFFu);
            const float v2 = vs * (float) (int8_t) ((v4 >> 16) & 0xFFu);
            const float v3 = vs * (float) (int8_t) ((v4 >> 24) & 0xFFu);
#pragma unroll
            for (int g = 0; g < kGqa; ++g) {
#pragma unroll
                for (int r = 0; r < kDsBlock; ++r) {
                    const float p = sh_sc[g][r][j];
                    acc[g][r][0] += p * v0;
                    acc[g][r][1] += p * v1;
                    acc[g][r][2] += p * v2;
                    acc[g][r][3] += p * v3;
                }
            }
        }
        __syncthreads();
    }

    // Final 4-warp reduction (ONCE per kernel! Unrolled -> ZERO local stack spill!)
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        const int h = h0 + g;
#pragma unroll
        for (int r = 0; r < kDsBlock; ++r) {
            sh_vred[warp][d0 + 0] = acc[g][r][0];
            sh_vred[warp][d0 + 1] = acc[g][r][1];
            sh_vred[warp][d0 + 2] = acc[g][r][2];
            sh_vred[warp][d0 + 3] = acc[g][r][3];
            __syncthreads();
            float* p = partial + (((size_t) split * NHEADS + h) * kDsBlock + r) * (HD + 2);
            if (tid == 0) {
                p[0] = sh_m_run[g * kDsBlock + r];
                p[1] = l_run[g][r];
            }
            p[2 + tid] = sh_vred[0][tid] + sh_vred[1][tid] + sh_vred[2][tid] + sh_vred[3][tid];
            __syncthreads();
        }
    }
}

// Combine kDsSplits partials + the 8 non-causal block rows (k_blk, v_blk) for layers[1].
// Grid: dim3(NHEADS=24, kDsBlock=8), Block: 128.
__global__ void ds_block_attn_combine_kernel(const float* __restrict__ q_blk,
                                             const float* __restrict__ k_blk, const float* __restrict__ v_blk,
                                             const float* __restrict__ partial, float* __restrict__ out) {
    constexpr float kScale = 0.08838834764831844f;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5, lane = tid & 31;
    const int kvh = h / (NHEADS / NKVH);

    __shared__ float sh_q[HD];
    __shared__ float sh_sc[kDsBlock];
    __shared__ float sh_m;
    __shared__ float sh_sum;
    sh_q[tid] = q_blk[((size_t) row * NHEADS + h) * HD + tid];
    __syncthreads();

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < kDsSplits; ++s) {
        const float* p = partial + (((size_t) s * NHEADS + h) * kDsBlock + row) * (HD + 2);
        const float ms = p[0];
        const float ls = p[1];
        if (ls <= 0.0f) continue;
        const float mn = fmaxf(m_run, ms);
        const float c_old = (l_run > 0.0f) ? expf(m_run - mn) : 0.0f;
        const float c_new = expf(ms - mn);
        acc = acc * c_old + p[2 + tid] * c_new;
        l_run = l_run * c_old + ls * c_new;
        m_run = mn;
    }

    // Fold the 8 non-causal block rows [0..7]
    for (int j = warp; j < kDsBlock; j += 4) {
        const float* kh = k_blk + (size_t) j * NKVH * HD + (size_t) kvh * HD;
        const int d0 = lane * 4;
        const float dot = ds_warp_sum(sh_q[d0 + 0] * kh[d0 + 0] + sh_q[d0 + 1] * kh[d0 + 1] +
                                      sh_q[d0 + 2] * kh[d0 + 2] + sh_q[d0 + 3] * kh[d0 + 3]);
        if (lane == 0) sh_sc[j] = dot * kScale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = m_run;
        for (int j = 0; j < kDsBlock; ++j) mx = fmaxf(mx, sh_sc[j]);
        sh_m = mx;
    }
    __syncthreads();
    const float m_new = sh_m;
    const float corr = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
    if (tid == 0) {
        float s = 0.0f;
        for (int j = 0; j < kDsBlock; ++j) {
            sh_sc[j] = expf(sh_sc[j] - m_new);
            s += sh_sc[j];
        }
        sh_sum = s;
    }
    __syncthreads();
    l_run = l_run * corr + sh_sum;
    acc *= corr;
    for (int j = 0; j < kDsBlock; ++j) {
        const float* vh = v_blk + (size_t) j * NKVH * HD + (size_t) kvh * HD;
        acc += sh_sc[j] * vh[tid];
    }
    out[(size_t) row * NHEADS * HD + (size_t) h * HD + tid] = acc / l_run;
}

// Fill block rows 1..7 with `mask_embed` (row 0 already has `rms(embed(anchor)) * tok_norm`).
__global__ void ds_fill_masks_kernel(float* __restrict__ x, const float* __restrict__ mask) {
    const int row = 1 + blockIdx.y;  // 1..7
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < NE) x[(size_t) row * NE + i] = mask[i];
}

// BF16 GEMV/GEMM helper for small Markov matrices (`w [n_out, n_in]`, `x [ncols, n_in]`, optional `bias [n_out]`).
// Grid: dim3((n_out + 3)/4, ncols), Block: 128 (4 warps).
__global__ void ds_bf16_mat_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                   const float* __restrict__ bias, float* __restrict__ out,
                                   int n_in, int n_out, int ncols, const int32_t* __restrict__ f_ring_pos_d = nullptr) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int col = blockIdx.y;
    if (row >= n_out || col >= ncols) return;
    const uint16_t* wr = w + (size_t) row * n_in;
    const int xrow = (f_ring_pos_d != nullptr) ? ((*f_ring_pos_d > 0) ? ((*f_ring_pos_d - 1) % kDsFrRing) : 0) : col;
    const float* xr = x + (size_t) xrow * n_in;
    float acc = 0.0f;
    for (int i = lane * 2; i < n_in; i += 64) {
        const __nv_bfloat162 bv = *reinterpret_cast<const __nv_bfloat162*>(wr + i);
        const float2 fv = __bfloat1622float2(bv);
        acc += fv.x * xr[i] + fv.y * xr[i + 1];
    }
    acc = ds_warp_sum(acc);
    if (lane == 0) out[(size_t) col * n_out + row] = acc + (bias ? bias[row] : 0.0f);
}

// Markov RNN step `i` (1 block of 256 threads):
//   raw[0..767] = ctx_h[i] + ctx_f + w_sp @ [state ; markov_w1[prev]]
//   gate = sigmoid(raw[0:256]), state = gate * state + (1 - gate) * tanh(raw[256:512]), latent = tanh(raw[512:768])
__global__ void ds_markov_step_kernel(const float* __restrict__ ctx_h_i, const float* __restrict__ ctx_f,
                                      const uint16_t* __restrict__ w_sp, const uint16_t* __restrict__ markov_w1,
                                      const int32_t* __restrict__ prev_tok_d,
                                      float* __restrict__ state, float* __restrict__ latent,
                                      Q8_1Blk* __restrict__ latent_q8 = nullptr) {
    const int tid = threadIdx.x;  // 0..255
    __shared__ float sh_sp[2 * kDsRank];  // [state(256) ; w1[prev](256)]
    sh_sp[tid] = state[tid];
    const int prev = *prev_tok_d;
    const uint16_t* w1_row = markov_w1 + (size_t) prev * kDsRank;
    sh_sp[kDsRank + tid] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w1_row[tid]));
    __syncthreads();

    // Compute 3 rows per thread: r0 = tid (gate), r1 = tid + 256 (cand), r2 = tid + 512 (latent)
    float raw[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int r = p * kDsRank + tid;
        const uint16_t* wr = w_sp + (size_t) r * (2 * kDsRank);
        float acc = ctx_h_i[r] + ctx_f[r];
        for (int k = 0; k < 2 * kDsRank; k += 2) {
            const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wr + k));
            acc += fv.x * sh_sp[k] + fv.y * sh_sp[k + 1];
        }
        raw[p] = acc;
    }
    const float gate = 1.0f / (1.0f + expf(-raw[0]));
    state[tid] = gate * sh_sp[tid] + (1.0f - gate) * tanhf(raw[1]);
    const float lat = tanhf(raw[2]);
    latent[tid] = lat;
    if (latent_q8 != nullptr) {
        ds_warp_store_q8_1(lat, latent_q8 + (tid >> 5), tid & 31);
    }
}

// Compute `v = h[i+1] + hidden_out @ latent + hidden_out_bias` and quantize `v` directly to Q8_1!
// Grid: (NE / 32 = 72), Block: 32 (1 warp per 32 output rows!).
__global__ void ds_hidden_out_q8_kernel(const float* __restrict__ h_row,
                                        const uint16_t* __restrict__ hidden_out_w,
                                        const float* __restrict__ hidden_out_b,
                                        const float* __restrict__ latent,
                                        Q8_1Blk* __restrict__ out_q8) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const int row = blk * 32 + lane;
    __shared__ float sh_lat[kDsRank];
    for (int k = lane; k < kDsRank; k += 32) sh_lat[k] = latent[k];
    __syncthreads();

    const uint16_t* wr = hidden_out_w + (size_t) row * kDsRank;
    float acc = h_row[row] + hidden_out_b[row];
    for (int k = 0; k < kDsRank; k += 2) {
        const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wr + k));
        acc += fv.x * sh_lat[k] + fv.y * sh_lat[k + 1];
    }
    ds_warp_store_q8_1(acc, out_q8 + blk, lane);
}

// ---------------------------------------------------------------------------------------------------------------
// 2-bit `head_proxy` builder + fast 2-bit screen + exact Q8_0 rescore (~0.28 ms/draft!)
// ---------------------------------------------------------------------------------------------------------------

// Build planar 8-byte aligned 2-bit `head_proxy` (`d2 [vocab][18]` + `codes [vocab][72] uint2`) on GPU (~10 ms).
// Grid: (N_VOCAB_UNPADDED), Block: 18 (1 thread per 128-elem block).
__global__ void ds_build_head_proxy_kernel(const uint8_t* __restrict__ head_q8,
                                           __half* __restrict__ proxy_d2,
                                           uint2* __restrict__ proxy_codes, int n_vocab) {
    const int row = blockIdx.x;
    const int b = threadIdx.x;  // 0..17 (kProxyBlocks = 18)
    if (row >= n_vocab || b >= kProxyBlocks) return;
    const Q8_0Blk* q8 = (const Q8_0Blk*) (head_q8 + (size_t) row * (NE / 32) * 34) + b * 4;
    float vals[128];
    float amax = 0.0f;
    for (int sub = 0; sub < 4; ++sub) {
        const float d = __half2float(q8[sub].d);
        for (int i = 0; i < 32; ++i) {
            const float v = d * (float) q8[sub].qs[i];
            vals[sub * 32 + i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    // Symmetric 2-bit codebook {-3, -1, +1, +3} = 2*code - 3: scale d = amax / 3.0f
    const float d2 = amax * (1.0f / 3.0f);
    const float inv = d2 > 0.0f ? (1.0f / d2) : 0.0f;
    proxy_d2[(size_t) row * kProxyBlocks + b] = __float2half_rn(d2);
    uint2* dst_u2 = proxy_codes + (size_t) row * kProxyRowU2 + b * 4;
    for (int sub = 0; sub < 4; ++sub) {
        uint32_t w0 = 0, w1 = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t p0 = 0, p1 = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float x0 = vals[sub * 32 + j * 4 + u] * inv;
                const uint8_t c0 = (x0 < -2.0f) ? 0u : (x0 < 0.0f ? 1u : (x0 < 2.0f ? 2u : 3u));
                p0 |= (uint8_t) (c0 << (2 * u));
                const float x1 = vals[sub * 32 + 16 + j * 4 + u] * inv;
                const uint8_t c1 = (x1 < -2.0f) ? 0u : (x1 < 0.0f ? 1u : (x1 < 2.0f ? 2u : 3u));
                p1 |= (uint8_t) (c1 << (2 * u));
            }
            w0 |= ((uint32_t) p0) << (8 * j);
            w1 |= ((uint32_t) p1) << (8 * j);
        }
        dst_u2[sub] = make_uint2(w0, w1);
    }
}

// Generic FP32 version of `ds_build_head_proxy_kernel` for non-Q8_0 target `output.weight`
// (Q6_K, Q4_K, Q5_K, Q4_0, IQ4_XS, F16, BF16, etc., dequantized in chunks at open() time).
__global__ void ds_build_head_proxy_f32_kernel(const float* __restrict__ head_f32,
                                               __half* __restrict__ proxy_d2,
                                               uint2* __restrict__ proxy_codes, int n_rows) {
    const int row = (int) blockIdx.x;
    const int b = (int) threadIdx.x;  // 0..17 (kProxyBlocks = 18)
    if (row >= n_rows || b >= kProxyBlocks) return;
    const float* src = head_f32 + (size_t) row * NE + b * 128;
    float vals[128];
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float v = src[i];
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const float d2 = amax * (1.0f / 3.0f);
    const float inv = d2 > 0.0f ? (1.0f / d2) : 0.0f;
    proxy_d2[(size_t) row * kProxyBlocks + b] = __float2half_rn(d2);
    uint2* dst_u2 = proxy_codes + (size_t) row * kProxyRowU2 + b * 4;
    for (int sub = 0; sub < 4; ++sub) {
        uint32_t w0 = 0, w1 = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t p0 = 0, p1 = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float x0 = vals[sub * 32 + j * 4 + u] * inv;
                const uint8_t c0 = (x0 < -2.0f) ? 0u : (x0 < 0.0f ? 1u : (x0 < 2.0f ? 2u : 3u));
                p0 |= (uint8_t) (c0 << (2 * u));
                const float x1 = vals[sub * 32 + 16 + j * 4 + u] * inv;
                const uint8_t c1 = (x1 < -2.0f) ? 0u : (x1 < 0.0f ? 1u : (x1 < 2.0f ? 2u : 3u));
                p1 |= (uint8_t) (c1 << (2 * u));
            }
            w0 |= ((uint32_t) p0) << (8 * j);
            w1 |= ((uint32_t) p1) << (8 * j);
        }
        dst_u2[sub] = make_uint2(w0, w1);
    }
}

__device__ __forceinline__ int ds_unpack_2bit_byte(uint32_t b) {
    return (int) ((b & 0x03u) | ((b & 0x0Cu) << 6) | ((b & 0x30u) << 12) | ((b & 0xC0u) << 18));
}

__device__ __forceinline__ int ds_dp4a_2bit_u32(uint32_t w32, const signed char* __restrict__ qs) {
    int acc = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t b = (w32 >> (8 * j)) & 0xFFu;
        const int c4 = ds_unpack_2bit_byte(b);
        const int x4 = *(const int*) (qs + j * 4);
        acc = DS_DP4A(c4, x4, acc);
    }
    return acc;
}

// Fused open()-time builder for planar 2-bit `fold_proxy = output.weight @ hidden_out.weight` ([V, 256]) and
// FP16 `fold_b = output.weight @ hidden_out.bias` ([V]) directly from target Q8_0 `output.weight` with ZERO temp VRAM!
// Grid: (N_VOCAB_UNPADDED + kFoldBuildRows - 1) / kFoldBuildRows, Block: 256 (1 thread per rank col k = 0..255).
__global__ void __launch_bounds__(256)
ds_build_fold_proxy_kernel(const uint8_t* __restrict__ head_q8,
                           const uint16_t* __restrict__ hidden_w,
                           const float* __restrict__ hidden_b,
                           __half* __restrict__ fold_d2,
                           uint2* __restrict__ fold_codes,
                           __half* __restrict__ fold_b_out,
                           int n_vocab) {
    const int row0 = (int) blockIdx.x * kFoldBuildRows;
    const int tid = (int) threadIdx.x;  // 0..255 == rank column k
    const int warp = tid >> 5;          // 0..7
    const int lane = tid & 31;          // 0..31

    __shared__ float sh_h[kFoldBuildRows][32];
    __shared__ float sh_hb[32];
    __shared__ float sh_max[8];

    float acc[kFoldBuildRows];
#pragma unroll
    for (int r = 0; r < kFoldBuildRows; ++r) acc[r] = 0.0f;
    float fb_acc = 0.0f;

    constexpr int kQ8Blocks = NE / 32;  // 72
    for (int b = 0; b < kQ8Blocks; ++b) {
        const int r_load = row0 + warp;
        if (r_load < n_vocab) {
            const Q8_0Blk* blk = (const Q8_0Blk*) (head_q8 + (size_t) r_load * kQ8Blocks * 34) + b;
            sh_h[warp][lane] = __half2float(blk->d) * (float) blk->qs[lane];
        } else {
            sh_h[warp][lane] = 0.0f;
        }
        if (tid < 32) {
            sh_hb[tid] = hidden_b[b * 32 + tid];
        }
        __syncthreads();

        fb_acc = fmaf(sh_h[warp][lane], sh_hb[lane], fb_acc);

        const uint16_t* wp = hidden_w + (size_t) (b * 32) * kDsRank + tid;
#pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const float w = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(wp + (size_t) i * kDsRank));
#pragma unroll
            for (int r = 0; r < kFoldBuildRows; ++r) {
                acc[r] = fmaf(sh_h[r][i], w, acc[r]);
            }
        }
        __syncthreads();
    }

    fb_acc = ds_warp_sum(fb_acc);
    if (lane == 0 && (row0 + warp) < n_vocab) {
        const float clamped = fminf(fmaxf(fb_acc, -65000.0f), 65000.0f);
        fold_b_out[row0 + warp] = __float2half_rn(clamped);
    }

    // Quantize each row's fold_w[row, 0..255] directly into planar 2-bit fold_proxy (2x128 scale blocks, 8 uint2 codes)
#pragma unroll
    for (int r = 0; r < kFoldBuildRows; ++r) {
        const int row = row0 + r;
        if (row >= n_vocab) break;
        const float v = acc[r];
        float wmax = fabsf(v);
        for (int off = 16; off; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
        if (lane == 0) sh_max[warp] = wmax;
        __syncthreads();

        const int b128 = warp >> 2;  // 0 (warps 0..3) or 1 (warps 4..7)
        const int w0_idx = b128 * 4;
        const float amax = fmaxf(fmaxf(sh_max[w0_idx + 0], sh_max[w0_idx + 1]),
                                 fmaxf(sh_max[w0_idx + 2], sh_max[w0_idx + 3]));
        const float d2 = amax * (1.0f / 3.0f);
        const float inv = d2 > 0.0f ? (1.0f / d2) : 0.0f;
        if ((tid & 127) == 0) {
            fold_d2[(size_t) row * kFoldBlocks + b128] = __float2half_rn(d2);
        }

        const float x = v * inv;
        const uint32_t c = (x < -2.0f) ? 0u : (x < 0.0f ? 1u : (x < 2.0f ? 2u : 3u));
        uint32_t pw0 = (lane < 16) ? (c << (2 * lane)) : 0u;
        uint32_t pw1 = (lane >= 16) ? (c << (2 * (lane - 16))) : 0u;
        for (int off = 16; off; off >>= 1) {
            pw0 |= __shfl_xor_sync(0xFFFFFFFFu, pw0, off);
            pw1 |= __shfl_xor_sync(0xFFFFFFFFu, pw1, off);
        }
        if (lane == 0) {
            fold_codes[(size_t) row * kFoldRowU2 + warp] = make_uint2(pw0, pw1);
        }
        __syncthreads();
    }
}

// Generic FP32 version of `ds_build_fold_proxy_kernel` for non-Q8_0 target `output.weight`.
__global__ void __launch_bounds__(256)
ds_build_fold_proxy_f32_kernel(const float* __restrict__ head_f32,
                               const uint16_t* __restrict__ hidden_w,
                               const float* __restrict__ hidden_b,
                               __half* __restrict__ fold_d2,
                               uint2* __restrict__ fold_codes,
                               __half* __restrict__ fold_b_out,
                               int n_rows) {
    const int row0 = (int) blockIdx.x * kFoldBuildRows;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_h[kFoldBuildRows][32];
    __shared__ float sh_hb[32];
    __shared__ float sh_max[8];

    float acc[kFoldBuildRows];
#pragma unroll
    for (int r = 0; r < kFoldBuildRows; ++r) acc[r] = 0.0f;
    float fb_acc = 0.0f;

    constexpr int kBlocks32 = NE / 32;  // 72
    for (int b = 0; b < kBlocks32; ++b) {
        const int r_load = row0 + warp;
        if (r_load < n_rows) {
            sh_h[warp][lane] = head_f32[(size_t) r_load * NE + b * 32 + lane];
        } else {
            sh_h[warp][lane] = 0.0f;
        }
        if (tid < 32) {
            sh_hb[tid] = hidden_b[b * 32 + tid];
        }
        __syncthreads();

        fb_acc = fmaf(sh_h[warp][lane], sh_hb[lane], fb_acc);

        const uint16_t* wp = hidden_w + (size_t) (b * 32) * kDsRank + tid;
#pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const float w = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(wp + (size_t) i * kDsRank));
#pragma unroll
            for (int r = 0; r < kFoldBuildRows; ++r) {
                acc[r] = fmaf(sh_h[r][i], w, acc[r]);
            }
        }
        __syncthreads();
    }

    fb_acc = ds_warp_sum(fb_acc);
    if (lane == 0 && (row0 + warp) < n_rows) {
        const float clamped = fminf(fmaxf(fb_acc, -65000.0f), 65000.0f);
        fold_b_out[row0 + warp] = __float2half_rn(clamped);
    }

#pragma unroll
    for (int r = 0; r < kFoldBuildRows; ++r) {
        const int row = row0 + r;
        if (row >= n_rows) break;
        const float v = acc[r];
        float wmax = fabsf(v);
        for (int off = 16; off; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
        if (lane == 0) sh_max[warp] = wmax;
        __syncthreads();

        const int b128 = warp >> 2;
        const int w0_idx = b128 * 4;
        const float amax = fmaxf(fmaxf(sh_max[w0_idx + 0], sh_max[w0_idx + 1]),
                                 fmaxf(sh_max[w0_idx + 2], sh_max[w0_idx + 3]));
        const float d2 = amax * (1.0f / 3.0f);
        const float inv = d2 > 0.0f ? (1.0f / d2) : 0.0f;
        if ((tid & 127) == 0) {
            fold_d2[(size_t) row * kFoldBlocks + b128] = __float2half_rn(d2);
        }

        const float x = v * inv;
        const uint32_t c = (x < -2.0f) ? 0u : (x < 0.0f ? 1u : (x < 2.0f ? 2u : 3u));
        uint32_t pw0 = (lane < 16) ? (c << (2 * lane)) : 0u;
        uint32_t pw1 = (lane >= 16) ? (c << (2 * (lane - 16))) : 0u;
        for (int off = 16; off; off >>= 1) {
            pw0 |= __shfl_xor_sync(0xFFFFFFFFu, pw0, off);
            pw1 |= __shfl_xor_sync(0xFFFFFFFFu, pw1, off);
        }
        if (lane == 0) {
            fold_codes[(size_t) row * kFoldRowU2 + warp] = make_uint2(pw0, pw1);
        }
        __syncthreads();
    }
}

// Batched 2-bit head screen: reads the 116.7 MiB `head_proxy` ONCE across all `N` draft hidden states `h_q8[0..N-1]`
// and writes `base_approx[d * n_vocab + row]` in FP16 (~2.67 MiB for N=7) -> 7x less head-screen VRAM bandwidth!
// Grid: 512 blocks, Block: 256 (8 warps, 1 warp per vocab row).
template <int N>
__global__ void __launch_bounds__(256)
ds_screen_2bit_batched_kernel(const __half* __restrict__ proxy_d2,
                              const uint2* __restrict__ proxy_codes,
                              const Q8_1Blk* __restrict__ h_q8,
                              __half* __restrict__ base_approx,
                              int n_vocab) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    constexpr int kU32PerRow = kProxyRowU2 * 9;  // 72 * 9 = 648 uint32s = 2,592 B per draft
    __shared__ uint32_t sh_hq_raw[N * kU32PerRow];
    const uint32_t* hq_src = (const uint32_t*) h_q8;
    for (int i = tid; i < N * kU32PerRow; i += 256) sh_hq_raw[i] = hq_src[i];
    __syncthreads();
    const Q8_1Blk* sh_hq = (const Q8_1Blk*) sh_hq_raw;

    const int stride = (int) gridDim.x * 8;
    for (int row = (int) blockIdx.x * 8 + warp; row < n_vocab; row += stride) {
        const __half* d2r = proxy_d2 + (size_t) row * kProxyBlocks;
        const uint2* cr = proxy_codes + (size_t) row * kProxyRowU2;
        float dot[N];
#pragma unroll
        for (int d = 0; d < N; ++d) dot[d] = 0.0f;

#pragma unroll
        for (int xb = lane; xb < kProxyRowU2; xb += 32) {
            const uint2 w = cr[xb];
            const float d2 = __half2float(d2r[xb >> 2]);
            const int c0 = ds_unpack_2bit_byte(w.x & 0xFFu);
            const int c1 = ds_unpack_2bit_byte((w.x >> 8) & 0xFFu);
            const int c2 = ds_unpack_2bit_byte((w.x >> 16) & 0xFFu);
            const int c3 = ds_unpack_2bit_byte((w.x >> 24) & 0xFFu);
            const int c4 = ds_unpack_2bit_byte(w.y & 0xFFu);
            const int c5 = ds_unpack_2bit_byte((w.y >> 8) & 0xFFu);
            const int c6 = ds_unpack_2bit_byte((w.y >> 16) & 0xFFu);
            const int c7 = ds_unpack_2bit_byte((w.y >> 24) & 0xFFu);
#pragma unroll
            for (int d = 0; d < N; ++d) {
                const Q8_1Blk* xblk = sh_hq + d * kProxyRowU2 + xb;
                const int* xq = (const int*) xblk->qs;
                int sumi = DS_DP4A(c0, xq[0], 0);
                sumi = DS_DP4A(c1, xq[1], sumi);
                sumi = DS_DP4A(c2, xq[2], sumi);
                sumi = DS_DP4A(c3, xq[3], sumi);
                sumi = DS_DP4A(c4, xq[4], sumi);
                sumi = DS_DP4A(c5, xq[5], sumi);
                sumi = DS_DP4A(c6, xq[6], sumi);
                sumi = DS_DP4A(c7, xq[7], sumi);
                const float2 ds = __half22float2(*reinterpret_cast<const half2*>(&xblk->d));
                dot[d] += d2 * (2.0f * ds.x * (float) sumi - 3.0f * ds.y);
            }
        }
#pragma unroll
        for (int d = 0; d < N; ++d) {
            const float val = ds_warp_sum(dot[d]);
            if (lane == 0) {
                const float clamped = fminf(fmaxf(val, -65000.0f), 65000.0f);
                base_approx[(size_t) d * n_vocab + row] = __float2half_rn(clamped);
            }
        }
    }
}

void ds_screen_2bit_batched(const __half* proxy_d2, const uint2* proxy_codes,
                            const Q8_1Blk* h_q8, __half* base_approx,
                            int n_drafts, int n_vocab, cudaStream_t s) {
    constexpr unsigned kBlocks = 512;
    switch (n_drafts) {
        case 2: ds_screen_2bit_batched_kernel<2><<<kBlocks, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, base_approx, n_vocab); break;
        case 3: ds_screen_2bit_batched_kernel<3><<<kBlocks, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, base_approx, n_vocab); break;
        case 4: ds_screen_2bit_batched_kernel<4><<<kBlocks, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, base_approx, n_vocab); break;
        case 5: ds_screen_2bit_batched_kernel<5><<<kBlocks, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, base_approx, n_vocab); break;
        case 6: ds_screen_2bit_batched_kernel<6><<<kBlocks, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, base_approx, n_vocab); break;
        default: ds_screen_2bit_batched_kernel<7><<<kBlocks, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, base_approx, n_vocab); break;
    }
}

// Fast per-draft 2-bit fold screen: 128 blocks x 256 threads (32 quarter-warps of 8 lanes = 32 rows/block in flight).
// Computes `base_approx[row] + fold_b[row] + dot_2bit(fold_proxy[row], lat_q8)` (~13.7 MiB total vs 116.7 MiB!)
// and emits kScreenChunks (128) top-1 candidates to `cand_ids` for exact Q8_0 rescore.
__global__ void __launch_bounds__(256)
ds_fold_screen_2bit_kernel(const __half* __restrict__ fold_d2,
                           const uint2* __restrict__ fold_codes,
                           const __half* __restrict__ fold_b,
                           const __half* __restrict__ base_approx,
                           const Q8_1Blk* __restrict__ lat_q8,
                           int32_t* __restrict__ cand_ids,
                           int n_vocab) {
    const int bid = (int) blockIdx.x;   // 0..kScreenChunks-1 (128)
    const int tid = (int) threadIdx.x;  // 0..255 (8 warps, 32 quarter-warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = tid >> 3;          // 0..31 quarter-warp index within block
    const int sub_lane = tid & 7;       // 0..7 == Q8_1 block index in 0..kFoldRowU2-1
#if defined(SLENDER_USE_HIP)
    // HIP has no partial-wave shuffles; the exchanges stay inside 8 lanes that share `slot`, so they loop together
    const unsigned sub_mask = 0xFFFFFFFFu;
    (void) lane;
#else
    const unsigned sub_mask = 0xFFu << ((lane >> 3) * 8);
#endif

    constexpr int kLatU32 = kFoldRowU2 * 9;  // 8 * 9 = 72 uint32s = 288 B
    __shared__ uint32_t sh_lat_raw[kLatU32];
    if (tid < kLatU32) sh_lat_raw[tid] = ((const uint32_t*) lat_q8)[tid];
    __syncthreads();
    const Q8_1Blk* sh_lat = (const Q8_1Blk*) sh_lat_raw;

    // Preload this lane's Q8_1 block of `latent` into registers ONCE (0 smem reads inside the vocab loop!)
    const Q8_1Blk* my_xblk = sh_lat + sub_lane;
    const int* my_xq_p = (const int*) my_xblk->qs;
    const int xq0 = my_xq_p[0], xq1 = my_xq_p[1], xq2 = my_xq_p[2], xq3 = my_xq_p[3];
    const int xq4 = my_xq_p[4], xq5 = my_xq_p[5], xq6 = my_xq_p[6], xq7 = my_xq_p[7];
    const float2 my_ds = __half22float2(*reinterpret_cast<const half2*>(&my_xblk->d));
    const float x_2d = 2.0f * my_ds.x;
    const float x_3s = 3.0f * my_ds.y;

    float best_val = -1e30f;
    int best_id = 0;

    for (int row = bid + slot * kScreenChunks; row < n_vocab; row += kScreenChunks * 32) {
        const uint2 w = fold_codes[(size_t) row * kFoldRowU2 + sub_lane];
        int sumi = DS_DP4A(ds_unpack_2bit_byte(w.x & 0xFFu), xq0, 0);
        sumi = DS_DP4A(ds_unpack_2bit_byte((w.x >> 8) & 0xFFu), xq1, sumi);
        sumi = DS_DP4A(ds_unpack_2bit_byte((w.x >> 16) & 0xFFu), xq2, sumi);
        sumi = DS_DP4A(ds_unpack_2bit_byte((w.x >> 24) & 0xFFu), xq3, sumi);
        sumi = DS_DP4A(ds_unpack_2bit_byte(w.y & 0xFFu), xq4, sumi);
        sumi = DS_DP4A(ds_unpack_2bit_byte((w.y >> 8) & 0xFFu), xq5, sumi);
        sumi = DS_DP4A(ds_unpack_2bit_byte((w.y >> 16) & 0xFFu), xq6, sumi);
        sumi = DS_DP4A(ds_unpack_2bit_byte((w.y >> 24) & 0xFFu), xq7, sumi);
        const float d2 = __half2float(fold_d2[(size_t) row * kFoldBlocks + (sub_lane >> 2)]);
        float dot = d2 * (x_2d * (float) sumi - x_3s);
        // 8-lane quarter-warp reduction using sub_mask (safe even on partial tail iteration!)
        dot += __shfl_xor_sync(sub_mask, dot, 4, 8);
        dot += __shfl_xor_sync(sub_mask, dot, 2, 8);
        dot += __shfl_xor_sync(sub_mask, dot, 1, 8);
        if (sub_lane == 0) {
            dot += __half2float(base_approx[row]) + __half2float(fold_b[row]);
            if (dot > best_val) {
                best_val = dot;
                best_id = row;
            }
        }
    }

    __shared__ float sh_bv[32];
    __shared__ int sh_bi[32];
    if (sub_lane == 0) {
        sh_bv[slot] = best_val;
        sh_bi[slot] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = sh_bv[lane];
        int bi = sh_bi[lane];
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand_ids[bid] = bi;
    }
}

// Fast coalesced zero-LUT 2-bit screen: 128 blocks x 8 warps = 1,024 warps.
// Uses identity: sum((2*c - 3) * x) = 2 * d_x * dp4a(c, x_q) - 3 * s_x (s_x already in Q8_1Blk!).
__global__ void ds_screen_2bit_kernel(const __half* __restrict__ proxy_d2,
                                      const uint2* __restrict__ proxy_codes,
                                      const Q8_1Blk* __restrict__ v_q8,
                                      int32_t* __restrict__ cand_ids, int n_vocab) {
    const int bid = blockIdx.x;   // 0..kScreenChunks-1 (128)
    const int tid = threadIdx.x;  // 0..255 (8 warps)
    const int warp = tid >> 5, lane = tid & 31;

    __shared__ uint32_t sh_vq_raw[(NE / 32) * 9];  // 2,592 B
    const uint32_t* vq_src = (const uint32_t*) v_q8;
    for (int i = tid; i < (NE / 32) * 9; i += 256) sh_vq_raw[i] = vq_src[i];
    __syncthreads();
    const Q8_1Blk* sh_vq = (const Q8_1Blk*) sh_vq_raw;

    float best_val = -1e30f;
    int best_id = 0;

    // Stride across blocks by kScreenChunks (128) so adjacent tokens spread across all 128 candidate slots!
    for (int row = bid + warp * kScreenChunks; row < n_vocab; row += kScreenChunks * 8) {
        const __half* d2r = proxy_d2 + (size_t) row * kProxyBlocks;
        const uint2* cr = proxy_codes + (size_t) row * kProxyRowU2;
        float dot = 0.0f;
        // 72 Q8_1 blocks -> 3 iterations per lane (coalesced 8-byte uint2 loads!)
#pragma unroll
        for (int xb = lane; xb < kProxyRowU2; xb += 32) {
            const uint2 w = cr[xb];
            const Q8_1Blk* xblk = sh_vq + xb;
            int sumi = ds_dp4a_2bit_u32(w.x, xblk->qs);
            sumi += ds_dp4a_2bit_u32(w.y, xblk->qs + 16);
            const float2 ds = __half22float2(*reinterpret_cast<const half2*>(&xblk->d));
            const float d2 = __half2float(d2r[xb >> 2]);
            dot += d2 * (2.0f * ds.x * (float) sumi - 3.0f * ds.y);
        }
        dot = ds_warp_sum(dot);
        if (lane == 0 && dot > best_val) {
            best_val = dot;
            best_id = row;
        }
    }

    __shared__ float sh_bv[8];
    __shared__ int sh_bi[8];
    if (lane == 0) {
        sh_bv[warp] = best_val;
        sh_bi[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sh_bv[0];
        int bi = sh_bi[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_bv[w] > bv) { bv = sh_bv[w]; bi = sh_bi[w]; }
        }
        cand_ids[bid] = bi;
    }
}

// Exact Q8_0 rescore of `kScreenTopK` (64) candidates -> writes argmax token ID & softcap30 confidence!
// Grid: 1 block, Block: 256 (8 warps, each warp scores 8 candidates).
__global__ void ds_rescore_q8_kernel(const uint8_t* __restrict__ head_q8, const Q8_1Blk* __restrict__ v_q8,
                                     const int32_t* __restrict__ cand_ids,
                                     int32_t* __restrict__ out_tok, float* __restrict__ out_conf) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint32_t sh_vq_raw[(NE / 32) * 9];
    const uint32_t* vq_src = (const uint32_t*) v_q8;
    for (int i = tid; i < (NE / 32) * 9; i += 256) sh_vq_raw[i] = vq_src[i];
    __syncthreads();
    const Q8_1Blk* sh_vq = (const Q8_1Blk*) sh_vq_raw;

    __shared__ float sh_logits[kScreenTopK];
    __shared__ int32_t sh_ids[kScreenTopK];

    for (int ci = warp; ci < kScreenTopK; ci += 8) {
        const int id = cand_ids[ci];
        if (lane == 0) sh_ids[ci] = id;
        const Q8_0Blk* wr = (const Q8_0Blk*) (head_q8 + (size_t) id * (NE / 32) * 34);
        float sum = 0.0f;
        for (int b = lane; b < NE / 32; b += 32) {
            int acc = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint16_t* w2 = (const uint16_t*) (wr[b].qs + u * 4);
                const int w4 = (int) w2[0] | ((int) w2[1] << 16);
                const int x4 = *(const int*) (sh_vq[b].qs + u * 4);
                acc = DS_DP4A(w4, x4, acc);
            }
            sum += __half2float(wr[b].d) * __low2float(*reinterpret_cast<const half2*>(&sh_vq[b].d)) * (float) acc;
        }
        sum = ds_warp_sum(sum);
        if (lane == 0) {
            sh_logits[ci] = SOFTCAP * tanhf(sum / SOFTCAP);
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mx = sh_logits[0];
        int bi = sh_ids[0];
        for (int i = 1; i < kScreenTopK; ++i) {
            if (sh_logits[i] > mx) { mx = sh_logits[i]; bi = sh_ids[i]; }
        }
        float z = 0.0f;
        for (int i = 0; i < kScreenTopK; ++i) z += expf(sh_logits[i] - mx);
        *out_tok = bi;
        *out_conf = 1.0f / fmaxf(z, 1.0f);
    }
}

// Generic rescore of `kScreenTopK` (128) pre-dequantized FP32 candidate rows (from `embed_rows` on any quant type).
__global__ void ds_rescore_f32_kernel(const float* __restrict__ cand_rows, const Q8_1Blk* __restrict__ v_q8,
                                      const int32_t* __restrict__ cand_ids,
                                      int32_t* __restrict__ out_tok, float* __restrict__ out_conf) {
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint32_t sh_vq_raw[(NE / 32) * 9];
    const uint32_t* vq_src = (const uint32_t*) v_q8;
    for (int i = tid; i < (NE / 32) * 9; i += 256) sh_vq_raw[i] = vq_src[i];
    __syncthreads();
    const Q8_1Blk* sh_vq = (const Q8_1Blk*) sh_vq_raw;

    __shared__ float sh_logits[kScreenTopK];
    __shared__ int32_t sh_ids[kScreenTopK];

    for (int ci = warp; ci < kScreenTopK; ci += 8) {
        if (lane == 0) sh_ids[ci] = cand_ids[ci];
        const float* wr = cand_rows + (size_t) ci * NE;
        float sum = 0.0f;
        for (int b = 0; b < NE / 32; ++b) {
            const float dx = __low2float(*reinterpret_cast<const half2*>(&sh_vq[b].d));
            sum = fmaf(wr[b * 32 + lane], dx * (float) sh_vq[b].qs[lane], sum);
        }
        sum = ds_warp_sum(sum);
        if (lane == 0) {
            sh_logits[ci] = SOFTCAP * tanhf(sum / SOFTCAP);
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mx = sh_logits[0];
        int bi = sh_ids[0];
        for (int i = 1; i < kScreenTopK; ++i) {
            if (sh_logits[i] > mx) { mx = sh_logits[i]; bi = sh_ids[i]; }
        }
        float z = 0.0f;
        for (int i = 0; i < kScreenTopK; ++i) z += expf(sh_logits[i] - mx);
        *out_tok = bi;
        *out_conf = 1.0f / fmaxf(z, 1.0f);
    }
}

__global__ void ds_dequant_q8_1_kernel(const Q8_1Blk* __restrict__ v_q8, float* __restrict__ v_f32) {
    const int b = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const float dx = __low2float(*reinterpret_cast<const half2*>(&v_q8[b].d));
    v_f32[b * 32 + lane] = dx * (float) v_q8[b].qs[lane];
}

// ---------------------------------------------------------------------------------------------------------------
// CPU helper: quantize BF16 [n_out, n_in] matrix to NVFP4 (`NvFp4Blk` + per-matrix FP32 global scale)
// ---------------------------------------------------------------------------------------------------------------
NvFp4Mat upload_bf16_as_nvfp4(const uint16_t* src_bf16, int n_out, int n_in, size_t& vram_acc) {
    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = (uint32_t) b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    const size_t total = (size_t) n_out * (size_t) n_in;
    float amax = 0.0f;
    for (size_t i = 0; i < total; ++i) {
        const float v = std::fabs(bf16_to_f32(src_bf16[i]));
        if (v > amax) amax = v;
    }
    const float gs = amax / (6.0f * 448.0f);
    const float inv_gs = gs > 0.0f ? (1.0f / gs) : 0.0f;

    const int nb64 = n_in / 64;
    const size_t rb = (size_t) nb64 * 36;
    std::vector<uint8_t> packed((size_t) n_out * rb);

    const unsigned nthr = (std::min)(16u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    threads.reserve(nthr);
    for (unsigned t = 0; t < nthr; ++t) {
        const int r0 = (int) ((size_t) n_out * t / nthr);
        const int r1 = (int) ((size_t) n_out * (t + 1) / nthr);
        threads.emplace_back([&, r0, r1]() {
            float row_f[16];
            for (int r = r0; r < r1; ++r) {
                const uint16_t* sr = src_bf16 + (size_t) r * n_in;
                uint8_t* dr = packed.data() + (size_t) r * rb;
                for (int b = 0; b < nb64; ++b) {
                    uint8_t* blk = dr + (size_t) b * 36;
                    uint8_t* d4 = blk;
                    uint8_t* qs = blk + 4;
                    for (int sub = 0; sub < 4; ++sub) {
                        float smax = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            const float v = bf16_to_f32(sr[b * 64 + sub * 16 + i]);
                            row_f[i] = v;
                            const float av = std::fabs(v);
                            if (av > smax) smax = av;
                        }
                        const float d_eng = smax * inv_gs * (1.0f / 12.0f);
                        const uint8_t dc = d_eng > 0.0f ? ink2nvfp4::ue4m3_from_float(d_eng) : 0;
                        d4[sub] = dc;
                        const float eff = 2.0f * ink2nvfp4::ue4m3(dc) * gs;
                        const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            float at = 0.0f;
                            const uint8_t c0  = (uint8_t) ink2nvfp4::e2m1_nearest(row_f[k + 0] * inv, at);
                            const uint8_t c8  = (uint8_t) ink2nvfp4::e2m1_nearest(row_f[k + 8] * inv, at);
                            const uint8_t c4  = (uint8_t) ink2nvfp4::e2m1_nearest(row_f[k + 4] * inv, at);
                            const uint8_t c12 = (uint8_t) ink2nvfp4::e2m1_nearest(row_f[k + 12] * inv, at);
                            qs[sub * 8 + k]     = (uint8_t) (c0 | (c8 << 4));
                            qs[sub * 8 + 4 + k] = (uint8_t) (c4 | (c12 << 4));
                        }
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    NvFp4Mat m;
    m.n_out = n_out;
    m.n_in = n_in;
    m.scale = gs;
    m.bytes = packed.size();
    CK(cudaMalloc((void**) &m.dev, m.bytes));
    CK(cudaMemcpy(m.dev, packed.data(), m.bytes, cudaMemcpyHostToDevice));
    vram_acc += m.bytes;
    return m;
}

float* upload_bf16_as_f32(const uint16_t* src, size_t n, size_t& vram_acc) {
    std::vector<float> tmp(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = (uint32_t) src[i] << 16;
        std::memcpy(&tmp[i], &u, 4);
    }
    float* d = nullptr;
    CK(cudaMalloc((void**) &d, n * sizeof(float)));
    CK(cudaMemcpy(d, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    vram_acc += n * sizeof(float);
    return d;
}

uint16_t* upload_bf16_raw(const uint16_t* src, size_t n, size_t& vram_acc) {
    uint16_t* d = nullptr;
    CK(cudaMalloc((void**) &d, n * sizeof(uint16_t)));
    CK(cudaMemcpy(d, src, n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    vram_acc += n * sizeof(uint16_t);
    return d;
}

}  // namespace

struct DsparkDrafter::Impl {
    // External target pointers (borrowed, non-owning)
    const void* head_q8 = nullptr;
    int head_type = 8;
    size_t head_row_bytes = 0;
    const void* emb_dev = nullptr;
    int emb_type = 30;
    size_t emb_row_bytes = 0;
    const float* tok_norm = nullptr;

    // Global DSpark weights
    float* d_alpha = nullptr;         // [4][4] FP64-softmaxed fuse weights
    float* d_mask = nullptr;          // [NE]
    float* d_norm = nullptr;          // [NE]
    float* d_markov_dflare = nullptr; // [NE]
    float* d_rnn_b = nullptr;         // [768]
    uint16_t* d_w_sp = nullptr;       // [768, 512] BF16
    uint16_t* d_w_h = nullptr;        // [768, 2304] BF16
    uint16_t* d_w_f = nullptr;        // [768, 2304] BF16
    uint16_t* d_hidden_w = nullptr;   // [2304, 256] BF16
    float* d_hidden_b = nullptr;      // [2304] F32
    uint16_t* h_markov_w1 = nullptr;  // pinned host [N_VOCAB_UNPADDED, 256] BF16
    uint16_t* d_markov_w1 = nullptr;  // UVA device pointer to h_markov_w1

    // 2-bit head proxy (planar 8-byte aligned: d2 [N_VOCAB_UNPADDED][18] + codes [N_VOCAB_UNPADDED][72] uint2)
    __half* d_head_proxy_d2 = nullptr;
    uint2* d_head_proxy_codes = nullptr;

    // Batched 2-bit head + precomputed fold = output.weight @ hidden_out.weight ([V, 256]) + fold_b ([V])
    bool batched_head = false;
    __half* d_fold_proxy_d2 = nullptr;   // [N_VOCAB_UNPADDED][kFoldBlocks=2] (0.76 MiB)
    uint2* d_fold_proxy_codes = nullptr; // [N_VOCAB_UNPADDED][kFoldRowU2=8]  (12.21 MiB)
    __half* d_fold_b = nullptr;          // [N_VOCAB_UNPADDED]                (0.38 MiB)
    __half* d_base_approx = nullptr;     // [kDsMaxDrafts][N_VOCAB_UNPADDED]  (2.67 MiB)
    Q8_1Blk* d_lat_q = nullptr;          // [kDsRank / 32 = 8]                (288 B)

    // 3 DFlare layers
    struct Layer {
        bool is_local = true;
        int cap = 0;
        float* attn_norm = nullptr;
        float* post_norm = nullptr;
        float* dflare_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* k_norm_ctx = nullptr;
        NvFp4Mat q, k, v, o, k_ctx, v_ctx, gate, up, down;
        int8_t* ck = nullptr;   // [cap][NKVH * HD] per-head symmetric int8
        __half* cks = nullptr;  // [cap][NKVH]
        int8_t* cv = nullptr;   // [cap][NKVH * HD]
        __half* cvs = nullptr;  // [cap][NKVH]
    };
    Layer layers[kDsLayers];

    // Runtime scratch & state
    float* d_f_ring = nullptr;      // [kDsFrRing][NE]
    float* d_x = nullptr;           // [kDsBlock][NE]
    float* d_h = nullptr;           // [kDsBlock][NE]
    float* d_q = nullptr;           // [kDsBlock][NHEADS * HD]
    float* d_k = nullptr;           // [kDsBlock][NKVH * HD]
    float* d_v = nullptr;           // [kDsBlock][NKVH * HD]
    float* d_attn = nullptr;        // [kDsBlock][NHEADS * HD]
    float* d_g = nullptr;           // [kDsBlock][kDsMlp]
    float* d_u = nullptr;           // [kDsBlock][kDsMlp]
    Q8_1Blk* d_xq = nullptr;        // [kDsBlock][kDsMlp / 32] (covers NE, NHEADS*HD, kDsMlp)
    float* d_ctx_f = nullptr;       // [kDsRnn]
    float* d_ctx_h = nullptr;       // [kDsMaxDrafts][kDsRnn]
    float* d_state = nullptr;       // [kDsRank]
    float* d_latent = nullptr;      // [kDsRank]
    Q8_1Blk* d_vq = nullptr;        // [NE / 32]
    int32_t* d_cands = nullptr;     // [kScreenTopK]
    int32_t* d_draft_ids = nullptr; // [kDsBlock] ([0]=anchor, [1..7]=drafts)
    int32_t* d_pos0 = nullptr;      // [1] device pos0 for CUDA-graph-captured draft_block
    float* d_draft_conf = nullptr;  // [kDsMaxDrafts]
    float* d_attn_partial = nullptr; // [kDsSplits][NHEADS][kDsBlock][HD + 2]
    float* d_rescore_rows = nullptr; // [kScreenTopK][NE] for non-Q8_0 target output.weight rescore
    float* d_exact_v_f32 = nullptr;  // [NE] for exact_head with non-dp4a head types (F32/F16/BF16/MXFP4)
    float* d_exact_logits = nullptr; // optional SLENDER_INK2_DSPARK_EXACT_HEAD=1
    cudaGraph_t draft_graphs[kDsMaxDrafts + 1] = {};
    cudaGraphExec_t draft_execs[kDsMaxDrafts + 1] = {};
};

DsparkDrafter::DsparkDrafter() = default;
DsparkDrafter::~DsparkDrafter() { close(); }

bool DsparkDrafter::open(const std::string& mtp_path,
                         const void* head_q8_dev, int head_type,
                         const void* emb_dev, int emb_type, size_t emb_row_bytes,
                         const float* tok_norm_dev,
                         int max_ctx, void* stream, std::string& err) {
    close();
    if (head_q8_dev == nullptr || !type_supported(head_type) || row_bytes(head_type, NE) == 0) {
        err = "DSpark: unsupported target output.weight type " + std::to_string(head_type);
        return false;
    }
    if (emb_dev == nullptr || !type_supported(emb_type) || emb_row_bytes == 0) {
        err = "DSpark: unsupported target token_embd.weight type " + std::to_string(emb_type);
        return false;
    }

    std::unique_ptr<slender::SafetensorsFile> sf;
    try {
        sf = std::make_unique<slender::SafetensorsFile>(mtp_path);
    } catch (const std::exception& e) {
        err = std::string("DSpark: cannot open ") + mtp_path + ": " + e.what();
        return false;
    }

    auto get_bf16 = [&](const char* name) -> const uint16_t* {
        const auto* info = sf->find(name);
        if (!info) {
            err = std::string("DSpark: missing tensor ") + name;
            return nullptr;
        }
        return reinterpret_cast<const uint16_t*>(sf->data(*info));
    };

    impl_ = new Impl();
    impl_->head_q8 = head_q8_dev;
    impl_->head_type = head_type;
    impl_->head_row_bytes = row_bytes(head_type, NE);
    impl_->emb_dev = emb_dev;
    impl_->emb_type = emb_type;
    impl_->emb_row_bytes = emb_row_bytes;
    impl_->tok_norm = tok_norm_dev;
    vram_bytes_ = 0;
    host_bytes_ = 0;

    // 1. fuse_weight [4, 4] -> FP64 row-wise softmax
    const uint16_t* fw = get_bf16("fuse_weight");
    if (!fw) { close(); return false; }
    float alpha_h[kDsMixes * kDsTargets];
    for (int j = 0; j < kDsMixes; ++j) {
        double raw[kDsTargets];
        double mx = -1e30;
        for (int k = 0; k < kDsTargets; ++k) {
            uint32_t u = (uint32_t) fw[j * kDsTargets + k] << 16;
            float f; std::memcpy(&f, &u, 4);
            raw[k] = (double) f;
            if (raw[k] > mx) mx = raw[k];
        }
        double z = 0.0;
        for (int k = 0; k < kDsTargets; ++k) z += std::exp(raw[k] - mx);
        for (int k = 0; k < kDsTargets; ++k) alpha_h[j * kDsTargets + k] = (float) (std::exp(raw[k] - mx) / z);
    }
    CK(cudaMalloc((void**) &impl_->d_alpha, sizeof(alpha_h)));
    CK(cudaMemcpy(impl_->d_alpha, alpha_h, sizeof(alpha_h), cudaMemcpyHostToDevice));
    vram_bytes_ += sizeof(alpha_h);

    // 2. Global vectors & Markov head weights
    const uint16_t* p_mask = get_bf16("mask_embed");
    const uint16_t* p_norm = get_bf16("norm.weight");
    const uint16_t* p_mdfl = get_bf16("markov_head.dflare_norm.weight");
    const uint16_t* p_rb   = get_bf16("markov_head.rnn_proj.bias");
    const uint16_t* p_rw   = get_bf16("markov_head.rnn_proj.weight");
    const uint16_t* p_hw   = get_bf16("markov_head.hidden_out.weight");
    const uint16_t* p_hb   = get_bf16("markov_head.hidden_out.bias");
    const uint16_t* p_w1   = get_bf16("markov_head.markov_w1.weight");
    if (!p_mask || !p_norm || !p_mdfl || !p_rb || !p_rw || !p_hw || !p_hb || !p_w1) { close(); return false; }

    impl_->d_mask = upload_bf16_as_f32(p_mask, NE, vram_bytes_);
    impl_->d_norm = upload_bf16_as_f32(p_norm, NE, vram_bytes_);
    impl_->d_markov_dflare = upload_bf16_as_f32(p_mdfl, NE, vram_bytes_);
    impl_->d_rnn_b = upload_bf16_as_f32(p_rb, kDsRnn, vram_bytes_);
    impl_->d_hidden_w = upload_bf16_raw(p_hw, (size_t) NE * kDsRank, vram_bytes_);
    impl_->d_hidden_b = upload_bf16_as_f32(p_hb, NE, vram_bytes_);

    // Split rnn_proj.weight [768, 5120] -> w_sp [768, 512], w_h [768, 2304], w_f [768, 2304]
    {
        std::vector<uint16_t> wsp((size_t) kDsRnn * (2 * kDsRank));
        std::vector<uint16_t> wh((size_t) kDsRnn * NE);
        std::vector<uint16_t> wf((size_t) kDsRnn * NE);
        constexpr int kIn = 2 * kDsRank + 2 * NE;  // 5120
        for (int r = 0; r < kDsRnn; ++r) {
            const uint16_t* sr = p_rw + (size_t) r * kIn;
            std::memcpy(wsp.data() + (size_t) r * (2 * kDsRank), sr, sizeof(uint16_t) * (2 * kDsRank));
            std::memcpy(wh.data() + (size_t) r * NE, sr + 2 * kDsRank, sizeof(uint16_t) * NE);
            std::memcpy(wf.data() + (size_t) r * NE, sr + 2 * kDsRank + NE, sizeof(uint16_t) * NE);
        }
        impl_->d_w_sp = upload_bf16_raw(wsp.data(), wsp.size(), vram_bytes_);
        impl_->d_w_h  = upload_bf16_raw(wh.data(), wh.size(), vram_bytes_);
        impl_->d_w_f  = upload_bf16_raw(wf.data(), wf.size(), vram_bytes_);
    }

    // markov_w1 [200058, 256] BF16 in pinned mapped host RAM (0 MiB VRAM!), with safe VRAM fallback if WDDM refuses pin
    {
        const size_t w1_bytes = (size_t) N_VOCAB_UNPADDED * kDsRank * sizeof(uint16_t);
        (void) cudaSetDeviceFlags(cudaDeviceMapHost);
        (void) cudaGetLastError();
        void* hp = nullptr;
        void* dp = nullptr;
        if (cudaHostAlloc(&hp, w1_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            hp != nullptr && cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
            impl_->h_markov_w1 = static_cast<uint16_t*>(hp);
            impl_->d_markov_w1 = static_cast<uint16_t*>(dp);
            std::memcpy(impl_->h_markov_w1, p_w1, w1_bytes);
            host_bytes_ += w1_bytes;
        } else {
            if (hp) cudaFreeHost(hp);
            (void) cudaGetLastError();
            if (cudaMalloc((void**) &impl_->d_markov_w1, w1_bytes) != cudaSuccess || impl_->d_markov_w1 == nullptr) {
                (void) cudaGetLastError();
                err = "DSpark: failed to allocate markov_w1 (" + std::to_string(w1_bytes >> 20) +
                      " MiB) in pinned host RAM or VRAM";
                close();
                return false;
            }
            CK(cudaMemcpy(impl_->d_markov_w1, p_w1, w1_bytes, cudaMemcpyHostToDevice));
            vram_bytes_ += w1_bytes;
        }
    }

    // 3. 3 DFlare layers (`local_layer_ids = [0, 2]` window 1024, layer 1 full)
    size_t vram_free_init = 0, vram_total_init = 0;
    (void) cudaMemGetInfo(&vram_free_init, &vram_total_init);
    const bool tight_vram = (vram_total_init > 0 && vram_total_init <= (size_t) 9ULL * 1024 * 1024 * 1024);

    static constexpr bool kLocal[kDsLayers] = {true, false, true};
    int kv_win = (std::max)(max_ctx, 512);
    if (const char* ev = std::getenv("SLENDER_INK2_DSPARK_KV_CAP")) {
        const int req = std::atoi(ev);
        if (req >= 256) kv_win = req;
    } else if (tight_vram && kv_win > 8192) {
        kv_win = 8192;
    } else if (kv_win > 65536) {
        kv_win = 65536;
    }
    // Keep exact `kv_win + 16` without over-allocating above `max_ctx` when `max_ctx <= 32768`.
    const int full_cap = kv_win + 16;
    for (int l = 0; l < kDsLayers; ++l) {
        Impl::Layer& L = impl_->layers[l];
        L.is_local = kLocal[l];
        L.cap = L.is_local ? (kDsWindow + 16) : full_cap;
        const std::string pre = "layers." + std::to_string(l) + ".";
        auto req = [&](const char* suf) -> const uint16_t* { return get_bf16((pre + suf).c_str()); };
        const uint16_t *p_an = req("input_layernorm.weight"),
                       *p_pn = req("post_attention_layernorm.weight"),
                       *p_dn = req("dflare_norm.weight"),
                       *p_qn = req("self_attn.q_norm.weight"),
                       *p_kn = req("self_attn.k_norm.weight"),
                       *p_knc = req("self_attn.k_norm_ctx.weight"),
                       *p_q = req("self_attn.q_proj.weight"),
                       *p_k = req("self_attn.k_proj.weight"),
                       *p_v = req("self_attn.v_proj.weight"),
                       *p_o = req("self_attn.o_proj.weight"),
                       *p_kc = req("self_attn.k_proj_ctx.weight"),
                       *p_vc = req("self_attn.v_proj_ctx.weight"),
                       *p_gt = req("mlp.gate_proj.weight"),
                       *p_up = req("mlp.up_proj.weight"),
                       *p_dw = req("mlp.down_proj.weight");
        if (!p_an || !p_pn || !p_dn || !p_qn || !p_kn || !p_knc || !p_q || !p_k || !p_v || !p_o ||
            !p_kc || !p_vc || !p_gt || !p_up || !p_dw) { close(); return false; }

        L.attn_norm   = upload_bf16_as_f32(p_an, NE, vram_bytes_);
        L.post_norm   = upload_bf16_as_f32(p_pn, NE, vram_bytes_);
        L.dflare_norm = upload_bf16_as_f32(p_dn, NE, vram_bytes_);
        L.q_norm      = upload_bf16_as_f32(p_qn, HD, vram_bytes_);
        L.k_norm      = upload_bf16_as_f32(p_kn, HD, vram_bytes_);
        L.k_norm_ctx  = upload_bf16_as_f32(p_knc, HD, vram_bytes_);

        L.q     = upload_bf16_as_nvfp4(p_q,  NHEADS * HD, NE, vram_bytes_);
        L.k     = upload_bf16_as_nvfp4(p_k,  NKVH * HD,   NE, vram_bytes_);
        L.v     = upload_bf16_as_nvfp4(p_v,  NKVH * HD,   NE, vram_bytes_);
        L.o     = upload_bf16_as_nvfp4(p_o,  NE, NHEADS * HD, vram_bytes_);
        L.k_ctx = upload_bf16_as_nvfp4(p_kc, NKVH * HD,   NE, vram_bytes_);
        L.v_ctx = upload_bf16_as_nvfp4(p_vc, NKVH * HD,   NE, vram_bytes_);
        L.gate  = upload_bf16_as_nvfp4(p_gt, kDsMlp,      NE, vram_bytes_);
        L.up    = upload_bf16_as_nvfp4(p_up, kDsMlp,      NE, vram_bytes_);
        L.down  = upload_bf16_as_nvfp4(p_dw, NE,      kDsMlp, vram_bytes_);

        const size_t kv_q = (size_t) L.cap * NKVH * HD * sizeof(int8_t);
        const size_t kv_s = (size_t) L.cap * NKVH * sizeof(__half);
        CK(cudaMalloc((void**) &L.ck, kv_q));
        CK(cudaMalloc((void**) &L.cks, kv_s));
        CK(cudaMalloc((void**) &L.cv, kv_q));
        CK(cudaMalloc((void**) &L.cvs, kv_s));
        vram_bytes_ += 2 * (kv_q + kv_s);
    }

    // 4. Build planar 8-byte aligned 2-bit `head_proxy` on GPU from target `output.weight` (~116.7 MiB VRAM)
    {
        const size_t db = (size_t) N_VOCAB_UNPADDED * kProxyBlocks * sizeof(__half);
        const size_t cb = (size_t) N_VOCAB_UNPADDED * kProxyRowU2 * sizeof(uint2);
        CK(cudaMalloc((void**) &impl_->d_head_proxy_d2, db));
        CK(cudaMalloc((void**) &impl_->d_head_proxy_codes, cb));
        vram_bytes_ += db + cb;
        if (head_type == 8) {
            ds_build_head_proxy_kernel<<<(unsigned) N_VOCAB_UNPADDED, kProxyBlocks, 0, (cudaStream_t) stream>>>(
                (const uint8_t*) head_q8_dev, impl_->d_head_proxy_d2, impl_->d_head_proxy_codes, N_VOCAB_UNPADDED);
        }
    }

    // 5. Runtime scratch buffers (~2 MiB total; +1.1 MiB rescore rows when head_type != 8)
    auto alloc_f = [&](float*& p, size_t n) {
        CK(cudaMalloc((void**) &p, n * sizeof(float)));
        vram_bytes_ += n * sizeof(float);
    };
    alloc_f(impl_->d_f_ring, (size_t) kDsFrRing * NE);
    alloc_f(impl_->d_x, (size_t) kDsBlock * NE);
    alloc_f(impl_->d_h, (size_t) kDsBlock * NE);
    alloc_f(impl_->d_q, (size_t) kDsBlock * NHEADS * HD);
    alloc_f(impl_->d_k, (size_t) kDsBlock * NKVH * HD);
    alloc_f(impl_->d_v, (size_t) kDsBlock * NKVH * HD);
    alloc_f(impl_->d_attn, (size_t) kDsBlock * NHEADS * HD);
    alloc_f(impl_->d_g, (size_t) kDsBlock * kDsMlp);
    alloc_f(impl_->d_u, (size_t) kDsBlock * kDsMlp);
    alloc_f(impl_->d_ctx_f, kDsRnn);
    alloc_f(impl_->d_ctx_h, (size_t) kDsMaxDrafts * kDsRnn);
    alloc_f(impl_->d_state, kDsRank);
    alloc_f(impl_->d_latent, kDsRank);
    alloc_f(impl_->d_draft_conf, kDsMaxDrafts);
    alloc_f(impl_->d_attn_partial, (size_t) kDsSplits * NHEADS * kDsBlock * (HD + 2));
    if (head_type != 8) {
        alloc_f(impl_->d_rescore_rows, (size_t) kScreenTopK * NE);
    }

    const size_t xq_b = (size_t) kDsBlock * (kDsMlp / 32) * sizeof(Q8_1Blk);
    CK(cudaMalloc((void**) &impl_->d_xq, xq_b));
    vram_bytes_ += xq_b;
    CK(cudaMalloc((void**) &impl_->d_vq, (size_t) (NE / 32) * sizeof(Q8_1Blk)));
    vram_bytes_ += (size_t) (NE / 32) * sizeof(Q8_1Blk);
    CK(cudaMalloc((void**) &impl_->d_cands, sizeof(int32_t) * kScreenTopK));
    CK(cudaMalloc((void**) &impl_->d_draft_ids, sizeof(int32_t) * kDsBlock));
    CK(cudaMalloc((void**) &impl_->d_pos0, sizeof(int32_t)));
    vram_bytes_ += sizeof(int32_t) * (kScreenTopK + kDsBlock + 1);

    // 6. Optional batched 2-bit head + precomputed fold_proxy (~16.0 MiB total VRAM, 7x less head-screen BW).
    // Disabled via `SLENDER_INK2_DSPARK_UNBATCHED_HEAD=1` or on ultra-tight 8 GB VRAM (0 extra MiB fallback!).
    bool want_batched = !tight_vram;
    if (const char* ev = std::getenv("SLENDER_INK2_DSPARK_UNBATCHED_HEAD")) {
        if (ev[0] == '1') want_batched = false;
        else if (ev[0] == '0') want_batched = true;
    }
    if (want_batched) {
        size_t f_now = 0, t_now = 0;
        if (cudaMemGetInfo(&f_now, &t_now) == cudaSuccess && f_now < (size_t) 256ULL * 1024 * 1024) {
            want_batched = false;
        }
    }
    impl_->batched_head = want_batched;
    if (impl_->batched_head) {
        const size_t fdb = (size_t) N_VOCAB_UNPADDED * kFoldBlocks * sizeof(__half);
        const size_t fcb = (size_t) N_VOCAB_UNPADDED * kFoldRowU2 * sizeof(uint2);
        const size_t fbb = (size_t) N_VOCAB_UNPADDED * sizeof(__half);
        const size_t bab = (size_t) kDsMaxDrafts * N_VOCAB_UNPADDED * sizeof(__half);
        const size_t lqb = (size_t) (kDsRank / 32) * sizeof(Q8_1Blk);
        CK(cudaMalloc((void**) &impl_->d_fold_proxy_d2, fdb));
        CK(cudaMalloc((void**) &impl_->d_fold_proxy_codes, fcb));
        CK(cudaMalloc((void**) &impl_->d_fold_b, fbb));
        CK(cudaMalloc((void**) &impl_->d_base_approx, bab));
        CK(cudaMalloc((void**) &impl_->d_lat_q, lqb));
        vram_bytes_ += fdb + fcb + fbb + bab + lqb;
        if (head_type == 8) {
            const unsigned fold_blocks = (unsigned) ((N_VOCAB_UNPADDED + kFoldBuildRows - 1) / kFoldBuildRows);
            ds_build_fold_proxy_kernel<<<fold_blocks, kDsRank, 0, (cudaStream_t) stream>>>(
                (const uint8_t*) head_q8_dev, impl_->d_hidden_w, impl_->d_hidden_b,
                impl_->d_fold_proxy_d2, impl_->d_fold_proxy_codes, impl_->d_fold_b, N_VOCAB_UNPADDED);
        }
    }

    // 6b. For non-Q8_0 target `output.weight` (Q6_K, Q4_K, IQ4_XS, BF16, etc.), dequantize in small chunks
    // once at open() time and build both `head_proxy` and optional `fold_proxy` in one pass, then free scratch!
    if (head_type != 8) {
        cudaStream_t s = (cudaStream_t) stream;
        int chunk_rows = tight_vram ? 512 : 2048;
        float* d_chunk = nullptr;
        while (chunk_rows >= 64) {
            if (cudaMalloc((void**) &d_chunk, (size_t) chunk_rows * NE * sizeof(float)) == cudaSuccess &&
                d_chunk != nullptr) {
                break;
            }
            (void) cudaGetLastError();
            d_chunk = nullptr;
            chunk_rows >>= 1;
        }
        if (d_chunk == nullptr) {
            err = "DSpark: failed to allocate temp chunk buffer for non-Q8_0 head_proxy build";
            close();
            return false;
        }
        const uint8_t* hbytes = static_cast<const uint8_t*>(head_q8_dev);
        for (int row0 = 0; row0 < N_VOCAB_UNPADDED; row0 += chunk_rows) {
            const int rows = (std::min)(chunk_rows, N_VOCAB_UNPADDED - row0);
            dequant_f32(head_type, hbytes + (size_t) row0 * impl_->head_row_bytes, d_chunk, (int64_t) rows * NE, stream);
            ds_build_head_proxy_f32_kernel<<<(unsigned) rows, kProxyBlocks, 0, s>>>(
                d_chunk, impl_->d_head_proxy_d2 + (size_t) row0 * kProxyBlocks,
                impl_->d_head_proxy_codes + (size_t) row0 * kProxyRowU2, rows);
            if (impl_->batched_head) {
                const unsigned fb = (unsigned) ((rows + kFoldBuildRows - 1) / kFoldBuildRows);
                ds_build_fold_proxy_f32_kernel<<<fb, kDsRank, 0, s>>>(
                    d_chunk, impl_->d_hidden_w, impl_->d_hidden_b,
                    impl_->d_fold_proxy_d2 + (size_t) row0 * kFoldBlocks,
                    impl_->d_fold_proxy_codes + (size_t) row0 * kFoldRowU2,
                    impl_->d_fold_b + row0, rows);
            }
        }
        CK(cudaStreamSynchronize(s));
        cudaFree(d_chunk);
    }

    CK(cudaStreamSynchronize((cudaStream_t) stream));
    ready_ = true;
    std::fprintf(stderr, "ink2gpu: P7b DSpark drafter loaded (%s): 3 NVFP4 DFlare layers (full_cap=%d) + 2-bit %s = %.1f MiB VRAM, "
                         "markov_w1 %.1f MiB pinned host\n",
                 mtp_path.c_str(), full_cap,
                 impl_->batched_head ? "batched head_proxy+fold_proxy" : "unbatched head_proxy",
                 vram_bytes_ / 1048576.0, host_bytes_ / 1048576.0);
    return true;
}

void DsparkDrafter::close() {
    if (!impl_) return;
    auto cf = [](void* p) { if (p) cudaFree(p); };
    cf(impl_->d_alpha); cf(impl_->d_mask); cf(impl_->d_norm); cf(impl_->d_markov_dflare);
    cf(impl_->d_rnn_b); cf(impl_->d_w_sp); cf(impl_->d_w_h); cf(impl_->d_w_f);
    cf(impl_->d_hidden_w); cf(impl_->d_hidden_b); cf(impl_->d_head_proxy_d2); cf(impl_->d_head_proxy_codes);
    cf(impl_->d_fold_proxy_d2); cf(impl_->d_fold_proxy_codes); cf(impl_->d_fold_b);
    cf(impl_->d_base_approx); cf(impl_->d_lat_q);
    if (impl_->h_markov_w1) cudaFreeHost(impl_->h_markov_w1);
    else if (impl_->d_markov_w1) cudaFree(impl_->d_markov_w1);
    for (int l = 0; l < kDsLayers; ++l) {
        Impl::Layer& L = impl_->layers[l];
        cf(L.attn_norm); cf(L.post_norm); cf(L.dflare_norm);
        cf(L.q_norm); cf(L.k_norm); cf(L.k_norm_ctx);
        cf(L.q.dev); cf(L.k.dev); cf(L.v.dev); cf(L.o.dev);
        cf(L.k_ctx.dev); cf(L.v_ctx.dev); cf(L.gate.dev); cf(L.up.dev); cf(L.down.dev);
        cf(L.ck); cf(L.cks); cf(L.cv); cf(L.cvs);
    }
    cf(impl_->d_f_ring); cf(impl_->d_x); cf(impl_->d_h);
    cf(impl_->d_q); cf(impl_->d_k); cf(impl_->d_v); cf(impl_->d_attn);
    cf(impl_->d_g); cf(impl_->d_u); cf(impl_->d_xq);
    cf(impl_->d_ctx_f); cf(impl_->d_ctx_h); cf(impl_->d_state); cf(impl_->d_latent);
    for (int i = 0; i <= kDsMaxDrafts; ++i) {
        if (impl_->draft_execs[i]) cudaGraphExecDestroy(impl_->draft_execs[i]);
        if (impl_->draft_graphs[i]) cudaGraphDestroy(impl_->draft_graphs[i]);
        impl_->draft_execs[i] = nullptr;
        impl_->draft_graphs[i] = nullptr;
    }
    cf(impl_->d_vq); cf(impl_->d_cands); cf(impl_->d_draft_ids); cf(impl_->d_pos0); cf(impl_->d_draft_conf);
    cf(impl_->d_attn_partial); cf(impl_->d_rescore_rows); cf(impl_->d_exact_v_f32); cf(impl_->d_exact_logits);
    delete impl_;
    impl_ = nullptr;
    ready_ = false;
    vram_bytes_ = 0;
    host_bytes_ = 0;
}

void DsparkDrafter::reset(void* stream) {
    if (!ready_) return;
    CK(cudaMemsetAsync(impl_->d_f_ring, 0, sizeof(float) * kDsFrRing * NE, (cudaStream_t) stream));
}

void DsparkDrafter::commit_context(const float* const taps[kDsTargets], int pos0, int n_tokens, void* stream) {
    if (!ready_ || n_tokens <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    // Process in chunks of up to `kDsBlock` (8) tokens so `d_xq`/`d_k`/`d_v` scratch fits any prefill width!
    for (int off = 0; off < n_tokens; off += kDsBlock) {
        const int m = (std::min)(kDsBlock, n_tokens - off);
        const float* t0 = taps[0] + (size_t) off * NE;
        const float* t1 = taps[1] + (size_t) off * NE;
        const float* t2 = taps[2] + (size_t) off * NE;
        const float* t3 = taps[3] + (size_t) off * NE;
        // 1. Markov head context `f` -> `d_f_ring[(pos0 + off + col) % 32]`
        ds_mix_taps_kernel<<<(unsigned) m, 256, 0, s>>>(
            t0, t1, t2, t3, impl_->d_alpha + 3 * kDsTargets, impl_->d_markov_dflare,
            impl_->d_f_ring, nullptr, pos0 + off, kDsFrRing, m);
        // 2. 3 DFlare layers' context K/V
        for (int l = 0; l < kDsLayers; ++l) {
            Impl::Layer& L = impl_->layers[l];
            ds_mix_taps_kernel<<<(unsigned) m, 256, 0, s>>>(
                t0, t1, t2, t3, impl_->d_alpha + l * kDsTargets, L.dflare_norm,
                nullptr, impl_->d_xq, 0, 0, m);
            ds_nvfp4_mat_q8(L.k_ctx, impl_->d_xq, m, impl_->d_k, false, s);
            ds_nvfp4_mat_q8(L.v_ctx, impl_->d_xq, m, impl_->d_v, false, s);
            ds_head_norm_rope_kernel<<<dim3(NKVH, (unsigned) m), 64, 0, s>>>(
                impl_->d_k, L.k_norm_ctx, L.ck, L.cks, impl_->d_v, L.cv, L.cvs, NKVH, pos0 + off, nullptr, L.cap, m);
        }
    }
}

void DsparkDrafter::draft_block(int32_t anchor_tok, int pos0, int n_drafts,
                                int32_t* out_ids_host, float* out_conf_host, void* stream) {
    if (!ready_ || n_drafts <= 0) return;
    if (n_drafts > kDsMaxDrafts) n_drafts = kDsMaxDrafts;
    cudaStream_t s = (cudaStream_t) stream;

    static const bool exact_head = std::getenv("SLENDER_INK2_DSPARK_EXACT_HEAD") != nullptr;
    static const bool ds_prof = std::getenv("SLENDER_INK2_DSPARK_PROF") != nullptr;
    static const bool no_graph = std::getenv("SLENDER_INK2_NO_GRAPH") != nullptr;
    if (exact_head && impl_->d_exact_logits == nullptr) {
        CK(cudaMalloc((void**) &impl_->d_exact_logits, sizeof(float) * (size_t) N_VOCAB_UNPADDED));
        if (!gemv_q8_supported(impl_->head_type, NE) && impl_->d_exact_v_f32 == nullptr) {
            CK(cudaMalloc((void**) &impl_->d_exact_v_f32, sizeof(float) * (size_t) NE));
        }
    }

    // Upload per-step scalar inputs (`anchor_tok`, `pos0`) outside the captured graph.
    CK(cudaMemcpyAsync(impl_->d_draft_ids, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(impl_->d_pos0, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, s));

    auto run_body = [&]() {
        // 1. Prepare 8 block rows: x[0] = rms(embed(anchor)) * tok_norm, x[1..7] = mask_embed
        embed_rows(impl_->emb_type, impl_->emb_dev, impl_->emb_row_bytes, impl_->d_draft_ids, 1, NE, impl_->d_x, s);
        ds_rmsnorm_q8_kernel<<<1, 256, 0, s>>>(impl_->d_x, impl_->tok_norm, impl_->d_x, nullptr, NE, 1);
        ds_fill_masks_kernel<<<dim3((NE + 255) / 256, kDsBlock - 1), 256, 0, s>>>(impl_->d_x, impl_->d_mask);

        // 2. Run 3 DFlare layers across all 8 block rows
        for (int l = 0; l < kDsLayers; ++l) {
            Impl::Layer& L = impl_->layers[l];
            ds_rmsnorm_q8_kernel<<<kDsBlock, 256, 0, s>>>(impl_->d_x, L.attn_norm, nullptr, impl_->d_xq, NE, kDsBlock);
            ds_nvfp4_mat_q8(L.q, impl_->d_xq, kDsBlock, impl_->d_q, false, s);
            ds_nvfp4_mat_q8(L.k, impl_->d_xq, kDsBlock, impl_->d_k, false, s);
            ds_nvfp4_mat_q8(L.v, impl_->d_xq, kDsBlock, impl_->d_v, false, s);
            ds_head_norm_rope_kernel<<<dim3(NHEADS, kDsBlock), 64, 0, s>>>(
                impl_->d_q, L.q_norm, nullptr, nullptr, nullptr, nullptr, nullptr, NHEADS, 0, impl_->d_pos0, L.cap, kDsBlock);
            ds_head_norm_rope_kernel<<<dim3(NKVH, kDsBlock), 64, 0, s>>>(
                impl_->d_k, L.k_norm, nullptr, nullptr, nullptr, nullptr, nullptr, NKVH, 0, impl_->d_pos0, L.cap, kDsBlock);

            if (!L.is_local) {
                ds_block_attn_splitk_kernel<<<dim3(kDsSplits, NKVH), 128, 0, s>>>(
                    impl_->d_q, L.ck, L.cks, L.cv, L.cvs, impl_->d_attn_partial, impl_->d_pos0, L.cap);
                ds_block_attn_combine_kernel<<<dim3(NHEADS, kDsBlock), 128, 0, s>>>(
                    impl_->d_q, impl_->d_k, impl_->d_v, impl_->d_attn_partial, impl_->d_attn);
            } else {
                ds_block_attn_kernel<<<dim3(NHEADS, kDsBlock), 128, 0, s>>>(
                    impl_->d_q, impl_->d_k, impl_->d_v, L.ck, L.cks, L.cv, L.cvs, impl_->d_attn, impl_->d_pos0,
                    1, L.cap);
            }

            ds_quant_q8_kernel<<<dim3(NHEADS * HD / 32, kDsBlock), 32, 0, s>>>(
                impl_->d_attn, impl_->d_xq, NHEADS * HD, kDsBlock);
            ds_nvfp4_mat_q8(L.o, impl_->d_xq, kDsBlock, impl_->d_x, true, s);

            ds_rmsnorm_q8_kernel<<<kDsBlock, 256, 0, s>>>(impl_->d_x, L.post_norm, nullptr, impl_->d_xq, NE, kDsBlock);
            ds_nvfp4_mat_q8(L.gate, impl_->d_xq, kDsBlock, impl_->d_g, false, s);
            ds_nvfp4_mat_q8(L.up, impl_->d_xq, kDsBlock, impl_->d_u, false, s);
            ds_swiglu_q8_kernel<<<dim3(kDsMlp / 32, kDsBlock), 32, 0, s>>>(
                impl_->d_g, impl_->d_u, impl_->d_xq, kDsMlp, kDsBlock);
            ds_nvfp4_mat_q8(L.down, impl_->d_xq, kDsBlock, impl_->d_x, true, s);
        }

        const bool use_batched = impl_->batched_head && !exact_head && n_drafts > 1;

        // 3. Final norm on draft rows 1..n_drafts -> `d_h[0..n_drafts-1]` (and Q8_1 `d_xq` when batched head is active)
        ds_rmsnorm_q8_kernel<<<(unsigned) n_drafts, 256, 0, s>>>(
            impl_->d_x + NE, impl_->d_norm, impl_->d_h, use_batched ? impl_->d_xq : nullptr, NE, n_drafts);

        // 4. Precompute Markov context projections `ctx_f` (from `pos0 - 1`) and `ctx_h[0..n_drafts-1]`,
        //    plus single-pass batched 2-bit `head_proxy @ h[0..n_drafts-1]` -> `d_base_approx` (7x less VRAM BW!).
        ds_bf16_mat_kernel<<<dim3((kDsRnn + 3) / 4, 1), 128, 0, s>>>(
            impl_->d_w_f, impl_->d_f_ring, impl_->d_rnn_b, impl_->d_ctx_f, NE, kDsRnn, 1, impl_->d_pos0);
        ds_bf16_mat_kernel<<<dim3((kDsRnn + 3) / 4, (unsigned) n_drafts), 128, 0, s>>>(
            impl_->d_w_h, impl_->d_h, nullptr, impl_->d_ctx_h, NE, kDsRnn, n_drafts);
        if (use_batched) {
            ds_screen_2bit_batched(impl_->d_head_proxy_d2, impl_->d_head_proxy_codes,
                                   impl_->d_xq, impl_->d_base_approx, n_drafts, N_VOCAB_UNPADDED, s);
        }

        // 5. Markov recurrence + 2-bit screen + exact Q8_0 rescore (zero host syncs across drafts!)
        CK(cudaMemsetAsync(impl_->d_state, 0, sizeof(float) * kDsRank, s));
        for (int i = 0; i < n_drafts; ++i) {
            ds_markov_step_kernel<<<1, kDsRank, 0, s>>>(
                impl_->d_ctx_h + (size_t) i * kDsRnn, impl_->d_ctx_f,
                impl_->d_w_sp, impl_->d_markov_w1, impl_->d_draft_ids + i,
                impl_->d_state, impl_->d_latent, use_batched ? impl_->d_lat_q : nullptr);
            ds_hidden_out_q8_kernel<<<NE / 32, 32, 0, s>>>(
                impl_->d_h + (size_t) i * NE, impl_->d_hidden_w, impl_->d_hidden_b, impl_->d_latent, impl_->d_vq);
            if (exact_head) {
                if (gemv_q8_supported(impl_->head_type, NE)) {
                    gemv_q8(impl_->head_type, impl_->head_q8, impl_->d_vq, impl_->d_exact_logits, NE, N_VOCAB_UNPADDED, 1, s);
                } else {
                    ds_dequant_q8_1_kernel<<<NE / 32, 32, 0, s>>>(impl_->d_vq, impl_->d_exact_v_f32);
                    gemv_f32(impl_->head_type, impl_->head_q8, impl_->d_exact_v_f32, impl_->d_exact_logits, NE, N_VOCAB_UNPADDED, 1, s);
                }
                argmax_rows(impl_->d_exact_logits, impl_->d_draft_ids + (i + 1), N_VOCAB_UNPADDED, 1, s);
            } else if (use_batched) {
                ds_fold_screen_2bit_kernel<<<kScreenChunks, 256, 0, s>>>(
                    impl_->d_fold_proxy_d2, impl_->d_fold_proxy_codes, impl_->d_fold_b,
                    impl_->d_base_approx + (size_t) i * N_VOCAB_UNPADDED,
                    impl_->d_lat_q, impl_->d_cands, N_VOCAB_UNPADDED);
                if (impl_->head_type == 8) {
                    ds_rescore_q8_kernel<<<1, 256, 0, s>>>(
                        (const uint8_t*) impl_->head_q8, impl_->d_vq, impl_->d_cands,
                        impl_->d_draft_ids + (i + 1), impl_->d_draft_conf + i);
                } else {
                    embed_rows(impl_->head_type, impl_->head_q8, impl_->head_row_bytes, impl_->d_cands, kScreenTopK, NE,
                               impl_->d_rescore_rows, s);
                    ds_rescore_f32_kernel<<<1, 256, 0, s>>>(
                        impl_->d_rescore_rows, impl_->d_vq, impl_->d_cands,
                        impl_->d_draft_ids + (i + 1), impl_->d_draft_conf + i);
                }
            } else {
                ds_screen_2bit_kernel<<<kScreenChunks, 256, 0, s>>>(
                    impl_->d_head_proxy_d2, impl_->d_head_proxy_codes, impl_->d_vq, impl_->d_cands, N_VOCAB_UNPADDED);
                if (impl_->head_type == 8) {
                    ds_rescore_q8_kernel<<<1, 256, 0, s>>>(
                        (const uint8_t*) impl_->head_q8, impl_->d_vq, impl_->d_cands,
                        impl_->d_draft_ids + (i + 1), impl_->d_draft_conf + i);
                } else {
                    embed_rows(impl_->head_type, impl_->head_q8, impl_->head_row_bytes, impl_->d_cands, kScreenTopK, NE,
                               impl_->d_rescore_rows, s);
                    ds_rescore_f32_kernel<<<1, 256, 0, s>>>(
                        impl_->d_rescore_rows, impl_->d_vq, impl_->d_cands,
                        impl_->d_draft_ids + (i + 1), impl_->d_draft_conf + i);
                }
            }
        }
    };

    if (!no_graph && !ds_prof) {
        if (impl_->draft_execs[n_drafts] == nullptr) {
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                run_body();
                if (cudaStreamEndCapture(s, &g) == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t ex = nullptr;
                    if (cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0) == cudaSuccess && ex != nullptr) {
                        impl_->draft_graphs[n_drafts] = g;
                        impl_->draft_execs[n_drafts] = ex;
                    } else {
                        cudaGraphDestroy(g);
                    }
                }
            }
        }
        if (impl_->draft_execs[n_drafts] != nullptr) {
            CK(cudaGraphLaunch(impl_->draft_execs[n_drafts], s));
        } else {
            run_body();
        }
    } else {
        run_body();
    }

    // 6. Single D2H readback of all `n_drafts` IDs & confidences
    CK(cudaMemcpyAsync(out_ids_host, impl_->d_draft_ids + 1, sizeof(int32_t) * (size_t) n_drafts,
                       cudaMemcpyDeviceToHost, s));
    if (out_conf_host != nullptr) {
        CK(cudaMemcpyAsync(out_conf_host, impl_->d_draft_conf, sizeof(float) * (size_t) n_drafts,
                           cudaMemcpyDeviceToHost, s));
    }
    CK(cudaStreamSynchronize(s));
}

}  // namespace slender::ink2gpu

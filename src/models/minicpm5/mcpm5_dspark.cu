// Queue 2 Wave 2A-3: MiniCPM5-15B-A2.5B DSpark speculative drafter — 100% sm_89 + sm_120 portable CUDA, 0-spill.

#include "mcpm5_dspark.hpp"
#include "mcpm5_kernels.hpp"
#include "memory/detail.hpp"

#include <slender/artifact/gguf_reader.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
#define MCPM5_DS_DP4A(a, b, c) __dp4a((a), (b), (c))
#else
__device__ __forceinline__ int mcpm5_ds_dp4a_sw(int a, int b, int c) {
    int s = c;
    s += (int) (signed char) (a & 0xFF) * (int) (signed char) (b & 0xFF);
    s += (int) (signed char) ((a >> 8) & 0xFF) * (int) (signed char) ((b >> 8) & 0xFF);
    s += (int) (signed char) ((a >> 16) & 0xFF) * (int) (signed char) ((b >> 16) & 0xFF);
    s += (int) (signed char) ((a >> 24) & 0xFF) * (int) (signed char) ((b >> 24) & 0xFF);
    return s;
}
#define MCPM5_DS_DP4A(a, b, c) mcpm5_ds_dp4a_sw((a), (b), (c))
#endif

namespace slender::mcpm5gpu {
namespace {

constexpr int kLayers = 5;
constexpr int kNumTaps = Mcpm5Dspark::kNumTaps;       // 5
constexpr int kMaxBlock = 8;                          // supports sample_from_anchor=true (<=7) & false (<=8) + commit chunk 8
constexpr int kEncIn = kNumTaps * kNE;                // 10240
constexpr int kNFF = 8192;
constexpr int kRank = 256;
constexpr int kConfIn = kNE + kRank;                  // 2304
constexpr int kDsSplits = 16;
constexpr int kQGroup = 2;                            // 2 Q heads/block -> 16 Q-groups x 16 splits = 256 CTAs, 0 stack spill
constexpr int kAttnTile = 64;                         // 64 context keys/tile -> <=14.5 KiB SMEM
constexpr int kProxyBlocks = kNE / 128;               // 16 blocks of 128 elems/row
constexpr int kProxyRowU2 = kNE / 32;                 // 64 uint2s (512 B) of 2-bit codes/row (8-byte aligned)
constexpr int kScreenChunks = 128;                    // 128 blocks screening vocab -> 128 top candidates
constexpr int kScreenTopK = 128;

struct Q8_1Blk {
    __half d;
    __half s;
    signed char qs[32];
};
static_assert(sizeof(Q8_1Blk) == 36, "Q8_1Blk must be 36B");

struct Q8_0Blk {
    __half d;
    signed char qs[32];
};
static_assert(sizeof(Q8_0Blk) == 34, "Q8_0Blk must be 34B");

struct NvFp4Blk {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(NvFp4Blk) == 36, "NvFp4Blk must be 36B");

struct NvFp4Mat {
    uint8_t* dev = nullptr;
    float scale = 1.0f;
    int n_out = 0;
    int n_in = 0;
    size_t bytes = 0;
};

// Single 64-byte pack for device-to-host readback: ids[0]=anchor, ids[1..7]=drafts, confs[0..6]=confidences.
struct DraftOutPack {
    int32_t ids[kMaxBlock];
    float confs[kMaxBlock];
};
static_assert(sizeof(DraftOutPack) == 64, "DraftOutPack must be 64B");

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
    const float s = ds_warp_sum((float) q * d);
    if (lane == 0) {
        dst->d = __float2half(d);
        dst->s = __float2half(s);
    }
}

__device__ __forceinline__ int ds_unpack_2bit_byte(uint32_t b) {
    return (int) ((b & 0x03u) | ((b & 0x0Cu) << 6) | ((b & 0x30u) << 12) | ((b & 0xC0u) << 18));
}

// ---------------------------------------------------------------------------------------------------------------
// Multi-column (1..8) NVFP4 x Q8_1 GEMM (`dp4a`, reads weight row ONCE across all `ncols` tokens!)
// Grid: ((n_out + 3) / 4, 1), Block: 128 (4 warps = 4 output rows/block).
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
    const int xq_stride = nb64 * 2;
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
                int sumi = MCPM5_DS_DP4A(v0[i].x, *(const int*) (bq8->qs + 4 * (i8 + 0)), 0);
                sumi = MCPM5_DS_DP4A(v0[i].y, *(const int*) (bq8->qs + 4 * (i8 + 2)), sumi);
                sumi = MCPM5_DS_DP4A(v1[i].x, *(const int*) (bq8->qs + 4 * (i8 + 1)), sumi);
                sumi = MCPM5_DS_DP4A(v1[i].y, *(const int*) (bq8->qs + 4 * (i8 + 3)), sumi);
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
    } else if (ncols <= 7) {
        ds_nvfp4_mat_q8_kernel<7><<<blocks, 128, 0, s>>>((const NvFp4Blk*) m.dev, nb64, m.scale, xq, ncols, out, m.n_out, add_to_out);
    } else {
        ds_nvfp4_mat_q8_kernel<8><<<blocks, 128, 0, s>>>((const NvFp4Blk*) m.dev, nb64, m.scale, xq, ncols, out, m.n_out, add_to_out);
    }
}

// Concatenate 5 target taps `[ncols, 2048]` directly into Q8_1 `[ncols, 10240 / 32]` (0 intermediate F32 buffer!).
// Grid: dim3(kEncIn / 32 = 320, ncols), Block: 32.
__global__ void ds_concat_taps_q8_kernel(const float* __restrict__ t0, const float* __restrict__ t1,
                                         const float* __restrict__ t2, const float* __restrict__ t3,
                                         const float* __restrict__ t4,
                                         Q8_1Blk* __restrict__ out_q8, int ncols) {
    const int b = blockIdx.x;    // 0..319
    const int col = blockIdx.y;  // 0..ncols-1
    const int lane = threadIdx.x;
    constexpr int kBlksPerTap = kNE / 32;  // 64
    constexpr int kEncBlks = kEncIn / 32;  // 320
    if (col >= ncols || b >= kEncBlks) return;

    const int tap = b / kBlksPerTap;
    const int sub = b - tap * kBlksPerTap;
    const float* src = (tap == 0) ? t0 : ((tap == 1) ? t1 : ((tap == 2) ? t2 : ((tap == 3) ? t3 : t4)));
    const float v = src[(size_t) col * kNE + sub * 32 + lane];
    ds_warp_store_q8_1(v, out_q8 + (size_t) col * kEncBlks + b, lane);
}

// Embed `n_block` block rows from target Q8_0 `token_embd.weight` (device or mapped pinned host UVA pointer):
// row 0 = embed(*anchor_tok_d), rows 1..n_block-1 = embed(mask_tok). Optional `embd_scale` if > 0.
// Grid: dim3(kNE / 32 = 64, n_block), Block: 32.
__global__ void ds_embed_block_q8_kernel(const uint8_t* __restrict__ emb_q8,
                                         const int32_t* __restrict__ anchor_tok_d,
                                         int32_t mask_tok, float embd_scale,
                                         float* __restrict__ out_x, int n_block) {
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    constexpr int kNb = kNE / 32;
    if (b >= kNb || row >= n_block) return;

    const int32_t tok = (row == 0) ? *anchor_tok_d : mask_tok;
    const Q8_0Blk* blk = (const Q8_0Blk*) (emb_q8 + (size_t) tok * kNb * sizeof(Q8_0Blk)) + b;
    const float sc = __half2float(blk->d) * (embd_scale > 0.0f ? embd_scale : 1.0f);
    out_x[(size_t) row * kNE + b * 32 + lane] = sc * (float) blk->qs[lane];
}

__global__ void ds_fill_block_toks_kernel(const int32_t* __restrict__ anchor_tok_d,
                                          int32_t mask_tok, int32_t* __restrict__ out_toks, int n_block) {
    const int i = threadIdx.x;
    if (i < n_block) out_toks[i] = (i == 0) ? *anchor_tok_d : mask_tok;
}

__global__ void ds_scale_f32_kernel(float* __restrict__ x, float scale, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] *= scale;
}

// Fused RMSNorm -> optional F32 + optional Q8_1 for `ncols` rows of width `kNE`.
// Grid: (ncols, 1), Block: 256.
__global__ void ds_rmsnorm_q8_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                     float* __restrict__ out_f32, Q8_1Blk* __restrict__ out_q8,
                                     int ncols, float eps) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sh_x[kNE];
    __shared__ float sh_red[8];
    constexpr int e4 = kNE >> 2;
    const float4* x4 = (const float4*) (x + (size_t) col * kNE);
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
        if (lane == 0) sh_red[0] = rsqrtf(t / (float) kNE + eps);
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
        float4* dst4 = (float4*) (out_f32 + (size_t) col * kNE);
        for (int i = tid; i < e4; i += 256) dst4[i] = ((const float4*) sh_x)[i];
    }
    if (out_q8 != nullptr) {
        constexpr int nb = kNE >> 5;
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

// SwiGLU (silu(g) * u) -> Q8_1 directly! Grid: (kNFF / 32, ncols), Block: 32.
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

// Per-head RMSNorm + NeoX RoPE (half-split pair `(d, d + 64)`) + optional per-head symmetric int8 KV cache store.
// Grid: dim3(n_heads, ncols), Block: 64.
__global__ void ds_head_norm_rope_kernel(float* __restrict__ x, const float* __restrict__ norm_w,
                                         int8_t* __restrict__ cache_k, __half* __restrict__ cache_ks,
                                         const float* __restrict__ src_v,
                                         int8_t* __restrict__ cache_v, __half* __restrict__ cache_vs,
                                         int n_heads, int pos0, const int32_t* __restrict__ pos0_d,
                                         int cap, int ncols, float eps, float rope_theta) {
    const int h = blockIdx.x;
    const int col = blockIdx.y;
    const int d = threadIdx.x;  // 0..63
    if (h >= n_heads || col >= ncols) return;

    float* xp = x + (size_t) col * n_heads * kHD + (size_t) h * kHD;
    const float a0 = xp[d];
    const float a1 = xp[d + 64];
    float ss = a0 * a0 + a1 * a1;
    __shared__ float sh_ss[2];
    const int warp = d >> 5, lane = d & 31;
    ss = ds_warp_sum(ss);
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    const float iv = rsqrtf((sh_ss[0] + sh_ss[1]) / (float) kHD + eps);
    const float v0 = a0 * iv * norm_w[d];
    const float v1 = a1 * iv * norm_w[d + 64];

    const int pos = (pos0_d != nullptr ? *pos0_d : pos0) + col;
    const float inv_freq = powf(rope_theta, -2.0f * (float) d / (float) kHD);
    const float ang = (float) pos * inv_freq;
    float s, c;
    sincosf(ang, &s, &c);
    const float r0 = v0 * c - v1 * s;
    const float r1 = v0 * s + v1 * c;

    if (cache_k != nullptr) {
        const int cell = pos % cap;
        float km = fmaxf(fabsf(r0), fabsf(r1));
        for (int off = 16; off; off >>= 1) km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
        if (lane == 0) sh_ss[warp] = km;
        __syncthreads();
        const float kmax = fmaxf(sh_ss[0], sh_ss[1]);
        const float kd = kmax * (1.0f / 127.0f);
        const float kinv = kd > 0.0f ? (1.0f / kd) : 0.0f;
        int8_t* ck = cache_k + (size_t) cell * n_heads * kHD + (size_t) h * kHD;
        int q0 = (int) lrintf(r0 * kinv), q1 = (int) lrintf(r1 * kinv);
        ck[d] = (int8_t) (q0 < -127 ? -127 : (q0 > 127 ? 127 : q0));
        ck[d + 64] = (int8_t) (q1 < -127 ? -127 : (q1 > 127 ? 127 : q1));
        if (d == 0) cache_ks[(size_t) cell * n_heads + h] = __float2half_rn(kd);
        if (cache_v != nullptr && src_v != nullptr) {
            const float* vp = src_v + (size_t) col * n_heads * kHD + (size_t) h * kHD;
            const float vv0 = vp[d], vv1 = vp[d + 64];
            float vm = fmaxf(fabsf(vv0), fabsf(vv1));
            for (int off = 16; off; off >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
            if (lane == 0) sh_ss[warp] = vm;
            __syncthreads();
            const float vmax = fmaxf(sh_ss[0], sh_ss[1]);
            const float vd = vmax * (1.0f / 127.0f);
            const float vinv = vd > 0.0f ? (1.0f / vd) : 0.0f;
            int8_t* cv = cache_v + (size_t) cell * n_heads * kHD + (size_t) h * kHD;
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

// ---------------------------------------------------------------------------------------------------------------
// Split-K non-causal full attention for MiniCPM5 DSpark (`32 Q / 2 KV = 16:1 GQA`, `kQGroup = 2` -> 0 stack spill!)
// Grid: dim3(kDsSplits = 16, kNH / kQGroup = 16) = 256 CTAs, Block: 128 (4 warps).
// ---------------------------------------------------------------------------------------------------------------
template <int MaxBlock>
__global__ void ds_block_attn_splitk_kernel(const float* __restrict__ q_blk,
                                            const int8_t* __restrict__ ck_ctx, const __half* __restrict__ cks_ctx,
                                            const int8_t* __restrict__ cv_ctx, const __half* __restrict__ cvs_ctx,
                                            float* __restrict__ partial, const int32_t* __restrict__ pos0_d,
                                            int cap, int n_block, float kq_scale) {
    constexpr int kTotalQ = kQGroup * MaxBlock;
    const int split = blockIdx.x;
    const int qg = blockIdx.y;            // 0..15
    const int h0 = qg * kQGroup;          // 0, 2, ..., 30
    const int kvh = h0 / (kNH / kNKVH);   // 0 or 1
    const int tid = threadIdx.x;          // 0..127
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

    __shared__ float sh_q[kQGroup][MaxBlock][kHD];
    __shared__ float sh_sc[kQGroup][MaxBlock][kAttnTile];
    __shared__ float sh_vred[4][kHD];
    __shared__ float sh_red[kTotalQ][4];
    __shared__ float sh_m[kTotalQ];
    __shared__ float sh_m_run[kTotalQ];
    __shared__ float sh_l_run[kTotalQ];
    __shared__ float sh_corr[kTotalQ];
    __shared__ float sh_sum[kTotalQ];

#pragma unroll
    for (int g = 0; g < kQGroup; ++g) {
        const int h = h0 + g;
#pragma unroll
        for (int r = 0; r < MaxBlock; ++r) {
            sh_q[g][r][tid] = (r < n_block) ? q_blk[((size_t) r * kNH + h) * kHD + tid] : 0.0f;
        }
    }
    if (tid < kTotalQ) {
        sh_m_run[tid] = -1e30f;
        sh_l_run[tid] = 0.0f;
    }
    __syncthreads();

    float acc[kQGroup][MaxBlock][4];
#pragma unroll
    for (int g = 0; g < kQGroup; ++g) {
#pragma unroll
        for (int r = 0; r < MaxBlock; ++r) {
            acc[g][r][0] = acc[g][r][1] = acc[g][r][2] = acc[g][r][3] = 0.0f;
        }
    }

    for (int t0 = s0; t0 < s1; t0 += kAttnTile) {
        const int nt = (s1 - t0 < kAttnTile) ? (s1 - t0) : kAttnTile;
        // 1. Coalesced vectorized int8 K load shared across kQGroup x n_block queries
        for (int j = warp; j < nt; j += 4) {
            const int cell = (t0 + j) % cap;
            const int8_t* kh = ck_ctx + (size_t) cell * kNKVH * kHD + (size_t) kvh * kHD;
            const float ks = __half2float(cks_ctx[(size_t) cell * kNKVH + kvh]) * kq_scale;
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kh + d0));
            const float k0 = (float) (int8_t) (k4 & 0xFFu);
            const float k1 = (float) (int8_t) ((k4 >> 8) & 0xFFu);
            const float k2 = (float) (int8_t) ((k4 >> 16) & 0xFFu);
            const float k3 = (float) (int8_t) ((k4 >> 24) & 0xFFu);
#pragma unroll
            for (int g = 0; g < kQGroup; ++g) {
#pragma unroll
                for (int r = 0; r < MaxBlock; ++r) {
                    if (r >= n_block) break;
                    const float dot = ds_warp_sum(sh_q[g][r][d0 + 0] * k0 + sh_q[g][r][d0 + 1] * k1 +
                                                  sh_q[g][r][d0 + 2] * k2 + sh_q[g][r][d0 + 3] * k3);
                    if (lane == 0) sh_sc[g][r][j] = dot * ks;
                }
            }
        }
        __syncthreads();

        // 2. Batched online softmax (kAttnTile == 64 -> warps 0 & 1 cover all 64 keys)
#pragma unroll
        for (int g = 0; g < kQGroup; ++g) {
#pragma unroll
            for (int r = 0; r < MaxBlock; ++r) {
                if (r >= n_block) break;
                float lm = (tid < nt) ? sh_sc[g][r][tid] : -1e30f;
                for (int off = 16; off; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xFFFFFFFFu, lm, off));
                if (lane == 0) sh_red[g * MaxBlock + r][warp] = lm;
            }
        }
        __syncthreads();
        if (tid < kTotalQ && (tid % MaxBlock) < n_block) {
            float mx = sh_m_run[tid];
            mx = fmaxf(mx, sh_red[tid][0]);
            mx = fmaxf(mx, sh_red[tid][1]);
            sh_m[tid] = mx;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kQGroup; ++g) {
#pragma unroll
            for (int r = 0; r < MaxBlock; ++r) {
                if (r >= n_block) break;
                const float m_new = sh_m[g * MaxBlock + r];
                float p = (tid < nt) ? expf(sh_sc[g][r][tid] - m_new) : 0.0f;
                if (tid < nt) sh_sc[g][r][tid] = p;
                const float wsum = ds_warp_sum(p);
                if (lane == 0) sh_red[g * MaxBlock + r][warp] = wsum;
            }
        }
        __syncthreads();
        if (tid < kTotalQ && (tid % MaxBlock) < n_block) {
            const float m_new = sh_m[tid];
            const float m_old = sh_m_run[tid];
            const float corr = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
            sh_sum[tid] = sh_red[tid][0] + sh_red[tid][1];
            sh_l_run[tid] = sh_l_run[tid] * corr + sh_sum[tid];
            sh_corr[tid] = corr;
            sh_m_run[tid] = m_new;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kQGroup; ++g) {
#pragma unroll
            for (int r = 0; r < MaxBlock; ++r) {
                if (r >= n_block) break;
                const float corr = sh_corr[g * MaxBlock + r];
                acc[g][r][0] *= corr;
                acc[g][r][1] *= corr;
                acc[g][r][2] *= corr;
                acc[g][r][3] *= corr;
            }
        }

        // 3. Zero-barrier coalesced 4-warp register V pass
        for (int j = warp; j < nt; j += 4) {
            const int cell = (t0 + j) % cap;
            const int8_t* vh = cv_ctx + (size_t) cell * kNKVH * kHD + (size_t) kvh * kHD;
            const float vs = __half2float(cvs_ctx[(size_t) cell * kNKVH + kvh]);
            const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(vh + d0));
            const float v0 = vs * (float) (int8_t) (v4 & 0xFFu);
            const float v1 = vs * (float) (int8_t) ((v4 >> 8) & 0xFFu);
            const float v2 = vs * (float) (int8_t) ((v4 >> 16) & 0xFFu);
            const float v3 = vs * (float) (int8_t) ((v4 >> 24) & 0xFFu);
#pragma unroll
            for (int g = 0; g < kQGroup; ++g) {
#pragma unroll
                for (int r = 0; r < MaxBlock; ++r) {
                    if (r >= n_block) break;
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

    // Final 4-warp reduction (ONCE per kernel, fully unrolled -> 0 stack spill!)
#pragma unroll
    for (int g = 0; g < kQGroup; ++g) {
        const int h = h0 + g;
#pragma unroll
        for (int r = 0; r < MaxBlock; ++r) {
            if (r >= n_block) break;
            sh_vred[warp][d0 + 0] = acc[g][r][0];
            sh_vred[warp][d0 + 1] = acc[g][r][1];
            sh_vred[warp][d0 + 2] = acc[g][r][2];
            sh_vred[warp][d0 + 3] = acc[g][r][3];
            __syncthreads();
            float* p = partial + (((size_t) split * kNH + h) * kMaxBlock + r) * (kHD + 2);
            if (tid == 0) {
                p[0] = sh_m_run[g * MaxBlock + r];
                p[1] = sh_l_run[g * MaxBlock + r];
            }
            p[2 + tid] = sh_vred[0][tid] + sh_vred[1][tid] + sh_vred[2][tid] + sh_vred[3][tid];
            __syncthreads();
        }
    }
}

void ds_block_attn_splitk(const float* q_blk, const int8_t* ck_ctx, const __half* cks_ctx,
                          const int8_t* cv_ctx, const __half* cvs_ctx, float* partial,
                          const int32_t* pos0_d, int cap, int n_block, float kq_scale, cudaStream_t s) {
    const dim3 grid(kDsSplits, kNH / kQGroup);
    if (n_block <= 1) {
        ds_block_attn_splitk_kernel<1><<<grid, 128, 0, s>>>(q_blk, ck_ctx, cks_ctx, cv_ctx, cvs_ctx, partial, pos0_d, cap, n_block, kq_scale);
    } else if (n_block <= 4) {
        ds_block_attn_splitk_kernel<4><<<grid, 128, 0, s>>>(q_blk, ck_ctx, cks_ctx, cv_ctx, cvs_ctx, partial, pos0_d, cap, n_block, kq_scale);
    } else if (n_block <= 7) {
        ds_block_attn_splitk_kernel<7><<<grid, 128, 0, s>>>(q_blk, ck_ctx, cks_ctx, cv_ctx, cvs_ctx, partial, pos0_d, cap, n_block, kq_scale);
    } else {
        ds_block_attn_splitk_kernel<8><<<grid, 128, 0, s>>>(q_blk, ck_ctx, cks_ctx, cv_ctx, cvs_ctx, partial, pos0_d, cap, n_block, kq_scale);
    }
}

// Combine kDsSplits partials + all `n_block` non-causal block rows (k_blk, v_blk in F32).
// Grid: dim3(kNH = 32, n_block), Block: 128.
__global__ void ds_block_attn_combine_kernel(const float* __restrict__ q_blk,
                                             const float* __restrict__ k_blk, const float* __restrict__ v_blk,
                                             const float* __restrict__ partial, float* __restrict__ out,
                                             int n_block, float kq_scale, float val_scale) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5, lane = tid & 31;
    const int kvh = h / (kNH / kNKVH);

    __shared__ float sh_q[kHD];
    __shared__ float sh_sc[kMaxBlock];
    __shared__ float sh_m;
    __shared__ float sh_sum;
    sh_q[tid] = q_blk[((size_t) row * kNH + h) * kHD + tid];
    __syncthreads();

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < kDsSplits; ++s) {
        const float* p = partial + (((size_t) s * kNH + h) * kMaxBlock + row) * (kHD + 2);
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

    // Fold all `n_block` non-causal block rows [0..n_block-1]
    for (int j = warp; j < n_block; j += 4) {
        const float* kh = k_blk + (size_t) j * kNKVH * kHD + (size_t) kvh * kHD;
        const int d0 = lane * 4;
        const float dot = ds_warp_sum(sh_q[d0 + 0] * kh[d0 + 0] + sh_q[d0 + 1] * kh[d0 + 1] +
                                      sh_q[d0 + 2] * kh[d0 + 2] + sh_q[d0 + 3] * kh[d0 + 3]);
        if (lane == 0) sh_sc[j] = dot * kq_scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = m_run;
        for (int j = 0; j < n_block; ++j) mx = fmaxf(mx, sh_sc[j]);
        sh_m = mx;
    }
    __syncthreads();
    const float m_new = sh_m;
    const float corr = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
    if (tid == 0) {
        float s = 0.0f;
        for (int j = 0; j < n_block; ++j) {
            sh_sc[j] = expf(sh_sc[j] - m_new);
            s += sh_sc[j];
        }
        sh_sum = s;
    }
    __syncthreads();
    l_run = l_run * corr + sh_sum;
    acc *= corr;
    for (int j = 0; j < n_block; ++j) {
        const float* vh = v_blk + (size_t) j * kNKVH * kHD + (size_t) kvh * kHD;
        acc += sh_sc[j] * vh[tid];
    }
    const float scale_out = (val_scale > 0.0f ? val_scale : 1.0f) / l_run;
    out[(size_t) row * kNH * kHD + (size_t) h * kHD + tid] = acc * scale_out;
}

// ---------------------------------------------------------------------------------------------------------------
// Zero-spill 2-bit `head_proxy` builder + batched 1-pass 2-bit screen + fused NVFP4 `markov_w2` screen
// + exact Q8_0 target `output.weight` + exact `markov_w2` top-128 rescore.
// ---------------------------------------------------------------------------------------------------------------

// Build planar 8-byte aligned 2-bit `head_proxy` (`d2 [vocab][16]` + `codes [vocab][64] uint2`) on GPU with 0 stack spill.
// Grid: (n_vocab), Block: 256 (8 warps; each warp handles 2 of the 16 128-elem blocks -> 1 warp per 128-elem block!).
__global__ void ds_build_head_proxy_kernel(const uint8_t* __restrict__ head_q8,
                                           __half* __restrict__ proxy_d2,
                                           uint2* __restrict__ proxy_codes, int n_vocab) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    if (row >= n_vocab) return;

    const Q8_0Blk* row_q8 = (const Q8_0Blk*) (head_q8 + (size_t) row * (kNE / 32) * sizeof(Q8_0Blk));
    for (int b = warp; b < kProxyBlocks; b += 8) {
        const Q8_0Blk* q8 = row_q8 + b * 4;
        const float v0 = __half2float(q8[0].d) * (float) q8[0].qs[lane];
        const float v1 = __half2float(q8[1].d) * (float) q8[1].qs[lane];
        const float v2 = __half2float(q8[2].d) * (float) q8[2].qs[lane];
        const float v3 = __half2float(q8[3].d) * (float) q8[3].qs[lane];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

        // Symmetric 2-bit codebook {-3, -1, +1, +3} = 2*code - 3 -> scale d2 = amax / 3.0f
        const float d2 = amax * (1.0f / 3.0f);
        const float inv = d2 > 0.0f ? (1.0f / d2) : 0.0f;
        if (lane == 0) proxy_d2[(size_t) row * kProxyBlocks + b] = __float2half_rn(d2);

        uint2* dst_u2 = proxy_codes + (size_t) row * kProxyRowU2 + b * 4;
        const int shift = 2 * (lane & 15);
        auto pack_sub = [&](float v, int sub) {
            const float x = v * inv;
            const uint32_t c = (x < -2.0f) ? 0u : (x < 0.0f ? 1u : (x < 2.0f ? 2u : 3u));
            uint32_t bits = c << shift;
            bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, 1);
            bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, 2);
            bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, 4);
            bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, 8);
            const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, bits, 16);
            if (lane == 0) dst_u2[sub] = make_uint2(bits, w1);
        };
        pack_sub(v0, 0);
        pack_sub(v1, 1);
        pack_sub(v2, 2);
        pack_sub(v3, 3);
    }
}

// Build 2-bit `head_proxy` rows [row0 .. row0 + n_rows - 1] from dequantized FP32 rows (any GGML quant type!).
// Grid: (n_rows), Block: 256 (8 warps; each warp handles 2 of the 16 128-elem blocks).
__global__ void ds_build_head_proxy_f32_kernel(const float* __restrict__ head_f32,
                                               __half* __restrict__ proxy_d2,
                                               uint2* __restrict__ proxy_codes,
                                               int row0, int n_rows) {
    const int lr = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lr >= n_rows) return;
    const int row = row0 + lr;

    const float* rf = head_f32 + (size_t) lr * kNE;
    for (int b = warp; b < kProxyBlocks; b += 8) {
        const float* blk = rf + b * 128;
        const float v0 = blk[0 * 32 + lane];
        const float v1 = blk[1 * 32 + lane];
        const float v2 = blk[2 * 32 + lane];
        const float v3 = blk[3 * 32 + lane];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        for (int off = 16; off; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

        const float d2 = amax * (1.0f / 3.0f);
        const float inv = d2 > 0.0f ? (1.0f / d2) : 0.0f;
        if (lane == 0) proxy_d2[(size_t) row * kProxyBlocks + b] = __float2half_rn(d2);

        uint2* dst_u2 = proxy_codes + (size_t) row * kProxyRowU2 + b * 4;
        const int shift = 2 * (lane & 15);
        auto pack_sub = [&](float v, int sub) {
            const float x = v * inv;
            const uint32_t c = (x < -2.0f) ? 0u : (x < 0.0f ? 1u : (x < 2.0f ? 2u : 3u));
            uint32_t bits = c << shift;
            bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, 1);
            bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, 2);
            bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, 4);
            bits |= __shfl_xor_sync(0xFFFFFFFFu, bits, 8);
            const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, bits, 16);
            if (lane == 0) dst_u2[sub] = make_uint2(bits, w1);
        };
        pack_sub(v0, 0);
        pack_sub(v1, 1);
        pack_sub(v2, 2);
        pack_sub(v3, 3);
    }
}

// Batched 1-pass 2-bit `head_proxy` screen: scans `67.7 MiB` head_proxy ONCE across ALL `n_drafts` (1..7) rows,
// emitting FP16 `out_base[n_drafts][n_vocab]` (~1.74 MiB).
// Grid: 256 blocks, Block: 256 (8 warps).
template <int MaxDrafts>
__global__ void ds_screen_2bit_batched_kernel(const __half* __restrict__ proxy_d2,
                                              const uint2* __restrict__ proxy_codes,
                                              const Q8_1Blk* __restrict__ h_q8,
                                              __half* __restrict__ out_base,
                                              int n_vocab, int n_drafts) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    constexpr int kRowWords = kProxyRowU2 * 9;  // 64 * 9 = 576 uint32s (2,304 B) per draft row
    __shared__ uint32_t sh_vq_raw[MaxDrafts * kRowWords];
    const uint32_t* src = (const uint32_t*) h_q8;
    const int total_words = n_drafts * kRowWords;
    for (int i = tid; i < total_words; i += 256) sh_vq_raw[i] = src[i];
    __syncthreads();
    const Q8_1Blk* sh_vq = (const Q8_1Blk*) sh_vq_raw;

    for (int row = bid * 8 + warp; row < n_vocab; row += gridDim.x * 8) {
        const __half* d2r = proxy_d2 + (size_t) row * kProxyBlocks;
        const uint2* cr = proxy_codes + (size_t) row * kProxyRowU2;
        float dot[MaxDrafts];
#pragma unroll
        for (int c = 0; c < MaxDrafts; ++c) dot[c] = 0.0f;

        // 64 Q8_1 blocks -> exactly 2 iterations per lane, unpacking 2-bit codes ONCE for all `n_drafts`!
#pragma unroll
        for (int xb = lane; xb < kProxyRowU2; xb += 32) {
            const uint2 w = cr[xb];
            const float d2 = __half2float(d2r[xb >> 2]);
            const int cx0 = ds_unpack_2bit_byte(w.x & 0xFFu);
            const int cx1 = ds_unpack_2bit_byte((w.x >> 8) & 0xFFu);
            const int cx2 = ds_unpack_2bit_byte((w.x >> 16) & 0xFFu);
            const int cx3 = ds_unpack_2bit_byte((w.x >> 24) & 0xFFu);
            const int cy0 = ds_unpack_2bit_byte(w.y & 0xFFu);
            const int cy1 = ds_unpack_2bit_byte((w.y >> 8) & 0xFFu);
            const int cy2 = ds_unpack_2bit_byte((w.y >> 16) & 0xFFu);
            const int cy3 = ds_unpack_2bit_byte((w.y >> 24) & 0xFFu);

#pragma unroll
            for (int c = 0; c < MaxDrafts; ++c) {
                if (c >= n_drafts) break;
                const Q8_1Blk* xblk = sh_vq + c * kProxyRowU2 + xb;
                int sumi = MCPM5_DS_DP4A(cx0, *(const int*) (xblk->qs + 0), 0);
                sumi = MCPM5_DS_DP4A(cx1, *(const int*) (xblk->qs + 4), sumi);
                sumi = MCPM5_DS_DP4A(cx2, *(const int*) (xblk->qs + 8), sumi);
                sumi = MCPM5_DS_DP4A(cx3, *(const int*) (xblk->qs + 12), sumi);
                sumi = MCPM5_DS_DP4A(cy0, *(const int*) (xblk->qs + 16), sumi);
                sumi = MCPM5_DS_DP4A(cy1, *(const int*) (xblk->qs + 20), sumi);
                sumi = MCPM5_DS_DP4A(cy2, *(const int*) (xblk->qs + 24), sumi);
                sumi = MCPM5_DS_DP4A(cy3, *(const int*) (xblk->qs + 28), sumi);
                const float2 ds = __half22float2(*reinterpret_cast<const half2*>(&xblk->d));
                dot[c] += d2 * (2.0f * ds.x * (float) sumi - 3.0f * ds.y);
            }
        }
#pragma unroll
        for (int c = 0; c < MaxDrafts; ++c) {
            if (c >= n_drafts) break;
            const float v = ds_warp_sum(dot[c]);
            if (lane == 0) out_base[(size_t) c * n_vocab + row] = __float2half_rn(v);
        }
    }
}

void ds_screen_2bit_batched(const __half* proxy_d2, const uint2* proxy_codes, const Q8_1Blk* h_q8,
                            __half* out_base, int n_vocab, int n_drafts, cudaStream_t s) {
    if (n_drafts <= 1) {
        ds_screen_2bit_batched_kernel<1><<<256, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, out_base, n_vocab, n_drafts);
    } else if (n_drafts <= 4) {
        ds_screen_2bit_batched_kernel<4><<<256, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, out_base, n_vocab, n_drafts);
    } else {
        ds_screen_2bit_batched_kernel<7><<<256, 256, 0, s>>>(proxy_d2, proxy_codes, h_q8, out_base, n_vocab, n_drafts);
    }
}

// Gather `markov_w1[prev]` from pinned mapped host RAM -> F32 + Q8_1, and compute `conf_i = sigmoid(conf_proj @ [h_i; w1] + b)`.
// Grid: 1, Block: 256 (8 warps = 8 Q8_1 blocks of 32 for rank=256).
__global__ void ds_markov_prep_q8_kernel(const float* __restrict__ h_i,
                                         const uint16_t* __restrict__ markov_w1,
                                         const int32_t* __restrict__ prev_tok_d,
                                         const float* __restrict__ conf_w, float conf_b,
                                         float* __restrict__ out_w1_f32,
                                         Q8_1Blk* __restrict__ out_w1_q8,
                                         float* __restrict__ out_conf) {
    const int tid = threadIdx.x;  // 0..255
    const int warp = tid >> 5, lane = tid & 31;
    const int prev = *prev_tok_d;
    const uint16_t* w1_row = markov_w1 + (size_t) prev * kRank;
    const float w1_val = __uint_as_float(static_cast<uint32_t>(w1_row[tid]) << 16);
    out_w1_f32[tid] = w1_val;
    ds_warp_store_q8_1(w1_val, out_w1_q8 + warp, lane);

    if (conf_w != nullptr && out_conf != nullptr) {
        float acc = w1_val * conf_w[kNE + tid];
        for (int j = tid; j < kNE; j += 256) acc += h_i[j] * conf_w[j];
        acc = ds_warp_sum(acc);
        __shared__ float sh_red[8];
        if (lane == 0) sh_red[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float t = lane < 8 ? sh_red[lane] : 0.0f;
            t = ds_warp_sum(t);
            if (lane == 0) *out_conf = 1.0f / (1.0f + expf(-(t + conf_b)));
        }
    }
}

// Fused per-draft screen: `score[v] = base_approx[i][v] + dot(markov_w2[v], w1_prev) + w2_bias[v]`.
// 4 vocab rows per warp (8 lanes/row -> 100% lane utilization for rank=256 = 4 NVFP4 blocks = 8 x 32-elem chunks!).
// Grid: kScreenChunks (128), Block: 256 (8 warps = 32 sub-rows/block -> emits block top-1 to `cand_ids[bid]`).
__global__ void ds_markov_screen_nvfp4_kernel(const __half* __restrict__ base_i,
                                              const NvFp4Blk* __restrict__ w2, float w2_scale,
                                              const float* __restrict__ w2_bias,
                                              const Q8_1Blk* __restrict__ w1_q8,
                                              int32_t* __restrict__ cand_ids, int n_vocab) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int sub_row = lane >> 3;   // 0..3 (4 vocab rows per warp)
    const int sub_lane = lane & 7;   // 0..7 (8 x 32-elem chunks = 256)
    const int kbx = sub_lane >> 1;   // 0..3 (NvFp4Blk index)
    const int iqs = 4 * (sub_lane & 1);

    constexpr int kW1Words = (kRank / 32) * 9;  // 8 * 9 = 72 uint32s (288 B)
    __shared__ uint32_t sh_w1_raw[kW1Words];
    const uint32_t* src = (const uint32_t*) w1_q8;
    if (tid < kW1Words) sh_w1_raw[tid] = src[tid];
    __syncthreads();
    const Q8_1Blk* sh_w1 = (const Q8_1Blk*) sh_w1_raw;

    float best_val = -1e30f;
    int best_id = 0;

    for (int base_row = bid + warp * 4 * kScreenChunks; base_row < n_vocab; base_row += kScreenChunks * 32) {
        const int row = base_row + sub_row * kScreenChunks;
        float part = 0.0f;
        if (row < n_vocab) {
            const NvFp4Blk* wr = w2 + (size_t) row * 4;
            const Q8_1Blk* bq0 = sh_w1 + kbx * 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
                const int2 v0 = ds_kv_expand(*(const int*) (wr[kbx].qs + 4 * iqs0));
                const int2 v1 = ds_kv_expand(*(const int*) (wr[kbx].qs + 4 * iqs1));
                const float sc = ds_ue4m3_half(wr[kbx].d[is]);
                const Q8_1Blk* bq8 = bq0 + (is >> 1);
                const int i8 = (is & 1) << 2;
                int sumi = MCPM5_DS_DP4A(v0.x, *(const int*) (bq8->qs + 4 * (i8 + 0)), 0);
                sumi = MCPM5_DS_DP4A(v0.y, *(const int*) (bq8->qs + 4 * (i8 + 2)), sumi);
                sumi = MCPM5_DS_DP4A(v1.x, *(const int*) (bq8->qs + 4 * (i8 + 1)), sumi);
                sumi = MCPM5_DS_DP4A(v1.y, *(const int*) (bq8->qs + 4 * (i8 + 3)), sumi);
                part += sc * __low2float(*reinterpret_cast<const half2*>(&bq8->d)) * (float) sumi;
            }
        }
        // Convergent 8-lane reduction within each sub_row group
        part += __shfl_xor_sync(0xFFFFFFFFu, part, 4);
        part += __shfl_xor_sync(0xFFFFFFFFu, part, 2);
        part += __shfl_xor_sync(0xFFFFFFFFu, part, 1);

        if (sub_lane == 0 && row < n_vocab) {
            const float score = __half2float(base_i[row]) + part * w2_scale + (w2_bias ? w2_bias[row] : 0.0f);
            if (score > best_val) {
                best_val = score;
                best_id = row;
            }
        }
    }

    __shared__ float sh_bv[32];
    __shared__ int32_t sh_bi[32];
    if (sub_lane == 0) {
        sh_bv[warp * 4 + sub_row] = best_val;
        sh_bi[warp * 4 + sub_row] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        float v = sh_bv[lane];
        int id = sh_bi[lane];
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const int oid = __shfl_xor_sync(0xFFFFFFFFu, id, off);
            if (ov > v) { v = ov; id = oid; }
        }
        if (lane == 0) cand_ids[bid] = id;
    }
}

// Optional exact full-vocab screen (`SLENDER_MCPM5_DSPARK_EXACT_HEAD=1`) for debugging/parity checks:
// evaluates exact Q8_0 `output.weight` + exact NVFP4 `markov_w2` over all `n_vocab`, emits 128 exact chunk winners.
// Grid: kScreenChunks (128), Block: 256 (8 warps).
__global__ void ds_exact_screen_q8_markov_kernel(const uint8_t* __restrict__ head_q8,
                                                 const float* __restrict__ h_i,
                                                 const NvFp4Blk* __restrict__ w2, float w2_scale,
                                                 const float* __restrict__ w2_bias,
                                                 const float* __restrict__ w1_f32,
                                                 int32_t* __restrict__ cand_ids, int n_vocab) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int sub = lane >> 3, j = lane & 7;

    __shared__ float sh_h[kNE];
    __shared__ float sh_w1[kRank];
    for (int k = tid; k < kNE; k += 256) sh_h[k] = h_i[k];
    sh_w1[tid] = w1_f32[tid];
    __syncthreads();

    float best_val = -1e30f;
    int best_id = 0;

    for (int row = bid + warp * kScreenChunks; row < n_vocab; row += kScreenChunks * 8) {
        const Q8_0Blk* wr = (const Q8_0Blk*) (head_q8 + (size_t) row * (kNE / 32) * sizeof(Q8_0Blk));
        float sum = 0.0f;
        for (int b = lane; b < kNE / 32; b += 32) {
            const float d = __half2float(wr[b].d);
            float bdot = 0.0f;
#pragma unroll
            for (int u = 0; u < 32; ++u) bdot += (float) wr[b].qs[u] * sh_h[b * 32 + u];
            sum += d * bdot;
        }
        const NvFp4Blk* mr = w2 + (size_t) row * 4;
        float mdot = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float sc = ds_ue4m3_half(mr[b].d[sub]);
            const uint8_t cb = mr[b].qs[sub * 8 + j];
            mdot += sc * ((float) kDsFp4Tab[cb & 0x0Fu] * sh_w1[b * 64 + sub * 16 + j] +
                          (float) kDsFp4Tab[cb >> 4] * sh_w1[b * 64 + sub * 16 + 8 + j]);
        }
        const float tot = ds_warp_sum(sum) + ds_warp_sum(mdot) * w2_scale + (w2_bias ? w2_bias[row] : 0.0f);
        if (lane == 0 && tot > best_val) {
            best_val = tot;
            best_id = row;
        }
    }

    __shared__ float sh_bv[8];
    __shared__ int32_t sh_bi[8];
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

// Exact Q8_0 `output.weight` + exact NVFP4 `markov_w2` rescore of top-128 candidates (zero activation quant error!).
// Grid: 1, Block: 256 (8 warps, 16 candidates/warp).
__global__ void ds_rescore_q8_markov_kernel(const uint8_t* __restrict__ head_q8,
                                            const float* __restrict__ h_i,
                                            const NvFp4Blk* __restrict__ w2, float w2_scale,
                                            const float* __restrict__ w2_bias,
                                            const float* __restrict__ w1_f32,
                                            const int32_t* __restrict__ cand_ids,
                                            float softcap, bool write_softmax_conf,
                                            int32_t* __restrict__ out_tok,
                                            float* __restrict__ out_conf) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub = lane >> 3, j = lane & 7;

    __shared__ float sh_h[kNE];
    __shared__ float sh_w1[kRank];
    __shared__ float sh_logits[kScreenTopK];
    __shared__ int32_t sh_ids[kScreenTopK];

    for (int k = tid; k < kNE; k += 256) sh_h[k] = h_i[k];
    sh_w1[tid] = w1_f32[tid];
    __syncthreads();

    for (int ci = warp; ci < kScreenTopK; ci += 8) {
        const int id = cand_ids[ci];
        if (lane == 0) sh_ids[ci] = id;
        const Q8_0Blk* wr = (const Q8_0Blk*) (head_q8 + (size_t) id * (kNE / 32) * sizeof(Q8_0Blk));
        float sum = 0.0f;
        for (int b = lane; b < kNE / 32; b += 32) {
            const float d = __half2float(wr[b].d);
            float bdot = 0.0f;
#pragma unroll
            for (int u = 0; u < 32; ++u) bdot += (float) wr[b].qs[u] * sh_h[b * 32 + u];
            sum += d * bdot;
        }
        const NvFp4Blk* mr = w2 + (size_t) id * 4;
        float mdot = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float sc = ds_ue4m3_half(mr[b].d[sub]);
            const uint8_t cb = mr[b].qs[sub * 8 + j];
            mdot += sc * ((float) kDsFp4Tab[cb & 0x0Fu] * sh_w1[b * 64 + sub * 16 + j] +
                          (float) kDsFp4Tab[cb >> 4] * sh_w1[b * 64 + sub * 16 + 8 + j]);
        }
        float tot = ds_warp_sum(sum) + ds_warp_sum(mdot) * w2_scale + (w2_bias ? w2_bias[id] : 0.0f);
        if (softcap > 0.0f) tot = softcap * tanhf(tot / softcap);
        if (lane == 0) sh_logits[ci] = tot;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = sh_logits[0];
        int bi = sh_ids[0];
        for (int i = 1; i < kScreenTopK; ++i) {
            if (sh_logits[i] > mx) { mx = sh_logits[i]; bi = sh_ids[i]; }
        }
        *out_tok = bi;
        if (write_softmax_conf && out_conf != nullptr) {
            float z = 0.0f;
            for (int i = 0; i < kScreenTopK; ++i) z += expf(sh_logits[i] - mx);
            *out_conf = 1.0f / fmaxf(z, 1.0f);
        }
    }
}

// Fused per-draft screen over FP32 base logits (used by exact-head debug path for non-Q8_0 output.weight).
__global__ void ds_markov_screen_nvfp4_f32base_kernel(const float* __restrict__ base_i,
                                                      const NvFp4Blk* __restrict__ w2, float w2_scale,
                                                      const float* __restrict__ w2_bias,
                                                      const Q8_1Blk* __restrict__ w1_q8,
                                                      int32_t* __restrict__ cand_ids, int n_vocab) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int sub_row = lane >> 3;
    const int sub_lane = lane & 7;
    const int kbx = sub_lane >> 1;
    const int iqs = 4 * (sub_lane & 1);

    constexpr int kW1Words = (kRank / 32) * 9;
    __shared__ uint32_t sh_w1_raw[kW1Words];
    const uint32_t* src = (const uint32_t*) w1_q8;
    if (tid < kW1Words) sh_w1_raw[tid] = src[tid];
    __syncthreads();
    const Q8_1Blk* sh_w1 = (const Q8_1Blk*) sh_w1_raw;

    float best_val = -1e30f;
    int best_id = 0;

    for (int base_row = bid + warp * 4 * kScreenChunks; base_row < n_vocab; base_row += kScreenChunks * 32) {
        const int row = base_row + sub_row * kScreenChunks;
        float part = 0.0f;
        if (row < n_vocab) {
            const NvFp4Blk* wr = w2 + (size_t) row * 4;
            const Q8_1Blk* bq0 = sh_w1 + kbx * 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
                const int2 v0 = ds_kv_expand(*(const int*) (wr[kbx].qs + 4 * iqs0));
                const int2 v1 = ds_kv_expand(*(const int*) (wr[kbx].qs + 4 * iqs1));
                const float sc = ds_ue4m3_half(wr[kbx].d[is]);
                const Q8_1Blk* bq8 = bq0 + (is >> 1);
                const int i8 = (is & 1) << 2;
                int sumi = MCPM5_DS_DP4A(v0.x, *(const int*) (bq8->qs + 4 * (i8 + 0)), 0);
                sumi = MCPM5_DS_DP4A(v0.y, *(const int*) (bq8->qs + 4 * (i8 + 2)), sumi);
                sumi = MCPM5_DS_DP4A(v1.x, *(const int*) (bq8->qs + 4 * (i8 + 1)), sumi);
                sumi = MCPM5_DS_DP4A(v1.y, *(const int*) (bq8->qs + 4 * (i8 + 3)), sumi);
                part += sc * __low2float(*reinterpret_cast<const half2*>(&bq8->d)) * (float) sumi;
            }
        }
        part += __shfl_xor_sync(0xFFFFFFFFu, part, 4);
        part += __shfl_xor_sync(0xFFFFFFFFu, part, 2);
        part += __shfl_xor_sync(0xFFFFFFFFu, part, 1);
        if (sub_lane == 0 && row < n_vocab) {
            const float score = base_i[row] + part * w2_scale + (w2_bias ? w2_bias[row] : 0.0f);
            if (score > best_val) { best_val = score; best_id = row; }
        }
    }

    __shared__ float sh_bv[32];
    __shared__ int32_t sh_bi[32];
    if (sub_lane == 0) {
        sh_bv[warp * 4 + sub_row] = best_val;
        sh_bi[warp * 4 + sub_row] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        float v = sh_bv[lane];
        int id = sh_bi[lane];
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const int oid = __shfl_xor_sync(0xFFFFFFFFu, id, off);
            if (ov > v) { v = ov; id = oid; }
        }
        if (lane == 0) cand_ids[bid] = id;
    }
}

// Exact FP32-dequantized `output.weight` rows + exact NVFP4 `markov_w2` rescore of top-128 candidates.
// Grid: 1, Block: 256 (8 warps, 16 candidates/warp).
__global__ void ds_rescore_f32_markov_kernel(const float* __restrict__ cand_rows_f32,
                                             const float* __restrict__ h_i,
                                             const NvFp4Blk* __restrict__ w2, float w2_scale,
                                             const float* __restrict__ w2_bias,
                                             const float* __restrict__ w1_f32,
                                             const int32_t* __restrict__ cand_ids,
                                             float softcap, bool write_softmax_conf,
                                             int32_t* __restrict__ out_tok,
                                             float* __restrict__ out_conf) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sub = lane >> 3, j = lane & 7;

    __shared__ float sh_h[kNE];
    __shared__ float sh_w1[kRank];
    __shared__ float sh_logits[kScreenTopK];
    __shared__ int32_t sh_ids[kScreenTopK];

    for (int k = tid; k < kNE; k += 256) sh_h[k] = h_i[k];
    sh_w1[tid] = w1_f32[tid];
    __syncthreads();

    for (int ci = warp; ci < kScreenTopK; ci += 8) {
        const int id = cand_ids[ci];
        if (lane == 0) sh_ids[ci] = id;
        const float* wr = cand_rows_f32 + (size_t) ci * kNE;
        float sum = 0.0f;
        for (int k = lane; k < kNE; k += 32) sum = fmaf(wr[k], sh_h[k], sum);
        const NvFp4Blk* mr = w2 + (size_t) id * 4;
        float mdot = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float sc = ds_ue4m3_half(mr[b].d[sub]);
            const uint8_t cb = mr[b].qs[sub * 8 + j];
            mdot += sc * ((float) kDsFp4Tab[cb & 0x0Fu] * sh_w1[b * 64 + sub * 16 + j] +
                          (float) kDsFp4Tab[cb >> 4] * sh_w1[b * 64 + sub * 16 + 8 + j]);
        }
        float tot = ds_warp_sum(sum) + ds_warp_sum(mdot) * w2_scale + (w2_bias ? w2_bias[id] : 0.0f);
        if (softcap > 0.0f) tot = softcap * tanhf(tot / softcap);
        if (lane == 0) sh_logits[ci] = tot;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = sh_logits[0];
        int bi = sh_ids[0];
        for (int i = 1; i < kScreenTopK; ++i) {
            if (sh_logits[i] > mx) { mx = sh_logits[i]; bi = sh_ids[i]; }
        }
        *out_tok = bi;
        if (write_softmax_conf && out_conf != nullptr) {
            float z = 0.0f;
            for (int i = 0; i < kScreenTopK; ++i) z += expf(sh_logits[i] - mx);
            *out_conf = 1.0f / fmaxf(z, 1.0f);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Self-contained CPU conversion & NVFP4 quantization helpers (zero cross-model dependency!)
// ---------------------------------------------------------------------------------------------------------------
const float* ue4m3_lut() {
    static const struct Lut {
        float v[256];
        Lut() {
            for (unsigned x = 0; x < 256; ++x) {
                if (x == 0 || x == 0x7F || x == 0x80 || x == 0xFF) {
                    v[x] = 0.0f;
                } else {
                    const unsigned e = (x >> 3) & 0xFu, m = x & 0x7u;
                    const float raw = (e == 0) ? (float) m * 1.953125e-3f
                                               : (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, (int) e - 7);
                    v[x] = (x & 0x80u) ? -raw * 0.5f : raw * 0.5f;
                }
            }
        }
    } lut;
    return lut.v;
}

float ue4m3_half_cpu(unsigned x) { return ue4m3_lut()[x & 0xFFu]; }

uint8_t ue4m3_from_float(float v) {
    if (!(v > 0.0f)) return 0;
    const float* lut = ue4m3_lut();
    if (v <= lut[1]) return 1;
    if (v >= lut[0x7E]) return 0x7E;
    unsigned lo = 1, hi = 0x7E;
    while (lo + 1 < hi) {
        const unsigned mid = (lo + hi) >> 1;
        if (lut[mid] <= v) lo = mid;
        else hi = mid;
    }
    return (v - lut[lo]) <= (lut[hi] - v) ? (uint8_t) lo : (uint8_t) hi;
}

uint8_t e2m1_nearest(float v) {
    const float a = std::fabs(v);
    uint8_t c;
    if (a <= 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a <= 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a <= 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a <= 5.0f) c = 6;
    else c = 7;
    return v < 0.0f ? (uint8_t) (c | 8u) : c;
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m != 0) {
            float f = std::ldexp((float) m, -24);
            return s ? -f : f;
        }
        u = s;
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    // Round-to-nearest-even
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

inline float read_scalar_f32(const uint8_t* raw, uint32_t type, size_t idx) {
    if (type == 30) {
        uint16_t b;
        std::memcpy(&b, raw + idx * 2, 2);
        return bf16_to_f32(b);
    }
    if (type == 0) {
        float f;
        std::memcpy(&f, raw + idx * 4, 4);
        return f;
    }
    if (type == 1) {
        uint16_t h;
        std::memcpy(&h, raw + idx * 2, 2);
        return fp16_to_f32(h);
    }
    return 0.0f;
}

bool supported_float_type(uint32_t type) {
    return type == 0 || type == 1 || type == 30;
}

float* upload_tensor_as_f32(const uint8_t* raw, uint32_t type, size_t n, size_t& vram_acc) {
    std::vector<float> tmp(n);
    for (size_t i = 0; i < n; ++i) tmp[i] = read_scalar_f32(raw, type, i);
    float* d = nullptr;
    CK(cudaMalloc((void**) &d, n * sizeof(float)));
    CK(cudaMemcpy(d, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    vram_acc += n * sizeof(float);
    return d;
}

NvFp4Mat upload_tensor_as_nvfp4(const uint8_t* raw, uint32_t type, int n_out, int n_in, size_t& vram_acc) {
    const size_t total = (size_t) n_out * (size_t) n_in;
    const unsigned nthr = (std::min)(16u, (std::max)(1u, std::thread::hardware_concurrency()));

    // Pass 1: parallel per-matrix amax
    std::vector<float> amax_t(nthr, 0.0f);
    {
        std::vector<std::thread> threads;
        threads.reserve(nthr);
        for (unsigned t = 0; t < nthr; ++t) {
            const size_t i0 = total * t / nthr;
            const size_t i1 = total * (t + 1) / nthr;
            threads.emplace_back([&, t, i0, i1]() {
                float mx = 0.0f;
                if (type == 30) {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
                    for (size_t i = i0; i < i1; ++i) {
                        const float v = std::fabs(bf16_to_f32(p[i]));
                        if (v > mx) mx = v;
                    }
                } else if (type == 0) {
                    const float* p = reinterpret_cast<const float*>(raw);
                    for (size_t i = i0; i < i1; ++i) {
                        const float v = std::fabs(p[i]);
                        if (v > mx) mx = v;
                    }
                } else {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
                    for (size_t i = i0; i < i1; ++i) {
                        const float v = std::fabs(fp16_to_f32(p[i]));
                        if (v > mx) mx = v;
                    }
                }
                amax_t[t] = mx;
            });
        }
        for (auto& th : threads) th.join();
    }
    float amax = 0.0f;
    for (float v : amax_t) if (v > amax) amax = v;
    const float gs = amax > 0.0f ? (amax / (6.0f * 448.0f)) : 1.0f;
    const float inv_gs = amax > 0.0f ? (1.0f / gs) : 0.0f;

    const int nb64 = n_in / 64;
    const size_t rb = (size_t) nb64 * 36;
    std::vector<uint8_t> packed((size_t) n_out * rb);

    // Pass 2: parallel row-wise NVFP4 packing
    {
        std::vector<std::thread> threads;
        threads.reserve(nthr);
        for (unsigned t = 0; t < nthr; ++t) {
            const int r0 = (int) ((size_t) n_out * t / nthr);
            const int r1 = (int) ((size_t) n_out * (t + 1) / nthr);
            threads.emplace_back([&, r0, r1]() {
                float row_f[16];
                for (int r = r0; r < r1; ++r) {
                    const size_t row_off = (size_t) r * (size_t) n_in;
                    uint8_t* dr = packed.data() + (size_t) r * rb;
                    for (int b = 0; b < nb64; ++b) {
                        uint8_t* blk = dr + (size_t) b * 36;
                        uint8_t* d4 = blk;
                        uint8_t* qs = blk + 4;
                        for (int sub = 0; sub < 4; ++sub) {
                            float smax = 0.0f;
                            const size_t base = row_off + (size_t) (b * 64 + sub * 16);
                            for (int i = 0; i < 16; ++i) {
                                const float v = read_scalar_f32(raw, type, base + i);
                                row_f[i] = v;
                                const float av = std::fabs(v);
                                if (av > smax) smax = av;
                            }
                            const float d_eng = smax * inv_gs * (1.0f / 12.0f);
                            const uint8_t dc = d_eng > 0.0f ? ue4m3_from_float(d_eng) : 0;
                            d4[sub] = dc;
                            const float eff = 2.0f * ue4m3_half_cpu(dc) * gs;
                            const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
                            for (int k = 0; k < 4; ++k) {
                                const uint8_t c0  = e2m1_nearest(row_f[k + 0] * inv);
                                const uint8_t c8  = e2m1_nearest(row_f[k + 8] * inv);
                                const uint8_t c4  = e2m1_nearest(row_f[k + 4] * inv);
                                const uint8_t c12 = e2m1_nearest(row_f[k + 12] * inv);
                                qs[sub * 8 + k]     = (uint8_t) (c0 | (c8 << 4));
                                qs[sub * 8 + 4 + k] = (uint8_t) (c4 | (c12 << 4));
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }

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

}  // namespace

struct Mcpm5Dspark::Impl {
    int vocab = 0;
    int cap = 0;
    float eps = 1e-6f;
    float rope_theta = 5000000.0f;
    float embd_scale = 0.0f;
    float kq_scale = 0.08838834764831844f;  // 1 / sqrt(128)
    float val_scale = 0.0f;
    float softcap = 0.0f;

    // Global DFlash / DSpark weights
    NvFp4Mat fc;                       // [2048, 10240] NVFP4 (11.25 MiB)
    float* d_enc_norm = nullptr;       // [2048] F32
    float* d_out_norm = nullptr;       // [2048] F32

    // Markov & Confidence head
    uint16_t* h_markov_w1 = nullptr;   // pinned mapped host [vocab, 256] BF16 (63.75 MiB host, 0 MiB VRAM)
    uint16_t* d_markov_w1 = nullptr;   // UVA device pointer to h_markov_w1
    NvFp4Mat markov_w2;                // [vocab, 256] NVFP4 (17.93 MiB VRAM)
    float* d_markov_w2_b = nullptr;    // optional [vocab] F32
    float* d_conf_w = nullptr;         // optional [2304] F32
    float conf_b = 0.0f;

    // 2-bit `head_proxy` built from target Q8_0 `output.weight` (~67.73 MiB VRAM)
    __half* d_head_proxy_d2 = nullptr;     // [vocab][16]
    uint2* d_head_proxy_codes = nullptr;   // [vocab][64]

    // 5 DFlash full-attention layers
    struct Layer {
        float* attn_norm = nullptr;  // [2048]
        float* ffn_norm = nullptr;   // [2048]
        float* q_norm = nullptr;     // [128]
        float* k_norm = nullptr;     // [128]
        NvFp4Mat q, k, v, o, gate, up, down;
        int8_t* ck = nullptr;        // [cap][2 * 128]
        __half* cks = nullptr;       // [cap][2]
        int8_t* cv = nullptr;        // [cap][2 * 128]
        __half* cvs = nullptr;       // [cap][2]
    };
    Layer layers[kLayers];

    // Runtime scratch buffers
    Q8_1Blk* d_fc_xq = nullptr;        // [kMaxBlock][kEncIn / 32]
    float* d_enc_f32 = nullptr;        // [kMaxBlock][kNE]
    float* d_x = nullptr;              // [kMaxBlock][kNE]
    float* d_h = nullptr;              // [kMaxDrafts][kNE]
    Q8_1Blk* d_h_q8 = nullptr;         // [kMaxDrafts][kNE / 32]
    float* d_q = nullptr;              // [kMaxBlock][kNQ]
    float* d_k = nullptr;              // [kMaxBlock][kNKV]
    float* d_v = nullptr;              // [kMaxBlock][kNKV]
    float* d_attn = nullptr;           // [kMaxBlock][kNQ]
    float* d_g = nullptr;              // [kMaxBlock][kNFF]
    float* d_u = nullptr;              // [kMaxBlock][kNFF]
    Q8_1Blk* d_xq = nullptr;           // [kMaxBlock][kNFF / 32]
    float* d_attn_partial = nullptr;   // [kDsSplits][kNH][kMaxBlock][kHD + 2]
    __half* d_base_approx = nullptr;   // [kMaxDrafts][vocab]
    float* d_w1_f32 = nullptr;         // [kRank]
    Q8_1Blk* d_w1_q8 = nullptr;        // [kRank / 32]
    int32_t* d_cands = nullptr;        // [kScreenTopK]
    int32_t* d_block_toks = nullptr;   // [kMaxBlock] (used for non-Q8_0 embed_rows_any)
    float* d_rescore_rows = nullptr;   // [kScreenTopK][kNE] (1.0 MiB, allocated only when target output != Q8_0)
    float* d_exact_base_f32 = nullptr; // [vocab] (lazy, only when SLENDER_MCPM5_DSPARK_EXACT_HEAD=1 and output != Q8_0)
    int32_t* d_pos0 = nullptr;         // [1]
    DraftOutPack* d_out_pack = nullptr;  // 64B device output pack (ids[8] + confs[8])
    DraftOutPack* h_out_pack = nullptr;  // 64B pinned host readback buffer

    // Per-n_drafts (1..7) CUDA Graphs
    cudaGraph_t draft_graphs[kMaxDrafts + 1] = {};
    cudaGraphExec_t draft_execs[kMaxDrafts + 1] = {};
    const void* graph_tok_embd[kMaxDrafts + 1] = {};
    const void* graph_output[kMaxDrafts + 1] = {};
    uint32_t graph_embd_type[kMaxDrafts + 1] = {};
    uint32_t graph_output_type[kMaxDrafts + 1] = {};
};

Mcpm5Dspark::Mcpm5Dspark() = default;
Mcpm5Dspark::~Mcpm5Dspark() { close(); }

bool Mcpm5Dspark::open(const std::string& gguf_path, const void* target_output, int vocab, int max_ctx,
                       std::string& err, uint32_t target_output_type, size_t target_output_row_bytes) {
    close();
    if (target_output == nullptr) {
        err = "Mcpm5Dspark: target_output is null";
        return false;
    }
    if (vocab <= 0) {
        err = "Mcpm5Dspark: invalid vocab size";
        return false;
    }
    if (target_output_row_bytes == 0 && target_output_type == 8) {
        target_output_row_bytes = q8_0_row_bytes(kNE);
    }

    std::unique_ptr<slender::GgufModel> model;
    try {
        model = std::make_unique<slender::GgufModel>(slender::GgufModel::open(gguf_path));
    } catch (const std::exception& e) {
        err = std::string("Mcpm5Dspark: cannot open GGUF '") + gguf_path + "': " + e.what();
        return false;
    }

    const slender::GgufFile& meta = model->meta();
    const slender::MetaValue* arch = meta.get("general.architecture");
    if (!arch || arch->s != "dflash") {
        err = "Mcpm5Dspark: expected general.architecture == 'dflash', got '" + (arch ? arch->s : "<missing>") + "'";
        return false;
    }

    auto check_u = [&](const char* key, uint64_t expected) -> bool {
        const slender::MetaValue* v = meta.get(key);
        if (v && v->is_num() && v->u != expected) {
            err = std::string("Mcpm5Dspark: ") + key + " mismatch (got " + std::to_string(v->u) +
                  ", expected " + std::to_string(expected) + ")";
            return false;
        }
        return true;
    };
    if (!check_u("dflash.block_count", kLayers) ||
        !check_u("dflash.embedding_length", kNE) ||
        !check_u("dflash.attention.head_count", kNH) ||
        !check_u("dflash.attention.head_count_kv", kNKVH) ||
        !check_u("dflash.attention.key_length", kHD) ||
        !check_u("dflash.feed_forward_length", kNFF)) {
        return false;
    }

    // Parse target_layers (GGUF stores 1-based / llama.cpp layer-input IDs [2, 8, 14, 20, 26] -> 0-based outputs [1, 7, 13, 19, 25]).
    tap_layers_[0] = 1; tap_layers_[1] = 7; tap_layers_[2] = 13; tap_layers_[3] = 19; tap_layers_[4] = 25;
    if (const slender::MetaValue* tl = meta.get("dflash.target_layers")) {
        if (tl->type != slender::MetaType::ARRAY || tl->count != kNumTaps || tl->items.size() < kNumTaps) {
            err = "Mcpm5Dspark: dflash.target_layers must have 5 entries";
            return false;
        }
        for (int k = 0; k < kNumTaps; ++k) {
            const int raw_id = (int) tl->items[k].u;
            if (raw_id < 1) {
                err = "Mcpm5Dspark: invalid dflash.target_layers entry " + std::to_string(raw_id);
                return false;
            }
            tap_layers_[k] = raw_id - 1;
        }
    }

    block_size_ = kMaxDrafts;
    if (const slender::MetaValue* bs = meta.get("dflash.block_size")) {
        if (bs->is_num() && bs->u > 0 && bs->u <= kMaxBlock) block_size_ = (int) bs->u;
    }

    // Match llama.cpp/src/models/dspark.cpp:258: default true when absent.
    sample_from_anchor_ = true;
    if (const slender::MetaValue* sfa = meta.get("dflash.sample_from_anchor")) {
        if (sfa->type == slender::MetaType::BOOL) sample_from_anchor_ = (sfa->u != 0);
        else if (sfa->type == slender::MetaType::STRING) sample_from_anchor_ = (sfa->s == "true");
        else if (sfa->is_num()) sample_from_anchor_ = (sfa->u != 0);
    }

    mask_token_id_ = 5;
    if (const slender::MetaValue* mt = meta.get("tokenizer.ggml.mask_token_id")) {
        if (mt->is_num()) mask_token_id_ = (int) mt->u;
    } else if (const slender::MetaValue* mt2 = meta.get("dflash.mask_token_id")) {
        if (mt2->is_num()) mask_token_id_ = (int) mt2->u;
    }

    impl_ = new Impl();
    impl_->vocab = vocab;
    impl_->cap = (std::min)((std::max)(max_ctx, 2048), 65536) + 16;
    if (const slender::MetaValue* v = meta.get("dflash.attention.layer_norm_rms_epsilon")) {
        if (v->is_num() && v->num() > 0.0) impl_->eps = (float) v->num();
    }
    if (const slender::MetaValue* v = meta.get("dflash.rope.freq_base")) {
        if (v->is_num() && v->num() > 0.0) impl_->rope_theta = (float) v->num();
    }
    if (const slender::MetaValue* v = meta.get("dflash.embedding_scale")) {
        if (v->is_num() && v->num() > 0.0) impl_->embd_scale = (float) v->num();
    }
    if (const slender::MetaValue* v = meta.get("dflash.attention.scale")) {
        if (v->is_num() && v->num() > 0.0) impl_->kq_scale = (float) v->num();
    }
    if (const slender::MetaValue* v = meta.get("dflash.attention.value_scale")) {
        if (v->is_num() && v->num() > 0.0) impl_->val_scale = (float) v->num();
    }
    if (const slender::MetaValue* v = meta.get("dflash.final_logit_softcapping")) {
        if (v->is_num() && v->num() > 0.0) impl_->softcap = (float) v->num();
    }

    vram_bytes_ = 0;
    host_bytes_ = 0;

    struct FoundTensor {
        const slender::TensorInfo* info = nullptr;
        const uint8_t* data = nullptr;
    };
    auto find_tensor = [&](const std::string& name, bool required) -> FoundTensor {
        size_t shard = 0;
        const slender::TensorInfo* ti = model->find(name, &shard);
        if (!ti) {
            if (required) err = "Mcpm5Dspark: missing tensor '" + name + "'";
            return {};
        }
        if (!model->in_bounds(*ti, shard)) {
            err = "Mcpm5Dspark: tensor '" + name + "' out of bounds in GGUF";
            return {};
        }
        if (!supported_float_type(ti->type)) {
            err = "Mcpm5Dspark: unsupported type " + std::string(ti->type_name()) + " for tensor '" + name + "'";
            return {};
        }
        return {ti, model->shard(shard).tensor_data(*ti)};
    };
    auto check_1d = [&](const FoundTensor& ft, uint64_t n) -> bool {
        if (!ft.info) return false;
        if (ft.info->elements() != n) {
            err = "Mcpm5Dspark: tensor '" + ft.info->name + "' expected " + std::to_string(n) +
                  " elements, got " + std::to_string(ft.info->elements());
            return false;
        }
        return true;
    };
    auto check_2d = [&](const FoundTensor& ft, uint64_t n_in, uint64_t n_out) -> bool {
        if (!ft.info) return false;
        if (ft.info->shape.size() != 2 || ft.info->shape[0] != n_in || ft.info->shape[1] != n_out) {
            err = "Mcpm5Dspark: tensor '" + ft.info->name + "' shape mismatch (expected [" +
                  std::to_string(n_in) + ", " + std::to_string(n_out) + "])";
            return false;
        }
        return true;
    };

    // 1. Global tensors: fc.weight, enc.output_norm.weight, output_norm.weight
    const FoundTensor t_fc = find_tensor("fc.weight", true);
    const FoundTensor t_en = find_tensor("enc.output_norm.weight", true);
    const FoundTensor t_on = find_tensor("output_norm.weight", true);
    if (!check_2d(t_fc, kEncIn, kNE) || !check_1d(t_en, kNE) || !check_1d(t_on, kNE)) {
        close();
        return false;
    }
    impl_->fc = upload_tensor_as_nvfp4(t_fc.data, t_fc.info->type, kNE, kEncIn, vram_bytes_);
    impl_->d_enc_norm = upload_tensor_as_f32(t_en.data, t_en.info->type, kNE, vram_bytes_);
    impl_->d_out_norm = upload_tensor_as_f32(t_on.data, t_on.info->type, kNE, vram_bytes_);

    // 2. Markov & Confidence head tensors
    const FoundTensor t_w1 = find_tensor("markov_w1.weight", true);
    const FoundTensor t_w2 = find_tensor("markov_w2.weight", true);
    if (!check_2d(t_w1, kRank, (uint64_t) vocab) || !check_2d(t_w2, kRank, (uint64_t) vocab)) {
        close();
        return false;
    }
    // Keep markov_w1 in pinned mapped host RAM as BF16 (0 MiB VRAM, 63.75 MiB host!)
    {
        const size_t w1_elems = (size_t) vocab * kRank;
        const size_t w1_bytes = w1_elems * sizeof(uint16_t);
        (void) cudaSetDeviceFlags(cudaDeviceMapHost);
        CK(cudaHostAlloc((void**) &impl_->h_markov_w1, w1_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        if (t_w1.info->type == 30) {
            std::memcpy(impl_->h_markov_w1, t_w1.data, w1_bytes);
        } else {
            for (size_t i = 0; i < w1_elems; ++i) {
                impl_->h_markov_w1[i] = f32_to_bf16(read_scalar_f32(t_w1.data, t_w1.info->type, i));
            }
        }
        CK(cudaHostGetDevicePointer((void**) &impl_->d_markov_w1, impl_->h_markov_w1, 0));
        host_bytes_ += w1_bytes;
    }
    // Quantize markov_w2 on load to NVFP4 (~17.93 MiB VRAM)
    impl_->markov_w2 = upload_tensor_as_nvfp4(t_w2.data, t_w2.info->type, vocab, kRank, vram_bytes_);

    const FoundTensor t_w2b = find_tensor("markov_w2.bias", false);
    if (t_w2b.info) {
        if (!check_1d(t_w2b, (uint64_t) vocab)) { close(); return false; }
        impl_->d_markov_w2_b = upload_tensor_as_f32(t_w2b.data, t_w2b.info->type, (size_t) vocab, vram_bytes_);
    }

    const FoundTensor t_cw = find_tensor("conf_proj.weight", false);
    if (t_cw.info) {
        if (!check_1d(t_cw, kConfIn)) { close(); return false; }
        impl_->d_conf_w = upload_tensor_as_f32(t_cw.data, t_cw.info->type, kConfIn, vram_bytes_);
    }
    const FoundTensor t_cb = find_tensor("conf_proj.bias", false);
    if (t_cb.info) {
        if (!check_1d(t_cb, 1)) { close(); return false; }
        impl_->conf_b = read_scalar_f32(t_cb.data, t_cb.info->type, 0);
    }

    // 3. 5 DFlash layers (`blk.0..4`)
    for (int l = 0; l < kLayers; ++l) {
        Impl::Layer& L = impl_->layers[l];
        const std::string pre = "blk." + std::to_string(l) + ".";
        const FoundTensor t_an = find_tensor(pre + "attn_norm.weight", true);
        const FoundTensor t_fn = find_tensor(pre + "ffn_norm.weight", true);
        const FoundTensor t_qn = find_tensor(pre + "attn_q_norm.weight", true);
        const FoundTensor t_kn = find_tensor(pre + "attn_k_norm.weight", true);
        const FoundTensor t_q  = find_tensor(pre + "attn_q.weight", true);
        const FoundTensor t_k  = find_tensor(pre + "attn_k.weight", true);
        const FoundTensor t_v  = find_tensor(pre + "attn_v.weight", true);
        const FoundTensor t_o  = find_tensor(pre + "attn_output.weight", true);
        const FoundTensor t_gt = find_tensor(pre + "ffn_gate.weight", true);
        const FoundTensor t_up = find_tensor(pre + "ffn_up.weight", true);
        const FoundTensor t_dw = find_tensor(pre + "ffn_down.weight", true);
        if (!check_1d(t_an, kNE) || !check_1d(t_fn, kNE) || !check_1d(t_qn, kHD) || !check_1d(t_kn, kHD) ||
            !check_2d(t_q, kNE, kNQ) || !check_2d(t_k, kNE, kNKV) || !check_2d(t_v, kNE, kNKV) ||
            !check_2d(t_o, kNQ, kNE) || !check_2d(t_gt, kNE, kNFF) || !check_2d(t_up, kNE, kNFF) ||
            !check_2d(t_dw, kNFF, kNE)) {
            close();
            return false;
        }

        L.attn_norm = upload_tensor_as_f32(t_an.data, t_an.info->type, kNE, vram_bytes_);
        L.ffn_norm  = upload_tensor_as_f32(t_fn.data, t_fn.info->type, kNE, vram_bytes_);
        L.q_norm    = upload_tensor_as_f32(t_qn.data, t_qn.info->type, kHD, vram_bytes_);
        L.k_norm    = upload_tensor_as_f32(t_kn.data, t_kn.info->type, kHD, vram_bytes_);

        L.q    = upload_tensor_as_nvfp4(t_q.data,  t_q.info->type,  kNQ,  kNE,  vram_bytes_);
        L.k    = upload_tensor_as_nvfp4(t_k.data,  t_k.info->type,  kNKV, kNE,  vram_bytes_);
        L.v    = upload_tensor_as_nvfp4(t_v.data,  t_v.info->type,  kNKV, kNE,  vram_bytes_);
        L.o    = upload_tensor_as_nvfp4(t_o.data,  t_o.info->type,  kNE,  kNQ,  vram_bytes_);
        L.gate = upload_tensor_as_nvfp4(t_gt.data, t_gt.info->type, kNFF, kNE,  vram_bytes_);
        L.up   = upload_tensor_as_nvfp4(t_up.data, t_up.info->type, kNFF, kNE,  vram_bytes_);
        L.down = upload_tensor_as_nvfp4(t_dw.data, t_dw.info->type, kNE,  kNFF, vram_bytes_);

        const size_t kv_q = (size_t) impl_->cap * kNKVH * kHD * sizeof(int8_t);
        const size_t kv_s = (size_t) impl_->cap * kNKVH * sizeof(__half);
        CK(cudaMalloc((void**) &L.ck, kv_q));
        CK(cudaMalloc((void**) &L.cks, kv_s));
        CK(cudaMalloc((void**) &L.cv, kv_q));
        CK(cudaMalloc((void**) &L.cvs, kv_s));
        vram_bytes_ += 2 * (kv_q + kv_s);
    }

    // 4. Build planar 8-byte aligned 2-bit `head_proxy` on GPU from target `output.weight` (~67.73 MiB VRAM)
    {
        const size_t db = (size_t) vocab * kProxyBlocks * sizeof(__half);
        const size_t cb = (size_t) vocab * kProxyRowU2 * sizeof(uint2);
        CK(cudaMalloc((void**) &impl_->d_head_proxy_d2, db));
        CK(cudaMalloc((void**) &impl_->d_head_proxy_codes, cb));
        vram_bytes_ += db + cb;
        if (target_output_type == 8) {
            ds_build_head_proxy_kernel<<<(unsigned) vocab, 256, 0, nullptr>>>(
                (const uint8_t*) target_output, impl_->d_head_proxy_d2, impl_->d_head_proxy_codes, vocab);
        } else {
            constexpr int kChunkRows = 1024;
            float* tmp_f32 = nullptr;
            CK(cudaMalloc((void**) &tmp_f32, (size_t) kChunkRows * kNE * sizeof(float)));
            const uint8_t* src_base = (const uint8_t*) target_output;
            for (int r0 = 0; r0 < vocab; r0 += kChunkRows) {
                const int nr = (vocab - r0 < kChunkRows) ? (vocab - r0) : kChunkRows;
                dequant_to_f32_any(target_output_type, src_base + (size_t) r0 * target_output_row_bytes,
                                   (int64_t) nr * kNE, tmp_f32, nullptr);
                ds_build_head_proxy_f32_kernel<<<(unsigned) nr, 256, 0, nullptr>>>(
                    tmp_f32, impl_->d_head_proxy_d2, impl_->d_head_proxy_codes, r0, nr);
            }
            CK(cudaStreamSynchronize(nullptr));
            cudaFree(tmp_f32);
        }
    }

    // 5. Runtime scratch buffers (~5.6 MiB total)
    auto alloc_f = [&](float*& p, size_t n) {
        CK(cudaMalloc((void**) &p, n * sizeof(float)));
        vram_bytes_ += n * sizeof(float);
    };
    alloc_f(impl_->d_enc_f32, (size_t) kMaxBlock * kNE);
    alloc_f(impl_->d_x, (size_t) kMaxBlock * kNE);
    alloc_f(impl_->d_h, (size_t) kMaxDrafts * kNE);
    alloc_f(impl_->d_q, (size_t) kMaxBlock * kNQ);
    alloc_f(impl_->d_k, (size_t) kMaxBlock * kNKV);
    alloc_f(impl_->d_v, (size_t) kMaxBlock * kNKV);
    alloc_f(impl_->d_attn, (size_t) kMaxBlock * kNQ);
    alloc_f(impl_->d_g, (size_t) kMaxBlock * kNFF);
    alloc_f(impl_->d_u, (size_t) kMaxBlock * kNFF);
    alloc_f(impl_->d_attn_partial, (size_t) kDsSplits * kNH * kMaxBlock * (kHD + 2));
    alloc_f(impl_->d_w1_f32, kRank);

    const size_t fc_xq_b = (size_t) kMaxBlock * (kEncIn / 32) * sizeof(Q8_1Blk);
    const size_t xq_b = (size_t) kMaxBlock * (kNFF / 32) * sizeof(Q8_1Blk);
    const size_t h_q8_b = (size_t) kMaxDrafts * (kNE / 32) * sizeof(Q8_1Blk);
    const size_t w1_q8_b = (size_t) (kRank / 32) * sizeof(Q8_1Blk);
    const size_t base_b = (size_t) kMaxDrafts * (size_t) vocab * sizeof(__half);

    CK(cudaMalloc((void**) &impl_->d_fc_xq, fc_xq_b));
    CK(cudaMalloc((void**) &impl_->d_xq, xq_b));
    CK(cudaMalloc((void**) &impl_->d_h_q8, h_q8_b));
    CK(cudaMalloc((void**) &impl_->d_w1_q8, w1_q8_b));
    CK(cudaMalloc((void**) &impl_->d_base_approx, base_b));
    CK(cudaMalloc((void**) &impl_->d_cands, sizeof(int32_t) * kScreenTopK));
    CK(cudaMalloc((void**) &impl_->d_block_toks, sizeof(int32_t) * kMaxBlock));
    CK(cudaMalloc((void**) &impl_->d_pos0, sizeof(int32_t)));
    CK(cudaMalloc((void**) &impl_->d_out_pack, sizeof(DraftOutPack)));
    CK(cudaHostAlloc((void**) &impl_->h_out_pack, sizeof(DraftOutPack), cudaHostAllocPortable));
    vram_bytes_ += fc_xq_b + xq_b + h_q8_b + w1_q8_b + base_b +
                   sizeof(int32_t) * (kScreenTopK + kMaxBlock + 1) + sizeof(DraftOutPack);
    if (target_output_type != 8) {
        const size_t rescore_b = (size_t) kScreenTopK * kNE * sizeof(float);
        CK(cudaMalloc((void**) &impl_->d_rescore_rows, rescore_b));
        vram_bytes_ += rescore_b;
    }
    host_bytes_ += sizeof(DraftOutPack);

    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(nullptr));
    ready_ = true;
    std::fprintf(stderr,
                 "mcpm5gpu: DSpark drafter loaded (%s): 5 NVFP4 layers + fc + markov_w2 + 2-bit head_proxy = %.1f MiB VRAM "
                 "(ctx_cap=%d), markov_w1 %.1f MiB pinned host, taps=[%d,%d,%d,%d,%d], mask=%d, block=%d, anchor_sample=%d\n",
                 gguf_path.c_str(), vram_bytes_ / 1048576.0, impl_->cap - 16, host_bytes_ / 1048576.0,
                 tap_layers_[0], tap_layers_[1], tap_layers_[2], tap_layers_[3], tap_layers_[4],
                 mask_token_id_, block_size_, sample_from_anchor_ ? 1 : 0);
    return true;
}

void Mcpm5Dspark::close() {
    if (!impl_) return;
    auto cf = [](void* p) { if (p) cudaFree(p); };
    cf(impl_->fc.dev);
    cf(impl_->d_enc_norm);
    cf(impl_->d_out_norm);
    if (impl_->h_markov_w1) cudaFreeHost(impl_->h_markov_w1);
    cf(impl_->markov_w2.dev);
    cf(impl_->d_markov_w2_b);
    cf(impl_->d_conf_w);
    cf(impl_->d_head_proxy_d2);
    cf(impl_->d_head_proxy_codes);

    for (int l = 0; l < kLayers; ++l) {
        Impl::Layer& L = impl_->layers[l];
        cf(L.attn_norm); cf(L.ffn_norm); cf(L.q_norm); cf(L.k_norm);
        cf(L.q.dev); cf(L.k.dev); cf(L.v.dev); cf(L.o.dev);
        cf(L.gate.dev); cf(L.up.dev); cf(L.down.dev);
        cf(L.ck); cf(L.cks); cf(L.cv); cf(L.cvs);
    }

    cf(impl_->d_fc_xq); cf(impl_->d_enc_f32); cf(impl_->d_x); cf(impl_->d_h); cf(impl_->d_h_q8);
    cf(impl_->d_q); cf(impl_->d_k); cf(impl_->d_v); cf(impl_->d_attn);
    cf(impl_->d_g); cf(impl_->d_u); cf(impl_->d_xq);
    cf(impl_->d_attn_partial); cf(impl_->d_base_approx);
    cf(impl_->d_w1_f32); cf(impl_->d_w1_q8);
    cf(impl_->d_cands); cf(impl_->d_block_toks); cf(impl_->d_rescore_rows); cf(impl_->d_exact_base_f32);
    cf(impl_->d_pos0); cf(impl_->d_out_pack);
    if (impl_->h_out_pack) cudaFreeHost(impl_->h_out_pack);

    for (int i = 0; i <= kMaxDrafts; ++i) {
        if (impl_->draft_execs[i]) cudaGraphExecDestroy(impl_->draft_execs[i]);
        if (impl_->draft_graphs[i]) cudaGraphDestroy(impl_->draft_graphs[i]);
        impl_->draft_execs[i] = nullptr;
        impl_->draft_graphs[i] = nullptr;
    }

    delete impl_;
    impl_ = nullptr;
    ready_ = false;
    vram_bytes_ = 0;
    host_bytes_ = 0;
}

void Mcpm5Dspark::reset() {
    // DSpark's per-layer int8 KV ring is overwrite-only and attention bounds strictly to [lo, pos0);
    // zeroing d_pos0 keeps device state clean across independent sequences.
    if (!ready_) return;
    CK(cudaMemset(impl_->d_pos0, 0, sizeof(int32_t)));
}

void Mcpm5Dspark::commit_context(const float* const taps[5], int n_toks, int pos0, void* stream) {
    if (!ready_ || n_toks <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    for (int off = 0; off < n_toks; off += kMaxBlock) {
        const int m = (std::min)(kMaxBlock, n_toks - off);
        const float* t0 = taps[0] + (size_t) off * kNE;
        const float* t1 = taps[1] + (size_t) off * kNE;
        const float* t2 = taps[2] + (size_t) off * kNE;
        const float* t3 = taps[3] + (size_t) off * kNE;
        const float* t4 = taps[4] + (size_t) off * kNE;

        // 1. Concat 5 target taps [m, 10240] directly to Q8_1 -> NVFP4 fc -> enc.output_norm -> Q8_1
        ds_concat_taps_q8_kernel<<<dim3(kEncIn / 32, (unsigned) m), 32, 0, s>>>(
            t0, t1, t2, t3, t4, impl_->d_fc_xq, m);
        ds_nvfp4_mat_q8(impl_->fc, impl_->d_fc_xq, m, impl_->d_enc_f32, false, s);
        ds_rmsnorm_q8_kernel<<<(unsigned) m, 256, 0, s>>>(
            impl_->d_enc_f32, impl_->d_enc_norm, nullptr, impl_->d_xq, m, impl_->eps);

        // 2. Project shared wk/wv for each of the 5 DFlash layers + k_norm + NeoX RoPE -> int8 KV ring
        for (int l = 0; l < kLayers; ++l) {
            Impl::Layer& L = impl_->layers[l];
            ds_nvfp4_mat_q8(L.k, impl_->d_xq, m, impl_->d_k, false, s);
            ds_nvfp4_mat_q8(L.v, impl_->d_xq, m, impl_->d_v, false, s);
            ds_head_norm_rope_kernel<<<dim3(kNKVH, (unsigned) m), 64, 0, s>>>(
                impl_->d_k, L.k_norm, L.ck, L.cks, impl_->d_v, L.cv, L.cvs,
                kNKVH, pos0 + off, nullptr, impl_->cap, m, impl_->eps, impl_->rope_theta);
        }
    }
}

void Mcpm5Dspark::draft_block(int32_t anchor_tok, int pos0, int n_drafts,
                              const void* target_tok_embd, const void* target_output,
                              int32_t* h_drafts_out, float* h_confs_out, void* stream,
                              uint32_t target_embd_type, size_t target_embd_row_bytes,
                              uint32_t target_output_type, size_t target_output_row_bytes) {
    if (!ready_ || n_drafts <= 0) return;
    const int max_allowed = sample_from_anchor_ ? (std::min)(kMaxDrafts, block_size_) : (std::min)(kMaxDrafts, block_size_ - 1);
    if (n_drafts > max_allowed) n_drafts = max_allowed;
    if (n_drafts <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    if (target_embd_row_bytes == 0 && target_embd_type == 8) target_embd_row_bytes = q8_0_row_bytes(kNE);
    if (target_output_row_bytes == 0 && target_output_type == 8) target_output_row_bytes = q8_0_row_bytes(kNE);

    static const bool exact_head = std::getenv("SLENDER_MCPM5_DSPARK_EXACT_HEAD") != nullptr;
    static const bool no_graph = std::getenv("SLENDER_MCPM5_DSPARK_NO_GRAPH") != nullptr;
    if (exact_head && target_output_type != 8 && impl_->d_exact_base_f32 == nullptr) {
        CK(cudaMalloc((void**) &impl_->d_exact_base_f32, (size_t) impl_->vocab * sizeof(float)));
    }
    if (target_output_type != 8 && impl_->d_rescore_rows == nullptr) {
        CK(cudaMalloc((void**) &impl_->d_rescore_rows, (size_t) kScreenTopK * kNE * sizeof(float)));
    }

    // Upload per-step scalar inputs (`anchor_tok` -> d_out_pack->ids[0], `pos0` -> d_pos0) outside the captured graph.
    CK(cudaMemcpyAsync(&impl_->d_out_pack->ids[0], &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(impl_->d_pos0, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, s));

    // Exact match to llama.cpp/common/speculative.cpp:1516 & dspark.cpp:259:
    //   sample_from_anchor=true  -> n_block = n_drafts     (rows 0..n_drafts-1: [anchor, mask, ...], draft i from row i)
    //   sample_from_anchor=false -> n_block = n_drafts + 1 (rows 0..n_drafts:   [anchor, mask, ...], draft i from row i+1)
    const int n_block = sample_from_anchor_ ? n_drafts : (n_drafts + 1);
    const int i_draft_beg = sample_from_anchor_ ? 0 : 1;

    auto run_body = [&]() {
        // 1. Embed block rows: row 0 = embed(anchor_tok), rows 1..n_block-1 = embed(mask_token_id)
        if (target_embd_type == 8) {
            ds_embed_block_q8_kernel<<<dim3(kNE / 32, (unsigned) n_block), 32, 0, s>>>(
                (const uint8_t*) target_tok_embd, &impl_->d_out_pack->ids[0],
                mask_token_id_, impl_->embd_scale, impl_->d_x, n_block);
        } else {
            ds_fill_block_toks_kernel<<<1, 32, 0, s>>>(&impl_->d_out_pack->ids[0], mask_token_id_,
                                                       impl_->d_block_toks, n_block);
            embed_rows_any(target_embd_type, target_embd_row_bytes, target_tok_embd,
                           impl_->d_block_toks, impl_->d_x, n_block, kNE, s);
            if (impl_->embd_scale > 0.0f) {
                const int n_elem = n_block * kNE;
                ds_scale_f32_kernel<<<(unsigned) ((n_elem + 255) / 256), 256, 0, s>>>(
                    impl_->d_x, impl_->embd_scale, n_elem);
            }
        }

        // 2. Run 5 DFlash full-attention layers across all `n_block` rows
        for (int l = 0; l < kLayers; ++l) {
            Impl::Layer& L = impl_->layers[l];
            ds_rmsnorm_q8_kernel<<<(unsigned) n_block, 256, 0, s>>>(
                impl_->d_x, L.attn_norm, nullptr, impl_->d_xq, n_block, impl_->eps);
            ds_nvfp4_mat_q8(L.q, impl_->d_xq, n_block, impl_->d_q, false, s);
            ds_nvfp4_mat_q8(L.k, impl_->d_xq, n_block, impl_->d_k, false, s);
            ds_nvfp4_mat_q8(L.v, impl_->d_xq, n_block, impl_->d_v, false, s);

            ds_head_norm_rope_kernel<<<dim3(kNH, (unsigned) n_block), 64, 0, s>>>(
                impl_->d_q, L.q_norm, nullptr, nullptr, nullptr, nullptr, nullptr,
                kNH, 0, impl_->d_pos0, impl_->cap, n_block, impl_->eps, impl_->rope_theta);
            ds_head_norm_rope_kernel<<<dim3(kNKVH, (unsigned) n_block), 64, 0, s>>>(
                impl_->d_k, L.k_norm, nullptr, nullptr, nullptr, nullptr, nullptr,
                kNKVH, 0, impl_->d_pos0, impl_->cap, n_block, impl_->eps, impl_->rope_theta);

            ds_block_attn_splitk(impl_->d_q, L.ck, L.cks, L.cv, L.cvs, impl_->d_attn_partial,
                                 impl_->d_pos0, impl_->cap, n_block, impl_->kq_scale, s);
            ds_block_attn_combine_kernel<<<dim3(kNH, (unsigned) n_block), 128, 0, s>>>(
                impl_->d_q, impl_->d_k, impl_->d_v, impl_->d_attn_partial, impl_->d_attn,
                n_block, impl_->kq_scale, impl_->val_scale);

            ds_quant_q8_kernel<<<dim3(kNQ / 32, (unsigned) n_block), 32, 0, s>>>(
                impl_->d_attn, impl_->d_xq, kNQ, n_block);
            ds_nvfp4_mat_q8(L.o, impl_->d_xq, n_block, impl_->d_x, true, s);

            ds_rmsnorm_q8_kernel<<<(unsigned) n_block, 256, 0, s>>>(
                impl_->d_x, L.ffn_norm, nullptr, impl_->d_xq, n_block, impl_->eps);
            ds_nvfp4_mat_q8(L.gate, impl_->d_xq, n_block, impl_->d_g, false, s);
            ds_nvfp4_mat_q8(L.up, impl_->d_xq, n_block, impl_->d_u, false, s);
            ds_swiglu_q8_kernel<<<dim3(kNFF / 32, (unsigned) n_block), 32, 0, s>>>(
                impl_->d_g, impl_->d_u, impl_->d_xq, kNFF, n_block);
            ds_nvfp4_mat_q8(L.down, impl_->d_xq, n_block, impl_->d_x, true, s);
        }

        // 3. Final output_norm on draft slots [i_draft_beg .. i_draft_beg + n_drafts - 1] -> F32 `d_h` + Q8_1 `d_h_q8`
        ds_rmsnorm_q8_kernel<<<(unsigned) n_drafts, 256, 0, s>>>(
            impl_->d_x + (size_t) i_draft_beg * kNE, impl_->d_out_norm, impl_->d_h, impl_->d_h_q8, n_drafts, impl_->eps);

        // 4. Batched 1-pass 2-bit `head_proxy` screen across ALL `n_drafts` rows (scans 67.7 MiB ONCE!)
        if (!exact_head) {
            ds_screen_2bit_batched(impl_->d_head_proxy_d2, impl_->d_head_proxy_codes, impl_->d_h_q8,
                                   impl_->d_base_approx, impl_->vocab, n_drafts, s);
        }

        // 5. Semi-autoregressive Markov + Confidence chain across drafts `0..n_drafts-1` (0 host syncs!)
        const bool write_softmax_conf = (impl_->d_conf_w == nullptr);
        for (int i = 0; i < n_drafts; ++i) {
            const float* h_i = impl_->d_h + (size_t) i * kNE;
            ds_markov_prep_q8_kernel<<<1, kRank, 0, s>>>(
                h_i, impl_->d_markov_w1, &impl_->d_out_pack->ids[i],
                impl_->d_conf_w, impl_->conf_b,
                impl_->d_w1_f32, impl_->d_w1_q8, &impl_->d_out_pack->confs[i]);

            if (exact_head) {
                if (target_output_type == 8) {
                    ds_exact_screen_q8_markov_kernel<<<kScreenChunks, 256, 0, s>>>(
                        (const uint8_t*) target_output, h_i,
                        (const NvFp4Blk*) impl_->markov_w2.dev, impl_->markov_w2.scale, impl_->d_markov_w2_b,
                        impl_->d_w1_f32, impl_->d_cands, impl_->vocab);
                } else {
                    gemv_any_multi(target_output_type, target_output, target_output_row_bytes,
                                   impl_->d_h_q8 + (size_t) i * (kNE / 32), h_i,
                                   impl_->d_exact_base_f32, impl_->vocab, kNE, 1, s);
                    ds_markov_screen_nvfp4_f32base_kernel<<<kScreenChunks, 256, 0, s>>>(
                        impl_->d_exact_base_f32,
                        (const NvFp4Blk*) impl_->markov_w2.dev, impl_->markov_w2.scale, impl_->d_markov_w2_b,
                        impl_->d_w1_q8, impl_->d_cands, impl_->vocab);
                }
            } else {
                ds_markov_screen_nvfp4_kernel<<<kScreenChunks, 256, 0, s>>>(
                    impl_->d_base_approx + (size_t) i * impl_->vocab,
                    (const NvFp4Blk*) impl_->markov_w2.dev, impl_->markov_w2.scale, impl_->d_markov_w2_b,
                    impl_->d_w1_q8, impl_->d_cands, impl_->vocab);
            }

            if (target_output_type == 8) {
                ds_rescore_q8_markov_kernel<<<1, 256, 0, s>>>(
                    (const uint8_t*) target_output, h_i,
                    (const NvFp4Blk*) impl_->markov_w2.dev, impl_->markov_w2.scale, impl_->d_markov_w2_b,
                    impl_->d_w1_f32, impl_->d_cands, impl_->softcap, write_softmax_conf,
                    &impl_->d_out_pack->ids[i + 1], &impl_->d_out_pack->confs[i]);
            } else {
                embed_rows_any(target_output_type, target_output_row_bytes, target_output,
                               impl_->d_cands, impl_->d_rescore_rows, kScreenTopK, kNE, s);
                ds_rescore_f32_markov_kernel<<<1, 256, 0, s>>>(
                    impl_->d_rescore_rows, h_i,
                    (const NvFp4Blk*) impl_->markov_w2.dev, impl_->markov_w2.scale, impl_->d_markov_w2_b,
                    impl_->d_w1_f32, impl_->d_cands, impl_->softcap, write_softmax_conf,
                    &impl_->d_out_pack->ids[i + 1], &impl_->d_out_pack->confs[i]);
            }
        }
    };

    if (!no_graph) {
        if (impl_->draft_execs[n_drafts] != nullptr &&
            (impl_->graph_tok_embd[n_drafts] != target_tok_embd || impl_->graph_output[n_drafts] != target_output ||
             impl_->graph_embd_type[n_drafts] != target_embd_type || impl_->graph_output_type[n_drafts] != target_output_type)) {
            cudaGraphExecDestroy(impl_->draft_execs[n_drafts]);
            cudaGraphDestroy(impl_->draft_graphs[n_drafts]);
            impl_->draft_execs[n_drafts] = nullptr;
            impl_->draft_graphs[n_drafts] = nullptr;
        }
        if (impl_->draft_execs[n_drafts] == nullptr) {
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                run_body();
                if (cudaStreamEndCapture(s, &g) == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t ex = nullptr;
                    if (cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0) == cudaSuccess && ex != nullptr) {
                        impl_->draft_graphs[n_drafts] = g;
                        impl_->draft_execs[n_drafts] = ex;
                        impl_->graph_tok_embd[n_drafts] = target_tok_embd;
                        impl_->graph_output[n_drafts] = target_output;
                        impl_->graph_embd_type[n_drafts] = target_embd_type;
                        impl_->graph_output_type[n_drafts] = target_output_type;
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

    // 6. Single 64-byte D2H readback of all drafted IDs + confidences!
    CK(cudaMemcpyAsync(impl_->h_out_pack, impl_->d_out_pack, sizeof(DraftOutPack), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    if (h_drafts_out != nullptr) {
        std::memcpy(h_drafts_out, &impl_->h_out_pack->ids[1], sizeof(int32_t) * (size_t) n_drafts);
    }
    if (h_confs_out != nullptr) {
        std::memcpy(h_confs_out, &impl_->h_out_pack->confs[0], sizeof(float) * (size_t) n_drafts);
    }
}

}  // namespace slender::mcpm5gpu

// src/kernels/cuda/qsa_select.cu - see include/slender/kernels/qsa_select.hpp.
#include "slender/core/emulate.hpp"
#include "slender/core/sm75_series.hpp"
#include "slender/core/geometry.hpp"
#include <cstdlib>
#include <cstring>
#include "slender/kernels/qsa_select.hpp"
#include "slender/kernels/qsa_two_pass.hpp"
#include "slender/kernels/gfx_arch.hpp"
#include "slender/kernels/bf16_bits.hpp"
#include "slender/kernels/mrope.hpp"
#include "slender/kernels/native_qsa_indexer.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/core/amd_community.hpp"

#include <cuda_runtime.h>
#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace slender::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
static_assert(IDX_DIM == slender::core::kCompiledGeometry.idx_key_dim && IDX_HEADS == slender::core::kCompiledGeometry.idx_q_heads && R == slender::core::kCompiledGeometry.idx_block,
              "qsa_select is compiled for core/geometry.hpp");
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

// 1-cycle native AMD DPP / permlanex16 wave32 xor-shuffle on RDNA2/3/4 (0-ULP identical to __shfl_xor_sync).
template <int O>
__device__ __forceinline__ int qsa_dpp_xor_i32(int bits) {
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    int out;
    asm volatile("" : "+v"(bits));
    if constexpr (O == 1) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);  // quad_perm:[1,0,3,2]
    } else if constexpr (O == 2) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);  // quad_perm:[2,3,0,1]
    } else if constexpr (O == 4) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);  // row_xmask:4
    } else if constexpr (O == 8) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);  // row_xmask:8
    } else if constexpr (O == 16) {
        out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        out = __shfl_xor_sync(0xffffffffu, bits, O);
    }
    asm volatile("" : "+v"(out));
    return out;
#else
    return __shfl_xor_sync(0xffffffffu, bits, O);
#endif
}

template <int O>
__device__ __forceinline__ float qsa_dpp_xor_f32(float v) {
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    return __int_as_float(qsa_dpp_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

__device__ __forceinline__ float qsa_warp_sum32(float v) {
    v += qsa_dpp_xor_f32<16>(v);
    v += qsa_dpp_xor_f32<8>(v);
    v += qsa_dpp_xor_f32<4>(v);
    v += qsa_dpp_xor_f32<2>(v);
    v += qsa_dpp_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

template <bool FP16>
__device__ __forceinline__ float4 load_pooled_f4(const float* __restrict__ pooled, int64_t b, int lane) {
    if constexpr (FP16) {
        const __half2* hp = reinterpret_cast<const __half2*>(pooled) + b * (IDX_DIM / 2) + lane * 2;
        const float2 a = __half22float2(hp[0]);
        const float2 c = __half22float2(hp[1]);
        return make_float4(a.x, a.y, c.x, c.y);
    } else {
        return *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
    }
}

template <bool FP16 = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = (b == n_bid) ? *reinterpret_cast<const float4*>(dead + lane * 4)
                                   : load_pooled_f4<FP16>(pooled, b, lane);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


// ---- QSA select on tensor cores (perf-review, after D-1): the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
// Exact-width rows with 16-B XOR swizzle c ^ (r & 7) (0 bank conflicts on both sQ and sK):
// dynamic SMEM = (16 * 512 + 32 * 128) * 4 = 49,152 B (48.0 KiB, saving 768 B vs padded 49,920 B);
// + 64 B static (s_nbid) + 1,024 B sm_120 driver overhead = 50,240 B -> 2 * 50,240 = 100,480 B <= 101,376 B (2 CTAs/SM).
constexpr int TC_QS = IDX_HEADS * IDX_DIM;       // 512 floats (no padding; XOR-swizzled by row & 7)
constexpr int TC_KS = IDX_DIM;                   // 128 floats (no padding; XOR-swizzled by row & 7)
static_assert((TC_QT * TC_QS + TC_NB * TC_KS) * sizeof(float) == 49152, "block_scores_tc_kernel: 48 KiB SMEM for 2 CTAs/SM on sm_120");

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the warp kernel (below)
#define SLENDER_SEL_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define SLENDER_SEL_SM80 1
#else
#define SLENDER_SEL_SM80 0
#endif
__device__ __forceinline__ uint32_t tf32_hi(float x) {
#if SLENDER_SEL_SM80
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
#if !SLENDER_SEL_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

#if !defined(__HIPCC__)
template <bool USE_BF16>
__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
#if !SLENDER_SEL_SM80
    (void) a; (void) b;
    return 0u;
#else
    uint32_t r;
    if constexpr (USE_BF16) {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    } else {
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    }
    return r;
#endif
}
template <bool USE_BF16>
__device__ __forceinline__ void mma_f16_k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if !SLENDER_SEL_SM80
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    __trap();
#else
    if constexpr (USE_BF16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#endif
}

constexpr int TC2_ITER = 8;               // 32-block tiles per CTA for v2 (256 blocks per CTA; q_idx loaded once)

constexpr int TC2_BK = IDX_DIM / 2;       // 64 dims per SMEM half-stage -> 16,384 B <= 32 KiB carveout!
union SmemTcV2 {
    uint2 sK[TC_NB][TC2_BK];                   // 16,384 B (3xTF32 half-K): {bh, bl} XOR-swizzled by (row & 3) << 2
    float red[IDX_HEADS][TC_QT][TC_NB + 1];    //  8,448 B (epilogue): per-head ReLU partial scores
};

// V2 exact 3xTF32 tensor-core block scorer (sm_80+, default ON, opt-out SLENDER_SELECT_TC_V2=0):
// Bit-for-bit identical scores to block_scores_tc_kernel:
//   (1) early CTA exit before loading q_idx when b_first >= hi_nbid;
//   (2) 1 warp = 1 indexer head holding its 16-query slice in registers (0 sQ SMEM, 0 spills, 4x fewer Q cvt.rna.tf32);
//   (3) half-K pre-split uint2 sK[32][64] = {bh, bl} XOR-swizzled (16.4 KB SMEM <= 32 KiB carveout -> 3+ CTAs/SM);
//   (4) grid (qtiles, btiles) with TC2_ITER=8 for L2 key sharing + 100% coalesced 128-B output stores.
template <bool FP16 = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 3)
#else
__global__ void __launch_bounds__(128, 2)
#endif
block_scores_tc_v2_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                          const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                          float* __restrict__ out) {
#if !SLENDER_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);
    if (b_first >= reach || b_first >= hi_nbid) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float qv[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            qv[s][0] = r0 ? qa[8 * s] : 0.f;
            qv[s][1] = r1 ? qb[8 * s] : 0.f;
            qv[s][2] = r0 ? qa[8 * s + 4] : 0.f;
            qv[s][3] = r1 ? qb[8 * s + 4] : 0.f;
        }
    }
#else
    uint32_t qh[16][4], ql[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float f0 = r0 ? qa[8 * s] : 0.f;
            const float f1 = r1 ? qb[8 * s] : 0.f;
            const float f2 = r0 ? qa[8 * s + 4] : 0.f;
            const float f3 = r1 ? qb[8 * s + 4] : 0.f;
            qh[s][0] = tf32_hi(f0); ql[s][0] = tf32_hi(f0 - __uint_as_float(qh[s][0]));
            qh[s][1] = tf32_hi(f1); ql[s][1] = tf32_hi(f1 - __uint_as_float(qh[s][1]));
            qh[s][2] = tf32_hi(f2); ql[s][2] = tf32_hi(f2 - __uint_as_float(qh[s][2]));
            qh[s][3] = tf32_hi(f3); ql[s][3] = tf32_hi(f3 - __uint_as_float(qh[s][3]));
        }
    }
#endif
    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int i = t; i < TC_NB * (TC2_BK / 4); i += 128) {
                const int r = i >> 4, c = i & 15;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid && b0 + r < max_blocks)
                    v = load_pooled_f4<FP16>(pooled, b0 + r, kh * (TC2_BK / 4) + c);
                const int c_swz = (c ^ (r & 3)) * 4;
                const uint32_t h0 = tf32_hi(v.x), h1 = tf32_hi(v.y), h2 = tf32_hi(v.z), h3 = tf32_hi(v.w);
                const uint32_t l0 = tf32_hi(v.x - __uint_as_float(h0)), l1 = tf32_hi(v.y - __uint_as_float(h1));
                const uint32_t l2 = tf32_hi(v.z - __uint_as_float(h2)), l3 = tf32_hi(v.w - __uint_as_float(h3));
                uint2* dst = &U.sK[r][c_swz];
                dst[0] = make_uint2(h0, l0);
                dst[1] = make_uint2(h1, l1);
                dst[2] = make_uint2(h2, l2);
                dst[3] = make_uint2(h3, l3);
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int sg = kh * 8 + s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                uint32_t ah_s[4], al_s[4];
                ah_s[0] = tf32_hi(qv[sg][0]); ah_s[1] = tf32_hi(qv[sg][1]);
                ah_s[2] = tf32_hi(qv[sg][2]); ah_s[3] = tf32_hi(qv[sg][3]);
                al_s[0] = tf32_hi(qv[sg][0] - __uint_as_float(ah_s[0]));
                al_s[1] = tf32_hi(qv[sg][1] - __uint_as_float(ah_s[1]));
                al_s[2] = tf32_hi(qv[sg][2] - __uint_as_float(ah_s[2]));
                al_s[3] = tf32_hi(qv[sg][3] - __uint_as_float(ah_s[3]));
#endif
                const int swz = (gid & 3) << 2;
                const int c0 = (8 * s + tig) ^ swz, c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint2* kr = &U.sK[n * 8 + gid][0];
                    const uint2 k0 = kr[c0], k1 = kr[c1];
                    const uint32_t bh[2] = {k0.x, k1.x};
                    const uint32_t bl[2] = {k0.y, k1.y};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    mma_tf32(acc[n], al_s, bh);
                    mma_tf32(acc[n], ah_s, bl);
                    mma_tf32(acc[n], ah_s, bh);
#else
                    mma_tf32(acc[n], ql[sg], bh);
                    mma_tf32(acc[n], qh[sg], bl);
                    mma_tf32(acc[n], qh[sg], bh);
#endif
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            U.red[h][gid][c] = acc[n][0] > 0.0f ? acc[n][0] : 0.0f;
            U.red[h][gid][c + 1] = acc[n][1] > 0.0f ? acc[n][1] : 0.0f;
            U.red[h][gid + 8][c] = acc[n][2] > 0.0f ? acc[n][2] : 0.0f;
            U.red[h][gid + 8][c + 1] = acc[n][3] > 0.0f ? acc[n][3] : 0.0f;
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

constexpr int TCF_QT = 32;                // 2 m16 tiles per warp -> halves pooled global memory bandwidth
constexpr int TCF_NB = 32;                // 4 n8 tiles per warp
constexpr int TCF_ITER = 8;               // 256 blocks per CTA
union SmemTcV2F16 {
    uint32_t sK[TCF_NB][IDX_DIM / 2];          //  8,192 B (packed f16x2/bf16x2, XOR-swizzled by (r & 7) << 2)
    float red[IDX_HEADS][TCF_QT][TCF_NB + 8];  // 20,480 B (epilogue: stride 40, 0-way STS.64)
};

// Opt-in FP16/BF16 Tensor Core block scorer (SLENDER_SELECT_F16=1 FP16 / =2 BF16, sm_80+):
// 2x TC throughput (m16n8k16 vs m16n8k8 TF32) + 2x larger query tile (TCF_QT=32 -> 2x fewer pooled loads),
// 20.5 KB SMEM -> 4 blocks/SM, STACK:0.
template <bool USE_BF16, bool FP16 = false>
__global__ void __launch_bounds__(128, 3)
block_scores_tc_v2_f16_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                              const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                              float* __restrict__ out) {
#if !SLENDER_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TCF_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = pack_f16x2<USE_BF16>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<USE_BF16>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<USE_BF16>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<USE_BF16>(vb1.x, vb1.y);
        }
    }

    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#pragma unroll 1
        for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = load_pooled_f4<FP16>(pooled, b0 + r, c);
            const uint32_t p0 = pack_f16x2<USE_BF16>(v.x, v.y);
            const uint32_t p1 = pack_f16x2<USE_BF16>(v.z, v.w);
            const int col_swz = (2 * c) ^ ((r & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = make_uint2(p0, p1);
        }
        __syncthreads();
        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int swz = gid << 2;
            const int c0 = (8 * s + tig) ^ swz;
            const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = &U.sK[n * 8 + gid][0];
                const uint32_t k0 = kr[c0], k1 = kr[c1];
                mma_f16_k16<USE_BF16>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<USE_BF16>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&U.red[h][gid][c]) =
                make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) =
                make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid][c]) =
                make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid + 8][c]) =
                make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}
#endif   // !__HIPCC__

template <bool FP16 = false>
__global__ void __launch_bounds__(128, 2) block_scores_tc_kernel(const float* __restrict__ pooled,
                                                                 const float* __restrict__ q_idx,
                                                                 const int32_t* __restrict__ steps, int64_t nq,
                                                                 int64_t max_blocks, int64_t reach,
                                                                 float* __restrict__ out) {
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS] (XOR-swizzled by row & 7)
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS] (XOR-swizzled by row & 7)
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + (c ^ (r & 7)) * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        __syncthreads();                              // the previous tile's reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = load_pooled_f4<FP16>(pooled, b0 + r, c);
            *reinterpret_cast<float4*>(sK + r * TC_KS + (c ^ (r & 7)) * 4) = v;
        }
        __syncthreads();
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const int off0 = (k0 ^ (gid * 4)) + tig;
            const int off1 = ((k0 + 4) ^ (gid * 4)) + tig;
            const float kx0 = kr[off0], kx1 = kr[off1];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM;
                const float x0 = qa[gid * TC_QS + off0], x1 = qa[(gid + 8) * TC_QS + off0];
                const float x2 = qa[gid * TC_QS + off1], x3 = qa[(gid + 8) * TC_QS + off1];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

#if defined(__HIPCC__)
// ---- gfx12 (RDNA4: gfx1200 / gfx1201) scorer on v_wmma_f32_16x16x16_bf16 (wave32).  Same GEMM as above: for a tile of 16
// queries, every block's score is sum over the 4 indexer heads of relu(q_h . k), K = 128.  FP32-level accuracy from a
// three-way bf16 split of both operands (x = hi + mid + lo EXACTLY - the top 8, next 8 and last 8 bits of the fp32
// mantissa, so bf16's fp32-sized exponent range needs no scaling) and the six products of order <= 2, smallest first;
// like the TF32 kernel it sums in another order than the warp kernel (not bitwise).  The tail block n_bid is the warp
// kernel's arithmetic (block_scores_tail_kernel).
//   D = A x B with A = 16 key blocks (row l%16 of a lane, k = 8*(l/16)+i), B = 16 queries (column l%16, same k):
//   a lane ends up with 8 consecutive blocks of ONE query, written as one run.  No LDS for keys: a lane reads its
//   32-byte slice of the key row from global (the 16 query tiles of a launch re-read them from L2); the queries are
//   split once per CTA into LDS.
// gfx11 (RDNA3 / RDNA3.5) has the same instruction with another fragment layout: a lane holds all 16 k of its row
// (A) or column (B) - lanes 16..31 repeat lanes 0..15 - and D[2i + l/16][l%16]; SEL_KL is the k per lane, SEL_KOFF(g)
// the first, SEL_ROW(i, g) the D row of element i.  Same products, same order per element as on gfx12.
#if defined(__gfx1200__) || defined(__gfx1201__)
#define SLENDER_SEL_GFX12 1
#define SLENDER_SEL_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define SLENDER_SEL_GFX12 0
#define SLENDER_SEL_GFX11 1
#else
#define SLENDER_SEL_GFX12 0
#define SLENDER_SEL_GFX11 0
#endif
#if SLENDER_SEL_GFX11
constexpr int SEL_KL = 16;
#define SEL_KOFF(g) 0
#define SEL_ROW(i, g) (2 * (i) + (g))
#else
constexpr int SEL_KL = 8;
#define SEL_KOFF(g) ((g) * 8)
#define SEL_ROW(i, g) ((g) * 8 + (i))
#endif
typedef short sel_s8 __attribute__((ext_vector_type(SEL_KL)));
typedef float sel_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t sel_u4 __attribute__((ext_vector_type(SEL_KL / 2)));
constexpr int WQT = 16;                    // queries per CTA (the N of one WMMA)
constexpr int WITER = 4;                   // key tiles per warp (the CTA covers 4 warps * WITER * 16 blocks)
constexpr int WQS = IDX_DIM + 8;           // bf16 elements per LDS row: 272 bytes, conflict-free 16-byte reads

__device__ __forceinline__ sel_f8 wmma_bf16(const sel_s8& a, const sel_s8& b, const sel_f8& c) {
#if SLENDER_SEL_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif SLENDER_SEL_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    __trap();
    return c;
#endif
}
// the bf16 pieces of x as fp32 bit patterns whose upper 16 bits are the bf16 (lower 16 are zero)
__device__ __forceinline__ void split3(float x, uint32_t& hi, uint32_t& mid, uint32_t& lo) {
    hi = __float_as_uint(x) & 0xffff0000u;
    const float r1 = x - __uint_as_float(hi);                   // exact
    mid = __float_as_uint(r1) & 0xffff0000u;
    lo = __float_as_uint(r1 - __uint_as_float(mid)) & 0xffff0000u;   // exact: at most 8 significant bits left
}
__device__ __forceinline__ uint32_t pack_bf16x2(uint32_t a, uint32_t b) {   // low half = a's bf16, high half = b's
#if SLENDER_SEL_GFX12 || SLENDER_SEL_GFX11
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xffff0000u);
#endif
}

__global__ void __launch_bounds__(128) block_scores_wmma_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    __shared__ __align__(16) uint16_t sq[3][IDX_HEADS][WQT][WQS];   // hi / mid / lo, [head][query][dim]
    __shared__ int s_nbid[WQT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.y * WQT;
    for (int i = t; i < WQT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int row = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + qr) * IDX_HEADS * IDX_DIM)[h * (IDX_DIM / 4) + c];
        const float x[4] = {v.x, v.y, v.z, v.w};
        uint32_t hb[4], mb[4], lb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) split3(x[j], hb[j], mb[j], lb[j]);
        *reinterpret_cast<uint2*>(&sq[0][h][qr][c * 4]) = make_uint2(pack_bf16x2(hb[0], hb[1]), pack_bf16x2(hb[2], hb[3]));
        *reinterpret_cast<uint2*>(&sq[1][h][qr][c * 4]) = make_uint2(pack_bf16x2(mb[0], mb[1]), pack_bf16x2(mb[2], mb[3]));
        *reinterpret_cast<uint2*>(&sq[2][h][qr][c * 4]) = make_uint2(pack_bf16x2(lb[0], lb[1]), pack_bf16x2(lb[2], lb[3]));
    }
    if (t < WQT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    __syncthreads();
    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < WQT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    const int64_t qi = q0 + l16;
    const int nb_q = s_nbid[l16];
    for (int it = 0; it < WITER; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x * WITER + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;          // warp-uniform; later tiles start higher
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
        const float* kp = pooled + (rv ? row : 0) * IDX_DIM + SEL_KOFF(g);
        // acc: the hi*hi products; cor: the five smaller ones (<= 2^-8 of it). Kept apart and added once at the end: a
        // correction summed into the big accumulator is rounded to ITS ulp at every one of the 48 steps (measured: 8e-7
        // of the score scale; apart, near the warp kernel's)
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h] = cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float x[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL / 4; ++j) {
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (rv) kv = *reinterpret_cast<const float4*>(kp + kk * 16 + 4 * j);
                x[4 * j] = kv.x; x[4 * j + 1] = kv.y; x[4 * j + 2] = kv.z; x[4 * j + 3] = kv.w;
            }
            uint32_t hb[SEL_KL], mb[SEL_KL], lb[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL; ++j) split3(x[j], hb[j], mb[j], lb[j]);
            sel_u4 ah, am, al;
#pragma unroll
            for (int j = 0; j < SEL_KL / 2; ++j) {
                ah[j] = pack_bf16x2(hb[2 * j], hb[2 * j + 1]);
                am[j] = pack_bf16x2(mb[2 * j], mb[2 * j + 1]);
                al[j] = pack_bf16x2(lb[2 * j], lb[2 * j + 1]);
            }
            const sel_s8 Ah = __builtin_bit_cast(sel_s8, ah), Am = __builtin_bit_cast(sel_s8, am),
                         Al = __builtin_bit_cast(sel_s8, al);
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_s8 Bh = *reinterpret_cast<const sel_s8*>(&sq[0][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bm = *reinterpret_cast<const sel_s8*>(&sq[1][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bl = *reinterpret_cast<const sel_s8*>(&sq[2][h][l16][kk * 16 + SEL_KOFF(g)]);
                cor[h] = wmma_bf16(Al, Bh, cor[h]);
                cor[h] = wmma_bf16(Ah, Bl, cor[h]);
                cor[h] = wmma_bf16(Am, Bm, cor[h]);
                cor[h] = wmma_bf16(Ah, Bm, cor[h]);
                cor[h] = wmma_bf16(Am, Bh, cor[h]);
                acc[h] = wmma_bf16(Ah, Bh, acc[h]);
            }
        }
        // relu per head, heads added in order (as the warp kernel); this lane: query qi, blocks b0 + SEL_ROW(i, g)
        if (qi < nq) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                if (b >= nb_q || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// the WMMA kernel needs gfx12 (gfx1200/gfx1201) or gfx11 (gfx110x/gfx115x: the other fragment layout) code objects
bool sel_gfx12_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                   (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 ||
                    slender::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)))
                      ? 1 : 2;
        cudaGetLastError();
    }
    return ok[dev] == 1;
}

// RDNA2 (gfx1030-gfx1036): the FP32 tiled scorer's tiling measured there
bool sel_gfx103_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) ? 1 : 2;
        cudaGetLastError();
    }
    return ok[dev] == 1;
}
#endif  // __HIPCC__

// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the block scores as an FP32 tiled GEMM for cards without a matrix-core scorer (CUDA below sm_80; HIP, opt-in):
// rows (query, indexer head) x columns (blocks), K = 128 through shared memory, 2 queries x 4 heads x TN blocks per
// thread, relu per head summed in registers.  The warp kernel spends 5 shuffles per 4 products and reached ~1 TFLOPS
// on an RTX 2080 Ti; this one ~6.9 (256 queries: 4.5x at 4K, 6.8x at 120K-250K).  FP32 like the warp kernel in another
// summation order, so not bitwise (as the tensor-core scorer).  Blocks < n_bid only; the tail block is
// block_scores_tail_kernel's.
//
// The tiling (QT queries and NB blocks per CTA, KC of K per shared-memory pass, TN blocks per thread) only decides
// which thread computes which score: every score is still the fmaf chain over k = 0..127 in order and the same relu sum
// over the heads, so every tiling gives the same bytes (an RX 6900 XT, qsa_select_bench at 32K and 128K, 14 tilings,
// also with 60 and 72 of its 80 CUs: all byte-identical).  CUDA keeps the tiling it was written with (32/64/32/4);
// gfx103x runs 32/128/16/8, 15% faster there at 128K (0.695 -> 0.587 ms per 256 queries).
template <int QT, int NB, int KC, int TN>
__global__ void __launch_bounds__(256) block_scores_simt_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    constexpr int ROWS = QT * IDX_HEADS, QS = ROWS + 4, KS = NB + 4, CX = NB / TN;
    static_assert((ROWS / 8) * CX == 256, "256 threads, 8 rows (2 queries x 4 heads) each");
    static_assert(TN % 4 == 0 && KC % 4 == 0 && IDX_DIM % KC == 0, "float4 loads");
    __shared__ __align__(16) float Qs[KC][QS];
    __shared__ __align__(16) float Ks[KC][KS];
    const int64_t q0 = (int64_t) blockIdx.y * QT, b0 = (int64_t) blockIdx.x * NB;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;   // n_bid rises with the position
    const int tid = threadIdx.x, tx = tid % CX, ty = tid / CX;
    float acc[8][TN] = {};
    for (int kc = 0; kc < IDX_DIM; kc += KC) {
        for (int idx = tid; idx < ROWS * (KC / 4); idx += 256) {   // the query rows: ROWS x KC/4 float4
            const int r = idx / (KC / 4), k4 = idx % (KC / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + (r >> 2) < nq)
                v = *reinterpret_cast<const float4*>(q_idx + (q0 * IDX_HEADS + r) * IDX_DIM + kc + k4 * 4);
            Qs[k4 * 4 + 0][r] = v.x; Qs[k4 * 4 + 1][r] = v.y; Qs[k4 * 4 + 2][r] = v.z; Qs[k4 * 4 + 3][r] = v.w;
        }
        for (int idx = tid; idx < NB * (KC / 4); idx += 256) {   // the pooled keys: NB x KC/4 float4
            const int c = idx / (KC / 4), k4 = idx % (KC / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + c < reach) v = *reinterpret_cast<const float4*>(pooled + (b0 + c) * IDX_DIM + kc + k4 * 4);
            Ks[k4 * 4 + 0][c] = v.x; Ks[k4 * 4 + 1][c] = v.y; Ks[k4 * 4 + 2][c] = v.z; Ks[k4 * 4 + 3][c] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < KC; ++k) {
            float qr[8], kr[TN];
            *reinterpret_cast<float4*>(&qr[0]) = *reinterpret_cast<const float4*>(&Qs[k][ty * 8]);
            *reinterpret_cast<float4*>(&qr[4]) = *reinterpret_cast<const float4*>(&Qs[k][ty * 8 + 4]);
#pragma unroll
            for (int t = 0; t < TN; t += 4)
                *reinterpret_cast<float4*>(&kr[t]) = *reinterpret_cast<const float4*>(&Ks[k][tx * TN + t]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(qr[i], kr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int64_t q = q0 + ty * 2 + i;
        if (q >= nq) continue;
        const int64_t n_bid = steps[q * kStepCount + kStepNBid];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int64_t b = b0 + tx * TN + j;
            if (b >= n_bid || b >= max_blocks) continue;
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = acc[i * 4 + h][j];
                sc += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = sc;
        }
    }
}

// The FP32 tiled scores and the tail block; false when the grid does not fit.  `rdna2_tiles`: gfx103x's tiling.
static bool block_scores_simt(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                              int64_t nq, int64_t max_blocks, int64_t reach, float* scores, cudaStream_t stream,
                              bool rdna2_tiles) {
    const int64_t qt = 32, nb = rdna2_tiles ? 128 : 64;
    const dim3 grid((unsigned) ((reach + nb - 1) / nb), (unsigned) ((nq + qt - 1) / qt));
    if (grid.y > 65535) return false;
    if (rdna2_tiles)
        block_scores_simt_kernel<32, 128, 16, 8><<<grid, 256, 0, stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else
        block_scores_simt_kernel<32, 64, 32, 4><<<grid, 256, 0, stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

// block_scores_simt_kernel with larger tiles (QT queries x NB blocks, RI x CJ products per thread) and the next K
// chunk's loads in registers while the current one is used.  Every (row, block) dot is the same fmaf chain over
// k = 0..127 from 0, and the relu sum over the heads in the same order: the same bits as block_scores_simt_kernel.
// SLENDER_SELECT_SIMT=2.
constexpr int S2_KC = 32;
template <int QT, int NB>
__global__ void __launch_bounds__(256, 1) block_scores_simt2_kernel(const float* __restrict__ pooled,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps, int64_t nq,
                                                                    int64_t max_blocks, int64_t reach,
                                                                    float* __restrict__ out) {
    constexpr int ROWS = QT * IDX_HEADS, RI = ROWS / 16, CJ = NB / 16, QS = ROWS + 4, KS = NB + 4;
    constexpr int QL = ROWS * S2_KC / 4 / 256, KL = NB * S2_KC / 4 / 256;   // float4 loads per thread
    static_assert(RI % 4 == 0 && CJ % 4 == 0 && QL >= 1 && KL >= 1, "tile");
    __shared__ __align__(16) float Qs[S2_KC][QS];
    __shared__ __align__(16) float Ks[S2_KC][KS];
    const int64_t q0 = (int64_t) blockIdx.y * QT, b0 = (int64_t) blockIdx.x * NB;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;   // n_bid rises with the position
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    float acc[RI][CJ];
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < CJ; ++j) acc[i][j] = 0.0f;
    float4 qv[QL], kv[KL];
    auto load = [&](int kc) {
#pragma unroll
        for (int i = 0; i < QL; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
            qv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + (r >> 2) < nq)
                qv[i] = *reinterpret_cast<const float4*>(q_idx + (q0 * IDX_HEADS + r) * IDX_DIM + kc + k4 * 4);
        }
#pragma unroll
        for (int i = 0; i < KL; ++i) {
            const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
            kv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + c < reach) kv[i] = *reinterpret_cast<const float4*>(pooled + (b0 + c) * IDX_DIM + kc + k4 * 4);
        }
    };
    load(0);
#pragma unroll 1
    for (int kc = 0; kc < IDX_DIM; kc += S2_KC) {
#pragma unroll
        for (int i = 0; i < QL; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
            Qs[k4 * 4 + 0][r] = qv[i].x; Qs[k4 * 4 + 1][r] = qv[i].y; Qs[k4 * 4 + 2][r] = qv[i].z; Qs[k4 * 4 + 3][r] = qv[i].w;
        }
#pragma unroll
        for (int i = 0; i < KL; ++i) {
            const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
            Ks[k4 * 4 + 0][c] = kv[i].x; Ks[k4 * 4 + 1][c] = kv[i].y; Ks[k4 * 4 + 2][c] = kv[i].z; Ks[k4 * 4 + 3][c] = kv[i].w;
        }
        __syncthreads();
        if (kc + S2_KC < IDX_DIM) load(kc + S2_KC);   // in flight during this chunk's products
#pragma unroll 4
        for (int k = 0; k < S2_KC; ++k) {
            float qr[RI], kr[CJ];
#pragma unroll
            for (int m = 0; m < RI / 4; ++m) {
                const float4 a = *reinterpret_cast<const float4*>(&Qs[k][ty * RI + 4 * m]);
                qr[4 * m] = a.x; qr[4 * m + 1] = a.y; qr[4 * m + 2] = a.z; qr[4 * m + 3] = a.w;
            }
#pragma unroll
            for (int g = 0; g < CJ / 4; ++g) {
                const float4 b = *reinterpret_cast<const float4*>(&Ks[k][g * 64 + tx * 4]);
                kr[4 * g] = b.x; kr[4 * g + 1] = b.y; kr[4 * g + 2] = b.z; kr[4 * g + 3] = b.w;
            }
#pragma unroll
            for (int i = 0; i < RI; ++i)
#pragma unroll
                for (int j = 0; j < CJ; ++j) acc[i][j] = fmaf(qr[i], kr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int qi = 0; qi < RI / 4; ++qi) {
        const int64_t q = q0 + ty * (RI / 4) + qi;
        if (q >= nq) continue;
        const int64_t n_bid = steps[q * kStepCount + kStepNBid];
#pragma unroll
        for (int j = 0; j < CJ; ++j) {
            const int64_t b = b0 + (j >> 2) * 64 + tx * 4 + (j & 3);
            if (b >= n_bid || b >= max_blocks) continue;
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = acc[qi * 4 + h][j];
                sc += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = sc;
        }
    }
}

// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
#ifndef SLENDER_TK_T
#define SLENDER_TK_T 1024   // gfx1151 (Strix Halo) refuses a 1,024-thread dispatch at 158 VGPRs: CMake sets 512 there
#endif
constexpr int TK_T = SLENDER_TK_T;
constexpr int TK_PER = 33 * 1024 / TK_T;   // the same reach (4 * 1024 * 33 cells) at any block size
#if defined(__HIPCC__)
// AMD (RDNA, wave32): a 1,024-thread block may use 192 VGPRs per lane, so the keys of 66 blocks per thread fit - contexts
// up to 4 * 1024 * 66 = 270,336 cells (the 262,144 --max-context) keep the register kernel. When TK_T < 1024 (512 on
// gfx1151), cap TK_PER_MAX at TK_PER (66) so block_topk_reg_kernel avoids a 132-VGPR blowup and falls back to the wide
// kernel beyond 4 * 512 * 66 cells. NVIDIA's 64 registers per thread at 1,024 threads allow only TK_PER.
constexpr int TK_PER_MAX = (TK_T == 1024) ? (66 * 1024 / TK_T) : TK_PER;
#else
constexpr int TK_PER_MAX = TK_PER;
#endif

__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < TK_T / 32 ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

template <int PER>
__global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* __restrict__ scores,
                                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                                              int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= PER (the caller checks)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        // the digit: the first bin from the top where the count above reaches `width` (bin 0 when none of 255..1
        // does).  Threads 0-255 (warps 0-7) prefix-sum the 256 bins in descending order instead of one thread
        // walking them: the same digit and count above.
        int v = 0, x = 0;
        if (t < 256) {
            v = hist[0][255 - t];
            x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            if (lane == 31) s_warp[warp] = x;
        }
        __syncthreads();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = 255 - t;
                s_above = before;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
// campaign3: also compiled on HIP (gfx11: plain shared/atomic code, no sm_90 features; the dispatch still needs
// reach > fit, i.e. the deep contexts where the ref radix was the only option on AMD).
#if !defined(__HIPCC__)
// 512-thread warp-striped coalesced register top-k with __match_any_sync histogram dedup (100% bit-exact to
// block_topk_kernel): 16 KB SMEM histogram, 0 spills, 2-3 CTAs/SM for PER=8/16/24/32.
template <int PER, int MIN_BLK>
__global__ void __launch_bounds__(512, MIN_BLK)
block_topk_reg512_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                         int64_t cap, int32_t* __restrict__ ids) {
    constexpr int NT = 512;
    constexpr int NWARPS = NT / 32;
    __shared__ int hist[NWARPS][256];
    __shared__ int s_warp[33];
    __shared__ int s_eq[NWARPS];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += NT) out[j] = j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int nb = n_bid + 1;
    const int w_tail = n_kv - n_bid * R;
    const int per = (nb + NT - 1) / NT;
    const int w0 = warp * (32 * per);
    const int w1 = (w0 + 32 * per < nb) ? (w0 + 32 * per) : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        key[j] = (b < w1) ? order_key(sc[b]) : 0u;
    }
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int bin = lane; bin < 256; bin += 32) hist[warp][bin] = 0;
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (w0 + j * 32 >= w1) break;
            const int b = w0 + j * 32 + lane;
            const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            const int bin = (w > 0 && (key[j] & hi_mask) == (prefix & hi_mask)) ? (int) ((key[j] >> shift) & 255u) : -1;
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hist[warp][bin], __popc(same) * R);
            if (bin >= 0 && b == n_bid) atomicAdd(&hist[warp][bin], w_tail - R);
#else
            if (w > 0 && (key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255u], w);
#endif
        }
        __syncthreads();
        if (t < 256) {
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < NWARPS; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        int v = 0, x = 0;
        if (t < 256) {
            v = hist[0][255 - t];
            x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            if (lane == 31) s_warp[warp] = x;
        }
        __syncthreads();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = 255 - t;
                s_above = before;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_warp[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < NWARPS; ++w2) {
            const int g2 = s_warp[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_warp[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_warp[warp], run_eq = s_eq[warp];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
        const int my_gt = (w && key[j] > thr) ? w : 0;
        const int my_eq = (w && key[j] == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = b * R + c;
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

// 2-pass coalesced float4 12-bit radix + SMEM candidate-resolve top-k (100% bit-exact to block_topk_kernel):
// Pass 0: aligned float4 LDG.E.128 stream into 4096-bin 12-bit histogram + parallel warp/block descending scan.
// Pass 1: L2-cached aligned float4 stream compacting >d0 and ==d0 into SMEM, pure-SMEM 20-bit threshold resolve,
// exact lowest-index tie-break, SMEM bitonic sort, and ascending emit. Exact streaming fallback on degenerate inputs.
constexpr int W2_T = 512;
constexpr int W2_WARPS = W2_T / 32;
constexpr int W2_BINS = 4096;
constexpr int W2_MAX_CAND = 2048;
constexpr int W2_MAX_WIN = 1024;

union W2Smem {
    int hist[W2_BINS];                 // 16,384 B (Pass 0)
    struct {
        uint32_t ckey[W2_MAX_CAND];    //  8,192 B (Pass 1+)
        int32_t  cidx[W2_MAX_CAND];    //  8,192 B (Pass 1+)
    } c;
};

__device__ __forceinline__ void w2_bitonic_sort_u32(uint32_t* arr, int n_pow2, int t, int nt) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n_pow2; i += nt) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = arr[i], b = arr[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((a > b) == asc) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(W2_T, 2)
block_topk_wide_v2_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                          int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) W2Smem U;
    __shared__ uint32_t s_win[W2_MAX_WIN];   //  4,096 B
    __shared__ int s_h2[256];                //  1,024 B
    __shared__ int s_wscan[W2_WARPS];        //     64 B
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += W2_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int w_tail = (int) (n_kv - n_bid * R);
    const int64_t nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };

    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    int64_t lead = (int64_t) (((16u - (unsigned) (addr & 15u)) >> 2) & 3u);
    if (lead > nb_valid) lead = nb_valid;
    const int64_t n4 = (nb_valid - lead) >> 2;
    const int64_t tail0 = lead + (n4 << 2);
    const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);

#pragma unroll
    for (int i = t; i < W2_BINS; i += W2_T) U.hist[i] = 0;
    __syncthreads();

    if (t < lead) atomicAdd(&U.hist[order_key(sc[t]) >> 20], R);
    for (int64_t i = t; i < n4; i += W2_T) {
        const float4 v = sc4[i];
        atomicAdd(&U.hist[order_key(v.x) >> 20], R);
        atomicAdd(&U.hist[order_key(v.y) >> 20], R);
        atomicAdd(&U.hist[order_key(v.z) >> 20], R);
        atomicAdd(&U.hist[order_key(v.w) >> 20], R);
    }
    if (tail0 + t < nb_valid) atomicAdd(&U.hist[order_key(sc[tail0 + t]) >> 20], R);
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&U.hist[order_key(sc[n_bid]) >> 20], w_tail - R);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (W2_BINS - 1) - 8 * t;
#pragma unroll
    for (int j = 0; j < 8; ++j) local += U.hist[base_desc - j];
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < W2_WARPS; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == W2_T - 1)) {
        int cum = before_t;
        int found = base_desc - 7;
        int found_before = cum;
        int found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) {
                found = bin;
                found_before = cum;
                found_cnt = cnt;
                break;
            }
            cum += cnt;
        }
        s_d0 = found;
        s_above0 = found_before;
        s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    bool fast_ok = (width <= 2048) && (eq0 <= W2_MAX_CAND * R);
    if (fast_ok) {
        if (t == 0) { s_n_gt = 0; s_n_cand = 0; s_n_eq = 0; }
        __syncthreads();

        auto push_item = [&](int64_t b, float val) {
            const uint32_t k = order_key(val);
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else if (hi == d0) {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < W2_MAX_CAND) {
                    U.c.ckey[p] = k;
                    U.c.cidx[p] = (int32_t) b;
                }
            }
        };

        if (t < lead) push_item(t, sc[t]);
        for (int64_t i = t; i < n4; i += W2_T) {
            const float4 v = sc4[i];
            const int64_t b = lead + (i << 2);
            push_item(b + 0, v.x);
            push_item(b + 1, v.y);
            push_item(b + 2, v.z);
            push_item(b + 3, v.w);
        }
        if (tail0 + t < nb_valid) push_item(tail0 + t, sc[tail0 + t]);
        __syncthreads();

        const int n_cand = s_n_cand;
        if (n_cand <= W2_MAX_CAND && s_n_gt <= W2_MAX_WIN) {
            uint32_t prefix = d0 << 20;
            int above = above0;
            const int shifts[3] = {12, 4, 0};
            const uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
            const uint32_t hi_masks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = shifts[pass];
                const uint32_t mk = masks[pass];
                const uint32_t hmk = hi_masks[pass];
                if (t < 256) s_h2[t] = 0;
                __syncthreads();
                for (int i = t; i < n_cand; i += W2_T) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], weight(U.c.cidx[i]));
                }
                __syncthreads();
                int rbin = 0, v = 0, sx = 0;
                if (t < 256) {
                    rbin = 255 - t;
                    v = s_h2[rbin];
                    sx = v;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int sy = __shfl_up_sync(0xffffffffu, sx, o);
                        if (lane >= o) sx += sy;
                    }
                    if (lane == 31) s_wscan[warp] = sx;
                }
                __syncthreads();
                if (t < 256) {
                    int inc = sx;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) {
                        if (w2 < warp) inc += s_wscan[w2];
                    }
                    const int bef = above + inc - v;
                    if (bef < width && (above + inc >= width || t == 255)) {
                        s_digit = rbin;
                        s_above = bef;
                    }
                }
                __syncthreads();
                prefix |= ((uint32_t) s_digit << sh);
                above = s_above;
            }

            const uint32_t thr = prefix;
            const int eq_budget = width - above;
            for (int i = t; i < n_cand; i += W2_T) {
                const uint32_t k = U.c.ckey[i];
                if (k > thr) {
                    const int p = atomicAdd(&s_n_gt, 1);
                    if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) U.c.cidx[i] << 3) | (uint32_t) weight(U.c.cidx[i]);
                } else if (k == thr) {
                    atomicAdd(&s_n_eq, 1);
                }
            }
            __syncthreads();

            const int n_gt_all = s_n_gt;
            const int n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= W2_MAX_WIN) {
                if (n_eq_all == 1 && eq_budget > 0) {
                    for (int i = t; i < n_cand; i += W2_T) {
                        if (U.c.ckey[i] == thr) {
                            const int32_t b = U.c.cidx[i];
                            const int w = weight(b);
                            const int tk = eq_budget < w ? eq_budget : w;
                            s_win[n_gt_all] = ((uint32_t) b << 3) | (uint32_t) tk;
                        }
                    }
                    __syncthreads();
                    if (t == 0) s_n_gt = n_gt_all + 1;
                    __syncthreads();
                } else if (n_eq_all > 1 && eq_budget > 0) {
                    if (t == 0) s_n_eq = 0;
                    __syncthreads();
                    for (int i = t; i < n_cand; i += W2_T) {
                        if (U.c.ckey[i] == thr) {
                            const int p = atomicAdd(&s_n_eq, 1);
                            const int32_t b = U.c.cidx[i];
                            s_win[n_gt_all + p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
                        }
                    }
                    __syncthreads();
                    int eq_p2 = 1;
                    while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += W2_T) {
                        U.c.ckey[i] = (i < n_eq_all) ? s_win[n_gt_all + i] : 0xffffffffu;
                    }
                    __syncthreads();
                    w2_bitonic_sort_u32(U.c.ckey, eq_p2, t, W2_T);
                    if (t == 0) {
                        int rem = eq_budget;
                        int added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t entry = U.c.ckey[i];
                            const int w = (int) (entry & 7u);
                            const int tk = rem < w ? rem : w;
                            s_win[n_gt_all + added] = (entry & ~7u) | (uint32_t) tk;
                            rem -= tk;
                            ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    __syncthreads();
                }

                const int n_win = s_n_gt;
                int win_p2 = 1;
                while (win_p2 < n_win) win_p2 <<= 1;
                if (win_p2 < 2) win_p2 = 2;
                for (int i = n_win + t; i < win_p2; i += W2_T) s_win[i] = 0xffffffffu;
                __syncthreads();
                w2_bitonic_sort_u32(s_win, win_p2, t, W2_T);

                int c0 = (t < n_win) ? (int) (s_win[t] & 7u) : 0;
                int c1 = (t + W2_T < n_win) ? (int) (s_win[t + W2_T] & 7u) : 0;
                int p0 = c0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, p0, o);
                    if (lane >= o) p0 += y;
                }
                if (lane == 31) s_wscan[warp] = p0;
                __syncthreads();
                int wp0 = 0;
#pragma unroll
                for (int w2 = 0; w2 < W2_WARPS; ++w2) {
                    if (w2 < warp) wp0 += s_wscan[w2];
                }
                const int off0 = wp0 + p0 - c0;
                const int tot0 = wp0 + p0;
                if (t == W2_T - 1) s_above = tot0;
                __syncthreads();
                const int base1 = s_above;
                if (t < n_win) {
                    const int32_t b = (int32_t) (s_win[t] >> 3);
                    for (int c = 0; c < c0; ++c) out[off0 + c] = b * R + c;
                }
                if (n_win > W2_T) {
                    int p1 = c1;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p1, o);
                        if (lane >= o) p1 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p1;
                    __syncthreads();
                    int wp1 = 0;
#pragma unroll
                    for (int w2 = 0; w2 < W2_WARPS; ++w2) {
                        if (w2 < warp) wp1 += s_wscan[w2];
                    }
                    const int off1 = base1 + wp1 + p1 - c1;
                    if (t + W2_T < n_win) {
                        const int32_t b = (int32_t) (s_win[t + W2_T] >> 3);
                        for (int c = 0; c < c1; ++c) out[off1 + c] = b * R + c;
                    }
                }
                return;
            }
        }
    }

    // Exact streaming fallback for degenerate distributions
    uint32_t prefix = d0 << 20;
    int above = above0;
    const int f_shifts[3] = {12, 4, 0};
    const uint32_t f_masks[3] = {0xffu, 0xffu, 0x0fu};
    const uint32_t f_hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = f_shifts[pass];
        const uint32_t mk = f_masks[pass];
        const uint32_t hmk = f_hmasks[pass];
        if (t < 256) s_h2[t] = 0;
        __syncthreads();
        for (int64_t b = t; b < nb_valid; b += W2_T) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], weight(b));
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = (int) mk;
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << sh);
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int64_t per = (nb_valid + W2_T - 1) / W2_T;
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb_valid && b < w0 + 32 * per; b += 32) {
        const uint32_t k = order_key(sc[b]);
        const int w = weight(b);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_h2[warp] = gt; s_h2[32 + warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < W2_WARPS; ++w2) {
            const int g2 = s_h2[w2], e2 = s_h2[32 + w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_h2[w2] = sb;
            s_h2[32 + w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_h2[warp], run_eq = s_h2[32 + warp];
    for (int64_t r0 = w0; r0 < nb_valid && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb_valid ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}
#endif   // !__HIPCC__

constexpr int TS_MAXQ = 4096;
__device__ int g_tk_fail[TS_MAXQ];   // block_topk_sample_kernel: 1 = the query is block_topk_wide_kernel<true>'s
template <bool ONLY_FAILED = false>
__global__ void __launch_bounds__(TK_T) block_topk_wide_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids) {
    if (ONLY_FAILED && !g_tk_fail[blockIdx.x]) return;
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int sum = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {                                     // per warp: the selected cells and the tied cells before it
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                               // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}


// Block scores with every key block read ONCE for all of a call's queries (block_scores_kernel's grid is
// (max_blocks / 8) x nq: ~24,600 mostly-idle blocks per layer at a decode window, each key re-read per query).  A fixed
// grid strides over the blocks; per (block, query) the same arithmetic in the same order as block_scores_kernel.
// qsa_block_scores takes it for every call without an active-block count and at most MQ queries: the captured decode
// window, the uncaptured decode, and prefill's pooled16 call.
constexpr int MQ = 8;
template <bool FP16 = false>
__device__ __forceinline__ void block_scores_multi_body(const float* __restrict__ pooled,
                                                        const float* __restrict__ dead,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
                                                        float* __restrict__ out, bool early_exit,
                                                        const QsaScoreRows& srow) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    if (!early_exit)
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        // (#783, stuchapin909) a CTA whose first block is past the batch's largest n_bid has no work: the grid is a
        // fixed 256 CTAs and a decode window reaches only a few of them, so those return before staging the queries.
        // Every thread of the CTA takes the same branch (top and blockIdx are CTA-uniform), so the barrier is safe.
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        // srow.n > 0: each query reads its own sequence's keys; else one set of keys for every query
        const bool own = srow.n > 0;
        const float4 kp = own ? float4{} : load_pooled_f4<FP16>(pooled, b, lane);
        const float4 kd = own ? float4{} : *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = !own ? ((b == n_bid) ? kd : kp)
                            : (b == n_bid) ? *reinterpret_cast<const float4*>(srow.dead[qi] + lane * 4)
                                           : load_pooled_f4<FP16>(srow.pooled[qi], b, lane);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                d = qsa_warp_sum32(d);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

template <bool FP16 = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_multi_kernel(const float* __restrict__ pooled,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int nq,
                                                                              int64_t max_blocks, float* __restrict__ out,
                                                                              bool early_exit, QsaScoreRows srow = {}) {
    block_scores_multi_body<FP16>(pooled, dead, q_idx, steps, nq, max_blocks, out, early_exit, srow);
}

// Queries of different slots, each with its own indexer keys: blockIdx.y is the query, and its CTAs run exactly the
// single-query call of block_scores_multi_kernel (qsa_block_scores_slots).
struct ScoreSlotKeys {
    const float* pooled[MQ];
    const float* dead[MQ];
};
template <bool FP16 = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slots_kernel(ScoreSlotKeys keys,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps,
                                                                              int64_t max_blocks, float* __restrict__ out,
                                                                              bool early_exit) {
    const unsigned z = blockIdx.y;
    // the slot's pointers picked by unrolled selects: indexing the argument array by z would copy it to local memory
    const float* pooled = keys.pooled[0];
    const float* dead = keys.dead[0];
#pragma unroll
    for (unsigned i = 1; i < MQ; ++i)
        if (z == i) { pooled = keys.pooled[i]; dead = keys.dead[i]; }
    block_scores_multi_body<FP16>(pooled, dead, q_idx + (size_t) z * IDX_HEADS * IDX_DIM,
                                  steps + (size_t) z * kStepCount, 1, max_blocks, out + (size_t) z * max_blocks, early_exit,
                                  QsaScoreRows{});
}

// QSAROWS (docs/QSAROWS.md, SLENDER_QSA_ROWS=1): block_scores_multi_kernel's work for NQ <= 4 queries with less issue
// pressure per (block, query).  nsys of a 131k decode window (RTX 2080 Ti + RTX 3060): the multi kernel costs ~20 us more a
// call for every row of the window on both cards - per (block, query) it reads the four query slices from shared memory
// (4 x LDS.128) and reduces each head's lane products with its own five shuffles (20 a block and query), and those two
// pipes bound it, not the key reads (the keys are read once for all the queries, as there).  Here (1) the lane's slices
// of the NQ queries (4 heads x 4 floats each) live in registers for the whole kernel, (2) the four heads' lane products
// are reduce-scattered with warp_sum's pairing (xor 16, 8, then 4, 2, 1: six shuffles for the four heads) and gathered
// to lane 0 in head order (three more).  Every sum adds the same two operands as block_scores_kernel's warp_sum at the
// same level (float add commutes), the dot expression is the same text in the same file, the relu-and-add runs over the
// heads in the same order: the same score bits.  The tail block and the +1e9 are as in the multi kernel.
template <int NQ, bool FP16 = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_kernel(const float* __restrict__ pooled,
                                                                             const float* __restrict__ dead,
                                                                             const float* __restrict__ q_idx,
                                                                             const int32_t* __restrict__ steps, int nq,
                                                                             int64_t max_blocks, float* __restrict__ out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;   // the multi kernel's early exit (CTA-uniform)
    const int lane = threadIdx.x & 31;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = qi < nq ? *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = load_pooled_f4<FP16>(pooled, b, lane);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            // reduce-scatter: after xor 16 the lane keeps heads {0,1} (bit 4 clear) or {2,3}; after xor 8 one head
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + qsa_dpp_xor_f32<16>(hi16 ? d[i] : d[i + 2]);
            float r = (hi8 ? r2[1] : r2[0]) + qsa_dpp_xor_f32<8>(hi8 ? r2[0] : r2[1]);
            r += qsa_dpp_xor_f32<4>(r);
            r += qsa_dpp_xor_f32<2>(r);
            r += qsa_dpp_xor_f32<1>(r);
            // lane 8h holds head h's full sum: gather to lane 0 and add the relus in head order, as the warp kernel
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

#if defined(__HIPCC__)
// Optional gfx1100 port of PR1825 (14bf3215): same FP32 expression and reduction tree.
// Decode and the original top-k stay unchanged. No additional persistent weight/state allocation.
constexpr int TS_Q = 64;     // queries per CTA (8 per wave, four lanes per query)
constexpr int TS_KB = 32;    // key blocks per shared-memory tile
constexpr int TS_BR = 512;   // key blocks per CTA

__device__ __forceinline__ float ts_part(const float4 k4, const float4 q4) {
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;   // block_scores_kernel's per-lane expression
}

__global__ void __launch_bounds__(256, 1) block_scores_thread_kernel(const float* __restrict__ pooled,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps, int64_t nq,
                                                                    int64_t max_blocks, int64_t reach,
                                                                    float* __restrict__ out) {
    __shared__ __align__(16) float4 ks[TS_KB][IDX_DIM / 4];
    __shared__ float so[TS_Q][TS_KB + 1];
    __shared__ int64_t s_nbid[TS_Q];
    // Four lanes per query, lane j (0..3) one quarter of the tree for all four heads: the partials c[j] of lane 0's
    // xor-shuffle sum combine groups j, j+16, j+8, j+24, j+4, j+20, j+12, j+28, and only then do the quarters meet
    // (c0 + c2, c1 + c3, then their sum) - two shuffles here.  A key load now feeds four heads: four times fewer
    // shared-memory loads per FMA. The MIO-pipe motivation was measured by PR1825 on NVIDIA.
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    const int t = threadIdx.x, lane = t & 31;
    const int ql = (t >> 5) * 8 + (lane >> 2), j4 = lane & 3;   // this lane's query (in the CTA) and quarter
    const int64_t q0 = (int64_t) blockIdx.y * TS_Q, qi = q0 + ql;
    if (t < TS_Q) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : -1;
    float4 qv[IDX_HEADS][8];
    {
        const float4* src = reinterpret_cast<const float4*>(q_idx + (qi < nq ? qi : 0) * IDX_HEADS * IDX_DIM);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 8; ++m) qv[h][m] = src[h * (IDX_DIM / 4) + j4 + QG[m]];
    }
    __syncthreads();
    int64_t top = -1;   // the largest n_bid of the CTA's queries: blocks at or past it are never written here
    for (int i = 0; i < TS_Q; ++i) top = s_nbid[i] > top ? s_nbid[i] : top;
    const int64_t b_lo = (int64_t) blockIdx.x * TS_BR;
    int64_t b_hi = b_lo + TS_BR;
    if (b_hi > reach) b_hi = reach;
    if (b_hi > top) b_hi = top;
    if (b_hi > max_blocks) b_hi = max_blocks;
    for (int64_t b0 = b_lo; b0 < b_hi; b0 += TS_KB) {
        const int nb = (int) (b_hi - b0 < TS_KB ? b_hi - b0 : TS_KB);
        __syncthreads();   // the previous tile's reads of ks and so are done
        for (int i = t; i < nb * (IDX_DIM / 4); i += blockDim.x)
            ks[i / (IDX_DIM / 4)][i % (IDX_DIM / 4)] = reinterpret_cast<const float4*>(pooled + (b0 + i / (IDX_DIM / 4)) * IDX_DIM)[i % (IDX_DIM / 4)];
        __syncthreads();
        for (int j = 0; j < nb; ++j) {
            float4 kk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) kk[m] = ks[j][j4 + QG[m]];
            float e[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float c = ((ts_part(kk[0], qv[h][0]) + ts_part(kk[1], qv[h][1])) +
                                 (ts_part(kk[2], qv[h][2]) + ts_part(kk[3], qv[h][3]))) +
                                ((ts_part(kk[4], qv[h][4]) + ts_part(kk[5], qv[h][5])) +
                                 (ts_part(kk[6], qv[h][6]) + ts_part(kk[7], qv[h][7])));
                const float d = c + qsa_dpp_xor_f32<2>(c);   // lane 0: c0 + c2, lane 1: c1 + c3
                e[h] = d + qsa_dpp_xor_f32<1>(d);            // lane 0: (c0 + c2) + (c1 + c3)
            }
            if (j4 == 0) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) score += e[h] > 0.0f ? e[h] : 0.0f;
                so[ql][j] = score;
            }
        }
        __syncthreads();
        for (int i = t; i < TS_Q * nb; i += blockDim.x) {
            const int q = i / nb, j = i % nb;
            if (b0 + j < s_nbid[q]) out[(q0 + q) * max_blocks + b0 + j] = so[q][j];
        }
    }
}

// The exact scorer runs on gfx1100 (the PR's own card) when SLENDER_SCORES_THREAD=1, and on gfx12 (RDNA4) unless SLENDER_SCORES_THREAD=0:
// there it is bitwise equal to the warp scorer on an R9700 (qsa_scores_gfx1100_parity --full, 35 cases; exact_pp residual dumps at 70K and
// 131K tokens) and 3.6-4.4x faster in the scorer stage, +8% (131K) to +15% (230K) on a prompt read.  Other wave32 parts have no measurement.
// Returns 0 (not offered), 1 (gfx1100: only on request), 2 (gfx12: the default).
int scores_thread_arch() {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) { cudaGetLastError(); return 0; }
    static thread_local int cached_device = -1;
    static thread_local int arch = 0;
    if (device != cached_device) {
        cudaDeviceProp properties{};
        arch = 0;
        if (cudaGetDeviceProperties(&properties, device) == cudaSuccess)
            arch = gfx_arch_is_gfx12(properties.gcnArchName) ? 2 : gfx_arch_is(properties.gcnArchName, "gfx1100") ? 1 : 0;
        cached_device = device;
        cudaGetLastError();
    }
    return arch;
}
#endif

#if !defined(__HIPCC__)
// ---- prompt calls on cards without the tensor-core scorer (Turing): block_scores_kernel's scores, BITWISE, with a
// thread per (query, head) instead of a warp per (query, block).  There a warp spends 20 shuffles and five 512-byte
// loads per score; here a lane holds its query head (128 floats) in registers, every lane of the warp reads the same
// key from shared memory (a broadcast), and the 4-value partials are added in the tree lane 0 of the xor-shuffle sum
// computes: partial g covers values 4g..4g+3, level o adds g and g + o.  Float addition is commutative, so the same
// pairs in the same tree give the same bits.  The heads are then summed 0..3 from 0.0f as there.  Blocks < n_bid only:
// the tail block n_bid (the `dead` key, +1e9) is block_scores_tail_kernel's.
constexpr int TS_Q = 64;     // queries per CTA (8 per warp, a lane per query head)
constexpr int TS_KB = 32;    // key blocks per shared-memory tile
constexpr int TS_BR = 512;   // key blocks per CTA

__device__ __forceinline__ float ts_part(const float4 k4, const float4 q4) {
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;   // block_scores_kernel's per-lane expression
}

__global__ void __launch_bounds__(256, 1) block_scores_thread_kernel(const float* __restrict__ pooled,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps, int64_t nq,
                                                                    int64_t max_blocks, int64_t reach,
                                                                    float* __restrict__ out) {
    __shared__ __align__(16) float4 ks[TS_KB][IDX_DIM / 4];
    __shared__ float so[TS_Q][TS_KB + 1];
    __shared__ int64_t s_nbid[TS_Q];
    // Four lanes per query, lane j (0..3) one quarter of the tree for all four heads: the partials c[j] of lane 0's
    // xor-shuffle sum combine groups j, j+16, j+8, j+24, j+4, j+20, j+12, j+28, and only then do the quarters meet
    // (c0 + c2, c1 + c3, then their sum) - two shuffles here.  A key load now feeds four heads: four times fewer
    // shared-memory loads per FMA (the kernel was bound by the MIO pipe, ncu: mio_throttle first).
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    const int t = threadIdx.x, lane = t & 31;
    const int ql = (t >> 5) * 8 + (lane >> 2), j4 = lane & 3;   // this lane's query (in the CTA) and quarter
    const int64_t q0 = (int64_t) blockIdx.y * TS_Q, qi = q0 + ql;
    if (t < TS_Q) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : -1;
    float4 qv[IDX_HEADS][8];
    {
        const float4* src = reinterpret_cast<const float4*>(q_idx + (qi < nq ? qi : 0) * IDX_HEADS * IDX_DIM);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 8; ++m) qv[h][m] = src[h * (IDX_DIM / 4) + j4 + QG[m]];
    }
    __syncthreads();
    int64_t top = -1;   // the largest n_bid of the CTA's queries: blocks at or past it are never written here
    for (int i = 0; i < TS_Q; ++i) top = s_nbid[i] > top ? s_nbid[i] : top;
    const int64_t b_lo = (int64_t) blockIdx.x * TS_BR;
    int64_t b_hi = b_lo + TS_BR;
    if (b_hi > reach) b_hi = reach;
    if (b_hi > top) b_hi = top;
    if (b_hi > max_blocks) b_hi = max_blocks;
    for (int64_t b0 = b_lo; b0 < b_hi; b0 += TS_KB) {
        const int nb = (int) (b_hi - b0 < TS_KB ? b_hi - b0 : TS_KB);
        __syncthreads();   // the previous tile's reads of ks and so are done
        for (int i = t; i < nb * (IDX_DIM / 4); i += blockDim.x)
            ks[i / (IDX_DIM / 4)][i % (IDX_DIM / 4)] = reinterpret_cast<const float4*>(pooled + (b0 + i / (IDX_DIM / 4)) * IDX_DIM)[i % (IDX_DIM / 4)];
        __syncthreads();
        for (int j = 0; j < nb; ++j) {
            float4 kk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) kk[m] = ks[j][j4 + QG[m]];
            float e[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float c = ((ts_part(kk[0], qv[h][0]) + ts_part(kk[1], qv[h][1])) +
                                 (ts_part(kk[2], qv[h][2]) + ts_part(kk[3], qv[h][3]))) +
                                ((ts_part(kk[4], qv[h][4]) + ts_part(kk[5], qv[h][5])) +
                                 (ts_part(kk[6], qv[h][6]) + ts_part(kk[7], qv[h][7])));
                const float d = c + qsa_dpp_xor_f32<2>(c);   // lane 0: c0 + c2, lane 1: c1 + c3
                e[h] = d + qsa_dpp_xor_f32<1>(d);            // lane 0: (c0 + c2) + (c1 + c3)
            }
            if (j4 == 0) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) score += e[h] > 0.0f ? e[h] : 0.0f;
                so[ql][j] = score;
            }
        }
        __syncthreads();
        for (int i = t; i < TS_Q * nb; i += blockDim.x) {
            const int q = i / nb, j = i % nb;
            if (b0 + j < s_nbid[q]) out[(q0 + q) * max_blocks + b0 + j] = so[q][j];
        }
    }
}
#endif

#if !defined(__HIPCC__)
// ---- the decode top-k on a thread-block cluster (sm_90+; S19).  One CTA per query (block_topk_reg_kernel, or
// block_topk_kernel above 33,792 blocks: a --max-context over ~135K) makes four radix passes and two scans over up to
// 65,538 blocks on ONE SM while the rest of the GPU idles - a decode window has 1-5 queries.  Here a cluster of CL_N
// CTAs shares a query: CTA r holds the keys of blocks [r * per, (r + 1) * per) in shared memory, builds the digit
// histogram of its keys, and PUSHES it into slot r of every CTA's `hin` (distributed shared memory); after one cluster
// barrier each CTA sums the CL_N slots itself, so all of them take the same digit.  The emit pass needs each CTA's
// cells above / at the threshold: pushed the same way, then each CTA offsets its own by the ranks before it.
// RTX 5070, per call at capacity = context (decode_cluster_parity --bench): 21.9 -> 15.6 us at 32K, 58 -> 18 at 128K,
// 200 -> 22 at 262K (the one-CTA kernels' digit search was serial, too: one thread over 256 bins per pass).
//
// IDENTICAL IDS, by construction rather than by luck: the threshold thr (the width-th largest key, cells counted with
// their weights) and `above` (cells with a larger key) are pure functions of the multiset of (key, weight) - integer
// histograms, summed in any order - and the digit rule is block_topk_kernel's, written as a scan (the largest digit d
// whose cells at or above it reach `need`; 0 when none). The cells emitted are then fixed: every cell of a block with
// key > thr, and the first eq_budget = width - above cells at thr in ascending order (a block at thr may be cut),
// written in ascending cell order. Position of a thread's first cell = (cells above thr before it) + min(cells at thr
// before it, eq_budget): the telescoped sum of the reference's per-thread clamp. NaN keys are 0 (order_key) as there.
//
// Barriers: barrier.cluster arrive / wait (each CTA's threads all take part; it also orders the CTA's own shared
// memory, so it doubles as __syncthreads). Phase 0 is a relaxed arrive at entry, waited before the first remote store
// (a CTA's shared memory exists once it runs). Pushes go out before the arrive that releases them, and nothing reads
// another CTA's memory after the last wait - so a CTA may exit without a closing barrier (a wait counts the threads
// that have not exited). `hin` alternates by pass parity: CTA x reads slot buffer p&1 in pass p before arriving at
// pass p+1's barrier, and nobody writes buffer p&1 again (pass p+2) before waiting on that barrier.
constexpr int CL_N = 8;        // CTAs per query (the portable cluster size)
constexpr int CL_T = 1024;     // threads per CTA
constexpr int CL_MAXQ = 16;    // larger calls (prefill sub-batches) fill the GPU with one CTA per query already
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SLENDER_SEL_CLUSTER 1
#else
#define SLENDER_SEL_CLUSTER 0   // an older target's code is a trap; qsa_block_topk_cluster never launches it there
#endif

#if SLENDER_SEL_CLUSTER
__device__ __forceinline__ void cl_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename T> __device__ __forceinline__ T* cl_map(T* p, unsigned rank) {   // p in CTA `rank`'s shared memory
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<T*>(o);
}
// exclusive block scan of a 64-bit value over CL_T threads; `total` = the CTA's sum
__device__ __forceinline__ unsigned long long cl_excl_scan64(unsigned long long v, unsigned long long* s_warp,
                                                             unsigned long long& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long w = s_warp[lane];
        unsigned long long z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    total = s_warp[32];
    return s_warp[warp] + x - v;
}
#endif

// grid (CL_N, nq), cluster (CL_N, 1, 1), CL_T threads, dynamic shared memory: ceil(max_blocks / CL_N) keys
__global__ void __launch_bounds__(CL_T) block_topk_cluster_kernel(const float* __restrict__ scores,
                                                                  const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                  int64_t cap, int32_t* __restrict__ ids) {
#if SLENDER_SEL_CLUSTER
    extern __shared__ uint32_t keys[];                  // this CTA's blocks' keys
    __shared__ __align__(16) int hin[2][CL_N][256];     // the cluster's histograms, slot = the pushing rank
    __shared__ __align__(16) int hloc[2][256];          // this CTA's histogram
    __shared__ unsigned long long cnt[CL_N];            // per rank: its cells above thr (low 32 bits) and at it (high)
    __shared__ unsigned long long s_warp[33];
    __shared__ uint32_t s_prefix;
    __shared__ int s_above;
    const unsigned rank = cl_rank();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    cl_arrive_relaxed();                                // phase 0: this CTA runs
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {                                // the identity, split over the cluster; no remote access
        for (int64_t j = (int64_t) rank * CL_T + t; j < n_kv; j += (int64_t) CL_N * CL_T) out[j] = (int32_t) j;
        return;
    }
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    const int wtail = (int) (n_kv - n_bid * R);
    const int64_t nbe = n_bid + (wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + CL_N - 1) / CL_N;       // <= ceil(max_blocks / CL_N), the keys the host sized
    const int64_t lo = (int64_t) rank * per < nbe ? (int64_t) rank * per : nbe;
    const int64_t hi = lo + per < nbe ? lo + per : nbe;
    const int n = (int) (hi - lo);
    const int tail_i = (wtail > 0 && n_bid >= lo && n_bid < hi) ? (int) (n_bid - lo) : -1;
    const float* sc = scores + qi * max_blocks + lo;
    for (int i = t; i < n; i += CL_T) keys[i] = order_key(sc[i]);
    for (int i = t; i < 2 * 256; i += CL_T) (&hloc[0][0])[i] = 0;
    __syncthreads();
    uint32_t prefix = 0;
    int above = 0;                                      // cells strictly above the digits fixed so far
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        int* hl = hloc[pass & 1];
        // warp-aggregated: the scores share their top bits, so plain atomics would queue on a few bins
        for (int i0 = 0; i0 < n; i0 += CL_T) {
            const int i = i0 + t;
            int bin = -1;
            if (i < n) {
                const uint32_t k = keys[i];
                if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255);
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same) * R);
            if (bin >= 0 && i == tail_i) atomicAdd(&hl[bin], wtail - R);
        }
        __syncthreads();
        if (pass == 0) cl_wait();                       // phase 0 done: every CTA's shared memory is there
        for (int i = t; i < CL_N * 64; i += CL_T) {     // the histogram into slot `rank` of every CTA, as int4
            const int dst = i >> 6, c = i & 63;
            *cl_map(reinterpret_cast<int4*>(&hin[pass & 1][rank][0]) + c, (unsigned) dst) =
                reinterpret_cast<const int4*>(hl)[c];
        }
        for (int i = t; i < 256; i += CL_T) hloc[(pass + 1) & 1][i] = 0;
        cl_arrive();
        cl_wait();
        if (warp == 0) {
            // lane L owns digits 255 - 8L down to 248 - 8L; the digit holding the need-th cell from the top
            const int need = (int) width - above;
            int tot[8], part = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = 255 - 8 * lane - k;
                int v = 0;
#pragma unroll
                for (int r = 0; r < CL_N; ++r) v += hin[pass & 1][r][d];
                tot[k] = v;
                part += v;
            }
            int incl = part;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - part;
            const unsigned hit = __ballot_sync(0xffffffffu, excl < need && incl >= need);
            // no hit cannot happen (the cells total n_kv > width); the reference would then take digit 0
            const int who = hit ? __ffs(hit) - 1 : 31;
            if (lane == who) {
                int acc = excl, k = 0;
                for (; k < 7; ++k) {
                    if (acc + tot[k] >= need) break;
                    acc += tot[k];
                }
                s_prefix = prefix | ((uint32_t) (255 - 8 * lane - k) << shift);
                s_above = above + acc;
            }
        }
        __syncthreads();
        prefix = s_prefix;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;           // cells at thr that fit, lowest index first
    // each thread a contiguous run of the CTA's keys; an odd run length keeps the shared reads conflict-free
    int seg = (n + CL_T - 1) / CL_T;
    if ((seg & 1) == 0 && seg > 0) ++seg;
    const int s0 = t * seg < n ? t * seg : n, s1 = s0 + seg < n ? s0 + seg : n;
    uint32_t gt = 0, eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i], w = i == tail_i ? (uint32_t) wtail : (uint32_t) R;
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), s_warp, cta);
    if (t < CL_N) *cl_map(&cnt[rank], (unsigned) t) = cta;
    cl_arrive();
    cl_wait();
    int64_t gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int64_t) (cnt[r] & 0xffffffffu);
        eq_off += (int64_t) (cnt[r] >> 32);
    }
    const int64_t eq_before = eq_off + (int64_t) (before >> 32);
    int64_t wpos = gt_off + (int64_t) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int64_t eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i];
        const int w = i == tail_i ? wtail : R;
        const int64_t b = lo + i;
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
#else
    (void) scores; (void) steps; (void) max_blocks; (void) cap; (void) ids;
    __trap();
#endif
}
#endif  // !__HIPCC__
bool scores_multi_on() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_SCORES_MULTI"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
// SLENDER_QSA_EARLY_EXIT=0 keeps the old staging (every CTA loads the queries first); the scores are the same bits
bool scores_early_exit() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

#if !defined(__HIPCC__) && defined(SLENDER_EXPERIMENTAL_SM60)
// SLENDER_SELECT_LONG (verify.cpp): the long-context decode select, qsa_block_scores_long / qsa_block_topk_long.
// ---- decode block scores bit for bit block_scores_multi_kernel's, without its shuffles (SLENDER_SCORES_DX, default on
// 6.x, under SLENDER_SELECT_LONG).  The multi kernel gives a block to a warp and pays 5 shuffles per head per (block, query) for 4 products per
// lane: on GP100 a decode window's call costs ~88 us more per query at 300K cells.  Here lane i of warp h builds, for
// block i of a 32-block tile and indexer head h, the same 32-leaf tree as block_scores_multi_kernel's xor butterfly (lanes visited in
// 5-bit-reversed order, depth-first: the xor butterfly's association) for every query of the call at once, the key
// staged once per tile in shared memory and read by all of the queries; the relu sum over the heads then runs in the
// warp kernel's order (0 + r0 + r1 + r2 + r3) from shared memory.  Blocks < n_bid; the tail block n_bid is
// block_scores_tail_kernel's (the multi kernel's arithmetic for it).  A fixed grid strides over the tiles below the
// call's largest n_bid (capturable).
__device__ __forceinline__ int dx_lane(int j) { return (int) (__brev((unsigned) j) >> 27); }   // 5-bit reversal
constexpr int DX_NB = 32;                   // blocks per tile: one per lane
constexpr int DX_T = 32 * IDX_HEADS;        // warp h: indexer head h
constexpr int DX_KS = IDX_DIM + 4;          // a key row in shared memory (a quarter warp's 16-byte reads: 32 banks)

template <int NQ>
__global__ void __launch_bounds__(DX_T) block_scores_dx_kernel(const float* __restrict__ pooled,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               float* __restrict__ out) {
    extern __shared__ __align__(16) float dx_smem[];
    float* Ks = dx_smem;                                 // [DX_NB][DX_KS]
    float* Qs = Ks + DX_NB * DX_KS;                      // [NQ][IDX_HEADS][IDX_DIM]
    float* Ds = Qs + NQ * IDX_HEADS * IDX_DIM;           // [NQ][IDX_HEADS][DX_NB]: each head's sum, for the relu pass
    __shared__ int64_t s_nbid[NQ];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5;
    if (t < NQ) s_nbid[t] = steps[t * kStepCount + kStepNBid];
    __syncthreads();
    int64_t top = 0;
#pragma unroll
    for (int q = 0; q < NQ; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (top > max_blocks) top = max_blocks;
    if ((int64_t) blockIdx.x * DX_NB >= top) return;     // CTA-uniform
    for (int i = t; i < NQ * IDX_HEADS * IDX_DIM / 4; i += DX_T)
        reinterpret_cast<float4*>(Qs)[i] = reinterpret_cast<const float4*>(q_idx)[i];
    const float* krow = Ks + lane * DX_KS;
    // the next tile's keys in registers while this one is scored (coalesced: thread t row (t + 128 i) / 32, float4 t % 32)
    constexpr int PF = DX_NB * (IDX_DIM / 4) / DX_T;
    float4 pre[PF];
    const int64_t stride = (int64_t) gridDim.x * DX_NB;
    auto fetch = [&](int64_t tb) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int idx = t + i * DX_T, row = idx / (IDX_DIM / 4), c4 = idx % (IDX_DIM / 4);
            pre[i] = tb + row < top ? __ldg(reinterpret_cast<const float4*>(pooled + (tb + row) * IDX_DIM) + c4)
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    fetch((int64_t) blockIdx.x * DX_NB);
    for (int64_t b0 = (int64_t) blockIdx.x * DX_NB; b0 < top; b0 += stride) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int idx = t + i * DX_T, row = idx / (IDX_DIM / 4), c4 = idx % (IDX_DIM / 4);
            *reinterpret_cast<float4*>(Ks + row * DX_KS + c4 * 4) = pre[i];
        }
        __syncthreads();
        if (b0 + stride < top) fetch(b0 + stride);
        float half0[NQ], half1[NQ];
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            float l0[NQ], l1[NQ], l2[NQ];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int L = dx_lane(8 * c + jj);
                const float4 k4 = *reinterpret_cast<const float4*>(krow + L * 4);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float4 q4 = *reinterpret_cast<const float4*>(Qs + (q * IDX_HEADS + h) * IDX_DIM + L * 4);
                    const float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    // the depth-first tree over the slice's 8 leaves (pairs, quads, the octet), then the octets
                    if (jj == 0 || jj == 2 || jj == 4 || jj == 6) l0[q] = d;
                    else if (jj == 1 || jj == 5) l1[q] = l0[q] + d;
                    else if (jj == 3) l2[q] = l1[q] + (l0[q] + d);
                    else {
                        const float oct = l2[q] + (l1[q] + (l0[q] + d));
                        if (c == 0) half0[q] = oct;
                        else if (c == 1) half0[q] = half0[q] + oct;
                        else if (c == 2) half1[q] = oct;
                        else half1[q] = half1[q] + oct;
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) Ds[(q * IDX_HEADS + h) * DX_NB + lane] = half0[q] + half1[q];
        __syncthreads();                                 // also: every warp is done reading Ks before the next tile
        for (int q = h; q < NQ; q += IDX_HEADS) {
            const int64_t b = b0 + lane;
            if (b >= s_nbid[q]) continue;
            float score = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                const float d = Ds[(q * IDX_HEADS + hh) * DX_NB + lane];
                score += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = score;
        }
    }
}

// ---- the decode top-k over several CTAs per query without clusters (any CUDA card; on sm_6x by default under
// SLENDER_SELECT_LONG).  A decode
// window's 1-5 queries otherwise run one 1,024-thread CTA each (block_topk_wide_kernel past ~135K cells) on one SM
// apiece: on GP100 0.39 ms per call at 300K cells and 1.15 ms at 1M, x12 QSA layers per window.  Here each query gets
// n CTAs (a grid of n x nq), CTA r taking blocks [r * per, (r + 1) * per), and the four radix passes, the count and the
// emit are six kernels in a row on the caller's stream - capturable, no co-residency or spin waits: the kernel boundary
// is the barrier.  Exchange goes through the caller's scratch (qsa_topk_multi_scratch_ints): pass 0's histograms one
// row per CTA (plain stores), passes 1-3 summed with atomics into rows the pass-0 kernel zeroes, (prefix, above) after
// each digit, and each warp's cells above / at the threshold.  Nothing is carried from one call to the next.
// Warp w of a CTA takes the rows [w * rpw, (w + 1) * rpw) of 32 consecutive blocks (lane l block l of a row: coalesced),
// MT_U rows' loads in flight at a time; the loops stay rolled (GP100's instruction cache: a fully unrolled 33-row body
// doubled every kernel's time).
//
// IDENTICAL IDS, as block_topk_cluster_kernel's: thr (the width-th largest key, cells counted with their weights) and
// `above` are pure functions of the integer histograms whatever order they are summed in, and the digit rule is
// block_topk_kernel's (the largest digit d >= 1 whose cells at or above it reach `need`, else 0), here as a 256-thread
// scan.  The emit writes every cell of a block above thr and the first eq_budget = width - above cells at thr, ascending
// (block_topk_wide_kernel's row emit, offset by the cells of the warps and CTAs before).
constexpr int MT_T = 256;                   // threads per CTA
constexpr int MT_W = MT_T / 32;             // warps per CTA
constexpr int MT_U = 4;                     // rows of loads in flight per warp
constexpr int MT_NMAX = 32;                 // CTAs per query, at most
constexpr int MT_MAXQ = 16;                 // more queries per call fill the GPU with one CTA each already
// scratch per query (int32): pass 0's rows [MT_NMAX][256], passes 1-3 [3][256], state [5][2], counts [MT_NMAX][MT_W][2]
constexpr int MT_ACC = MT_NMAX * 256, MT_STATE = MT_ACC + 3 * 256, MT_CNT = MT_STATE + 16;
constexpr int MT_Q_INTS = MT_CNT + 2 * MT_NMAX * MT_W + 64;
static_assert(MT_NMAX * MT_W <= MT_T, "the emit sums the earlier CTAs' warp counts one per thread");

struct MtQuery {
    int64_t n_kv, n_bid, width, lo, hi, row0;   // row0: the first block of this warp's first row
    int rpw, wtail;
    bool all;                                    // n_kv <= width: every cell, nothing to select
};

__device__ __forceinline__ MtQuery mt_query(const int32_t* __restrict__ steps) {
    const int32_t* st = steps + (int64_t) blockIdx.y * kStepCount;
    MtQuery m;
    m.n_kv = st[kStepNKv];
    m.n_bid = st[kStepNBid];
    m.width = st[kStepWidth];
    m.all = m.n_kv <= m.width;
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    m.wtail = (int) (m.n_kv - m.n_bid * R);
    const int64_t nbe = m.n_bid + (m.wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + gridDim.x - 1) / gridDim.x;
    m.lo = (int64_t) blockIdx.x * per < nbe ? (int64_t) blockIdx.x * per : nbe;
    m.hi = m.lo + per < nbe ? m.lo + per : nbe;
    m.rpw = (int) (((m.hi - m.lo + 31) / 32 + MT_W - 1) / MT_W);
    m.row0 = m.lo + (int64_t) (threadIdx.x >> 5) * m.rpw * 32;
    return m;
}

// rows j0 .. j0 + MT_U - 1 of this warp: key[u] for block row0 + 32 (j0 + u) + lane (0 past hi or the warp's rows)
__device__ __forceinline__ void mt_load(const MtQuery& m, const float* __restrict__ sc, int j0, uint32_t (&key)[MT_U]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int u = 0; u < MT_U; ++u) {
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        key[u] = (j0 + u < m.rpw && b < m.hi) ? order_key(__ldg(sc + b)) : 0u;
    }
}

// inclusive scan of one value per thread over the MT_T threads
template <typename V> __device__ __forceinline__ V mt_incl_scan(V v, V* s_w) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    V x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const V y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_w[warp] = x;
    __syncthreads();
    V off = 0;
    for (int w = 0; w < warp; ++w) off += s_w[w];
    __syncthreads();
    return x + off;
}

// The digit at `shift` from the 256 counts (thread t holds digit 255 - t's): block_topk_kernel's rule.
__device__ __forceinline__ void mt_choose(int v, int64_t width, int shift, uint32_t& prefix, int& above, int* s_w,
                                          int* s_ex, int* s_i) {
    const int t = threadIdx.x;
    if (t == 0) *s_i = 255;                              // no digit >= 1 reaches it: 0, all of 1..255 above
    const int incl = mt_incl_scan(v, s_w);
    s_ex[t] = incl - v;
    const int64_t need = width - above;
    if (t < 255 && incl >= need && incl - v < need) *s_i = t;   // the one t where the running count crosses `need`
    __syncthreads();
    const int i = *s_i;
    prefix |= (uint32_t) (255 - i) << shift;
    above += s_ex[i];
    __syncthreads();
}

// pass PASS's histogram of the CTA's keys under the prefix so far (PASS >= 1 first takes digit PASS - 1)
template <int PASS>
__global__ void __launch_bounds__(MT_T) block_topk_multi_hist_kernel(const float* __restrict__ scores,
                                                                     const int32_t* __restrict__ steps,
                                                                     int64_t max_blocks, int32_t* __restrict__ scratch) {
    __shared__ int h[MT_W][256];
    __shared__ int s_w[MT_W], s_ex[256], s_i;
    const MtQuery m = mt_query(steps);
    if (m.all) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);                              // in flight while the digit is taken
    for (int i = t; i < MT_W * 256; i += MT_T) (&h[0][0])[i] = 0;
    int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    uint32_t prefix = 0;
    int above = 0;
    if (PASS == 0) {
        if (blockIdx.x == 0)                            // passes 1-3 sum into these: zero them for this call
            for (int i = t; i < 3 * 256; i += MT_T) qs[MT_ACC + i] = 0;
    } else {
        int v = 0;
        if (PASS == 1) {                                 // pass 0: one row per CTA
#pragma unroll 8
            for (unsigned r = 0; r < gridDim.x; ++r) v += qs[r * 256 + 255 - t];
        } else {
            prefix = (uint32_t) qs[MT_STATE + 2 * (PASS - 1)];
            above = qs[MT_STATE + 2 * (PASS - 1) + 1];
            v = qs[MT_ACC + (PASS - 2) * 256 + 255 - t];
        }
        mt_choose(v, m.width, 32 - 8 * PASS, prefix, above, s_w, s_ex, &s_i);
        if (blockIdx.x == 0 && t == 0) {
            qs[MT_STATE + 2 * PASS] = (int) prefix;
            qs[MT_STATE + 2 * PASS + 1] = above;
        }
    }
    __syncthreads();
    const int shift = 24 - 8 * PASS;
    const uint32_t hmask = PASS == 0 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {           // uniform over the warp: the ballots see all its lanes
      if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
      for (int u = 0; u < MT_U; ++u) {
        if (j0 + u >= m.rpw) break;
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        const int bin = (b < m.hi && (key[u] & hmask) == prefix) ? (int) ((key[u] >> shift) & 255) : -1;
        // the scores share their top bits: the lanes on the first lane's bin in one atomic (no __match_any_sync on 6.x)
        const unsigned pend = __ballot_sync(0xffffffffu, bin >= 0);
        if (pend) {
            const int leader = __ffs(pend) - 1;
            const int lb = __shfl_sync(0xffffffffu, bin, leader);
            const unsigned same = __ballot_sync(0xffffffffu, bin == lb);
            if (lane == leader) atomicAdd(&h[warp][lb], __popc(same) * R);
            else if (bin >= 0 && bin != lb) atomicAdd(&h[warp][bin], R);
        }
        if (bin >= 0 && b == m.n_bid) atomicAdd(&h[warp][bin], m.wtail - R);
      }
    }
    __syncthreads();
    int sum = 0;
#pragma unroll
    for (int w = 0; w < MT_W; ++w) sum += h[w][t];
    if (PASS == 0) qs[blockIdx.x * 256 + t] = sum;
    else if (sum != 0) atomicAdd(&qs[MT_ACC + (PASS - 1) * 256 + t], sum);
}

// digit 3 (the threshold), then each warp's cells above it and at it
__global__ void __launch_bounds__(MT_T) block_topk_multi_count_kernel(const float* __restrict__ scores,
                                                                      const int32_t* __restrict__ steps,
                                                                      int64_t max_blocks, int32_t* __restrict__ scratch) {
    __shared__ int s_w[MT_W], s_ex[256], s_i;
    const MtQuery m = mt_query(steps);
    if (m.all) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);
    int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    uint32_t prefix = (uint32_t) qs[MT_STATE + 6];
    int above = qs[MT_STATE + 7];
    mt_choose(qs[MT_ACC + 2 * 256 + 255 - t], m.width, 0, prefix, above, s_w, s_ex, &s_i);
    if (blockIdx.x == 0 && t == 0) {
        qs[MT_STATE + 8] = (int) prefix;
        qs[MT_STATE + 9] = above;
    }
    const uint32_t thr = prefix;
    int gt = 0, eq = 0;
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
        if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
        for (int u = 0; u < MT_U; ++u) {
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            if (j0 + u >= m.rpw || b >= m.hi) continue;
            const int w = b == m.n_bid ? m.wtail : R;
            if (key[u] > thr) gt += w;
            else if (key[u] == thr) eq += w;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) {
        qs[MT_CNT + 2 * (blockIdx.x * MT_W + warp)] = gt;
        qs[MT_CNT + 2 * (blockIdx.x * MT_W + warp) + 1] = eq;
    }
}

// the cells, ascending: a warp's first cell goes after the cells the CTAs and warps before it selected
__global__ void __launch_bounds__(MT_T) block_topk_multi_emit_kernel(const float* __restrict__ scores,
                                                                     const int32_t* __restrict__ steps,
                                                                     int64_t max_blocks, int64_t cap,
                                                                     int32_t* __restrict__ ids,
                                                                     const int32_t* __restrict__ scratch) {
    __shared__ unsigned long long s_w[MT_W];
    const MtQuery m = mt_query(steps);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int32_t* out = ids + (int64_t) blockIdx.y * cap;
    if (m.all) {                                         // the identity, split over the CTAs
        for (int64_t j = (int64_t) blockIdx.x * MT_T + t; j < m.n_kv; j += (int64_t) gridDim.x * MT_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);
    const int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    const uint32_t thr = (uint32_t) qs[MT_STATE + 8];
    const int eq_budget = (int) (m.width - qs[MT_STATE + 9]);   // cells at thr that fit, lowest index first
    // the cells of the warps before this one: the earlier CTAs' (one warp count per thread), then this CTA's
    unsigned long long c = 0;
    if (t < (int) blockIdx.x * MT_W)
        c = (unsigned long long) (unsigned) qs[MT_CNT + 2 * t] | ((unsigned long long) (unsigned) qs[MT_CNT + 2 * t + 1] << 32);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane == 0) s_w[warp] = c;
    __syncthreads();
    unsigned long long before = 0;
    for (int w = 0; w < MT_W; ++w) before += s_w[w];
    for (int w = 0; w < warp; ++w) {
        const int i = (int) blockIdx.x * MT_W + w;
        before += (unsigned long long) (unsigned) qs[MT_CNT + 2 * i] |
                  ((unsigned long long) (unsigned) qs[MT_CNT + 2 * i + 1] << 32);
    }
    const int gt_before = (int) (before & 0xffffffffu), eq_before = (int) (before >> 32);
    int run_sel = gt_before + (eq_before < eq_budget ? eq_before : eq_budget), run_eq = eq_before;
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
      if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
      for (int u = 0; u < MT_U; ++u) {
        if (j0 + u >= m.rpw) break;
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        const int w = b < m.hi ? (b == m.n_bid ? m.wtail : R) : 0;
        const uint32_t k = key[u];
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                                  // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int cc = 0; cc < my_sel; ++cc) dst[cc] = (int32_t) (b * R + cc);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
      }
    }
}
#endif  // !__HIPCC__ && SLENDER_EXPERIMENTAL_SM60
}  // namespace

bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream, bool pooled_fp16) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slots: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (nq > MQ || !scores_multi_on()) return false;   // the single-query call would not run the multi kernel
    ScoreSlotKeys keys{};
    for (int64_t z = 0; z < nq; ++z) {
        keys.pooled[z] = pooled[z];
        keys.dead[z] = dead[z];
    }
    if (pooled_fp16)
        block_scores_slots_kernel<true><<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            keys, q_idx, steps, max_blocks, scores, scores_early_exit());
    else
        block_scores_slots_kernel<false><<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            keys, q_idx, steps, max_blocks, scores, scores_early_exit());
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slots: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

// block_scores_multi_kernel with the warp sums as one recursive-halving reduction.  A (query, head) dot is a lane's
// 4-term product summed over the 32 lanes by an xor butterfly (offsets 16, 8, 4, 2, 1): 5 shuffles per value, 20 per
// (block, query) - on Turing the decode scorer's time grew with the window's queries (420K cells: 117 / 265 / 509 us
// for 1 / 3 / 6 queries), the shuffles, not the keys.  Here the V = 4 x queries values (padded to a power of 2) are
// reduced together: at offset o each lane keeps half of its values and adds its partner's copy of them - the pair
// (lane l, lane l ^ o) the butterfly adds for that value at that offset, so every value's additions are the
// butterfly's, operand for operand (float addition commutes): the same bits, with V - 1 shuffles plus the plain
// butterfly's remaining stages instead of 5 V.  Lane l ends with value (l >> (5 - log2 V)); the query's 4 heads are
// then gathered by its head-0 lane and summed in block_scores_multi_kernel's order.  SLENDER_SCORES_HALVE=0: the old kernel.
template <int V, bool FP16 = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_halve_kernel(const float* __restrict__ pooled,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int nq,
                                                                              int64_t max_blocks, float* __restrict__ out) {
    constexpr int NQ = V / IDX_HEADS;              // query slots (nq <= NQ)
    constexpr int LV = V == 4 ? 2 : V == 8 ? 3 : V == 16 ? 4 : 5, SH = 5 - LV;
    static_assert(V == 4 || V == 8 || V == 16 || V == 32, "V");
    __shared__ __align__(16) float qs[NQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if (threadIdx.x < NQ) {
        s_nkv[threadIdx.x] = threadIdx.x < nq ? steps[threadIdx.x * kStepCount + kStepNKv] : 0;
        s_nbid[threadIdx.x] = threadIdx.x < nq ? steps[threadIdx.x * kStepCount + kStepNBid] : -1;
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;   // CTA-uniform (as block_scores_multi_kernel's early exit)
    for (int i = threadIdx.x; i < NQ * IDX_HEADS * IDX_DIM; i += blockDim.x)
        qs[i] = i < nq * IDX_HEADS * IDX_DIM ? q_idx[i] : 0.0f;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    // up to 4 queries: the lane's query values in registers (read once, not once per block from shared memory: the
    // shared-memory reads were the kernel's limit, ncu mio_throttle)
    constexpr bool QREG = V <= 16;
    float4 qr[QREG ? V : 1];
    if constexpr (QREG) {
#pragma unroll
        for (int i = 0; i < V; ++i) qr[i] = *reinterpret_cast<const float4*>(qs + (i >> 2) * IDX_HEADS * IDX_DIM + (i & 3) * IDX_DIM + lane * 4);
    }
    int s_nbid_r[NQ];                               // n_bid < 2^31
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) s_nbid_r[qi] = (int) s_nbid[qi];
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = load_pooled_f4<FP16>(pooled, b, lane);
        float v[V];
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            const float4 k4 = (b == s_nbid_r[qi]) ? kd : kp;
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                float4 q4;
                if constexpr (QREG) q4 = qr[qi * IDX_HEADS + h];
                else q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                v[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
        }
        // recursive halving over offsets 16, 8, ... while more than one value is left, then the plain butterfly
        int cnt = V;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            if (cnt > 1) {
                const int half = cnt >> 1;
                const bool hi = (lane & o) != 0;
#pragma unroll
                for (int i = 0; i < V / 2; ++i) {
                    if (i < half) {
                        const float send = hi ? v[i] : v[i + half];
                        const float keep = hi ? v[i + half] : v[i];
                        const float recv = __shfl_xor_sync(0xffffffffu, send, o);
                        v[i] = keep + recv;
                    }
                }
                cnt = half;
            } else {
                v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
            }
        }
        // lane l holds value j = l >> SH = qi * 4 + h; the head-0 lane of each query gathers heads 1-3
        const int j = lane >> SH, qi = j >> 2;
        const float d1 = __shfl_sync(0xffffffffu, v[0], (lane + (1 << SH)) & 31);
        const float d2 = __shfl_sync(0xffffffffu, v[0], (lane + (2 << SH)) & 31);
        const float d3 = __shfl_sync(0xffffffffu, v[0], (lane + (3 << SH)) & 31);
        if ((j & 3) == 0 && (lane & ((1 << SH) - 1)) == 0 && qi < nq && b <= s_nbid_r[qi & (NQ - 1)]) {
            const float d[4] = {v[0], d1, d2, d3};
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) score += d[h] > 0.0f ? d[h] : 0.0f;
            if (b == s_nbid_r[qi & (NQ - 1)] && s_nkv[qi] % R != 0) score += 1e9f;
            out[qi * max_blocks + b] = score;
        }
    }
}

// #1825: the prompt path's thread-per-head scorer (bitwise the warp kernel's scores).  Default: Turing with
// SLENDER_SM75_PERF=1 (the P100 gain measured here is +1..3% at 30-60K tokens, under the 3% bar for a new default);
// SLENDER_SCORES_THREAD=1 turns it on, =0 off, on any CUDA card
bool scores_thread_on() {
    static const int env = [] { const char* v = std::getenv("SLENDER_SCORES_THREAD"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok[dev] = slender::sm75_default(major, minor) ? 1 : 2;   // Turing, SLENDER_SM75_PERF=1
    }
    return ok[dev] == 1;
}

bool scores_halve_on() {
    static const int env = [] { const char* v = std::getenv("SLENDER_SCORES_HALVE"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok[dev] = slender::sm75_default(major, minor) ? 1 : 2;   // Turing, SLENDER_SM75_PERF=1
    }
    return ok[dev] == 1;
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                      bool pooled_fp16) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (scores_multi_on() && nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        // QSAROWS: SLENDER_QSA_ROWS=1 (exactly) takes block_scores_rows_kernel for calls of up to 4 queries - the same bits
        static const bool rows_env = [] { const char* v = std::getenv("SLENDER_QSA_ROWS"); return v != nullptr && v[0] == '1' && v[1] == '\0'; }();
        if (rows_env && qsa_block_scores_rows(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, pooled_fp16)) return;
        if (scores_halve_on()) {   // Turing: block_scores_halve_kernel, the same bits
            const cudaStream_t st = (cudaStream_t) stream;
            auto launch_halve = [&](auto fp16_tag) {
                constexpr bool F = decltype(fp16_tag)::value;
                if (nq <= 1) block_scores_halve_kernel<4, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else if (nq <= 2) block_scores_halve_kernel<8, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else if (nq <= 4) block_scores_halve_kernel<16, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else {   // 5-8 queries: two calls of up to 4 (the register form; each query's scores are its own)
                    block_scores_halve_kernel<16, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, 4, max_blocks, scores);
                    const int rest = (int) nq - 4;
                    const float* q2 = q_idx + 4 * IDX_HEADS * IDX_DIM;
                    const int32_t* st2 = steps + 4 * kStepCount;
                    float* sc2 = scores + 4 * max_blocks;
                    if (rest <= 1) block_scores_halve_kernel<4, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                    else if (rest <= 2) block_scores_halve_kernel<8, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                    else block_scores_halve_kernel<16, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                }
            };
            if (pooled_fp16) launch_halve(std::true_type{});
            else launch_halve(std::false_type{});
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores halve: %s\n", cudaGetErrorString(e)); std::exit(1); }
            return;
        }
        if (pooled_fp16)
            block_scores_multi_kernel<true><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, (int) nq,
                                                                                                 max_blocks, scores, scores_early_exit());
        else
            block_scores_multi_kernel<false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, (int) nq,
                                                                                                  max_blocks, scores, scores_early_exit());
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
#if defined(__HIPCC__)
    // SLENDER_SCORES_THREAD: 1 = on (gfx1100, gfx12), 0 = off, unset = on for gfx12 only (gfx1100: off, nothing measured here)
    static const int thread_env = [] {
        const char* value = std::getenv("SLENDER_SCORES_THREAD");
        return value == nullptr ? -1 : (std::atoi(value) == 1 ? 1 : 0);
    }();
    // The bound is the ACTUAL live extent. A reserved 256K context never enables this by itself.
    if (!pooled_fp16 && thread_env != 0 && active_blocks >= 16385 && active_blocks <= max_blocks && nq >= 64 &&
        (scores_thread_arch() == 2 || (thread_env == 1 && scores_thread_arch() == 1))) {
        static thread_local bool logged = false;
        if (!logged && (thread_env == -1 || std::getenv("SLENDER_SCORES_THREAD_TRACE"))) {
            std::fprintf(stderr, "qsa exact thread: the prompt's block scorer runs as the four-lanes-per-query kernel (nq=%lld active_blocks=%lld "
                                 "capacity=%lld; the same scores bit for bit; SLENDER_SCORES_THREAD=0 turns it off)\n",
                         (long long)nq, (long long)active_blocks, (long long)max_blocks);
            logged = true;
        }
        const dim3 tgrid((unsigned)((reach + TS_BR - 1) / TS_BR), (unsigned)((nq + TS_Q - 1) / TS_Q));
        block_scores_thread_kernel<<<tgrid, 256, 0, (cudaStream_t)stream>>>(pooled, q_idx, steps, nq,
                                                                         max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned)nq, 32, 0, (cudaStream_t)stream>>>(dead, q_idx, steps,
                                                                            max_blocks, scores);
        const cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) {
            std::fprintf(stderr, "qsa exact thread: %s\n", cudaGetErrorString(error));
            std::exit(1);
        }
        return;
    }
#else
    // prompt calls (an active-block count): the thread-per-head kernel, the same bits (opt-in: scores_thread_on); else the
    // warp kernel below
    if (!pooled_fp16 && active_blocks > 0 && scores_thread_on()) {
        const dim3 tgrid((unsigned) ((reach + TS_BR - 1) / TS_BR), (unsigned) ((nq + TS_Q - 1) / TS_Q));
        block_scores_thread_kernel<<<tgrid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                             scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores thread: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    if (pooled_fp16)
        block_scores_kernel<true><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks,
                                                                                        scores);
    else
        block_scores_kernel<false><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks,
                                                                                         scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, bool pooled_fp16) {
    if (nq <= 0) return true;
    if (nq > 4 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    cudaStream_t st = (cudaStream_t) stream;
    const int n = (int) nq;
    auto launch_rows = [&](auto fp16_tag) {
        constexpr bool F = decltype(fp16_tag)::value;
        if (n == 1) block_scores_rows_kernel<1, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
        else if (n == 2) block_scores_rows_kernel<2, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
        else if (n == 3) block_scores_rows_kernel<3, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
        else block_scores_rows_kernel<4, F><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    };
    if (pooled_fp16) launch_rows(std::true_type{});
    else launch_rows(std::false_type{});
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows: unsupported geometry\n");
        std::exit(1);
    }
    static const bool early = [] { const char* v = std::getenv("SLENDER_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    if (rows.pooled_fp16)
        block_scores_multi_kernel<true><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(nullptr, nullptr, q_idx, steps, (int) nq,
                                                                                             max_blocks, scores, early, rows);
    else
        block_scores_multi_kernel<false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(nullptr, nullptr, q_idx, steps, (int) nq,
                                                                                              max_blocks, scores, early, rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         bool pooled_fp16) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
#if defined(__HIPCC__)
    if (pooled_fp16) return false;
    // AMD: the gfx12 (RDNA4) WMMA scorer, opt-in (SLENDER_SELECT_WMMA=1): it selects slightly differently from the warp
    // kernel (254/256 queries the same), so the default keeps the warp kernel; every other target keeps it too (false)
    static const bool wmma_on = [] {
        const char* v = std::getenv("SLENDER_SELECT_WMMA");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    // any HIP card: the FP32 tiled scorer, opt-in as on CUDA (SLENDER_SELECT_SIMT=1; another summation order than the
    // warp kernel, so the default keeps the warp kernel).  RX 6900 XT, 256 queries at 128K: 2.71 -> 0.587 ms
    // SLENDER_SELECT_SIMT=2 (#2071): block_scores_simt2_kernel, 32 x 128 tiles with the next K chunk in registers (the same
    // bits as =1), as on CUDA.  RX 6900 XT, 2x, 32K / 128K prompt: +1% over =1 (E457)
    // unset: -1.  The community switch (slender/core/amd_community.hpp, SLENDER_AMD_COMMUNITY_TUNING, on by default) makes mode 2
    // the default on gfx103x only (RX 6000, where #3073's contributor measured it: 119K prompt -6.5%); any value of the variable wins.
    static const int simt_env = [] {
        const char* v = std::getenv("SLENDER_SELECT_SIMT");
        return v == nullptr ? -1 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
    }();
    static const bool community_on = slender::amd_community::tuning_on();
    // Pillar A13: retire silent lossy SLENDER_SELECT_SIMT=2 auto-default on gfx103x (KL 0.0256);
    // 0-ULP 1-pass bound-pruned qsa_select_1pass replaces it by default on all RDNA2/3/4 GPUs.
    (void) community_on;
    const int simt_v = simt_env >= 0 ? simt_env : 0;
    // SLENDER_SELECT_ALT_MIN_TOKENS=N: the simt / WMMA scorer acts only for a read whose reach is at least N tokens (blocks of R = 4);
    // a shorter one keeps the warp kernel.  On the R9700 (p620) neither scorer gains below ~24K tokens and simt2's values move more
    // there, so the gfx12 default sets it (arch_defaults.cpp); the community simt2 default of gfx103x starts at 28,672 tokens, just under the
    // 31K its contributor measured.  Unset: no limit for a scorer the user asked for.
    static const int64_t alt_min_env = [] {
        const char* v = std::getenv("SLENDER_SELECT_ALT_MIN_TOKENS");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    if (simt_v != 0 || wmma_on) {
        const int64_t reach_all = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t min_tok = alt_min_env >= 0 ? alt_min_env : (simt_env < 0 && simt_v == 2 ? 28672 : 0);
        if (reach_all * R < min_tok) return false;
    }
    if (simt_v != 0 && !(wmma_on && sel_gfx12_device())) {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const bool rdna2 = sel_gfx103_device();
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "qsa select: FP32 tiled scorer (SLENDER_SELECT_SIMT=%d), tiles %s\n", simt_v,
                         simt_v == 2 ? "simt2 32x128 (#2071)" : rdna2 ? "32/128/16/8 (gfx103x)" : "32/64/32/4");
        if (simt_v == 2) {
            const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
            if (grid.y > 65535) return false;
            block_scores_simt2_kernel<32, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                       max_blocks, reach, scores);
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                    scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt2): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
        return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream, rdna2);
    }
    if (!wmma_on || !sel_gfx12_device()) return false;
    {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t per = (int64_t) 4 * WITER * 16;
        const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + WQT - 1) / WQT));
        block_scores_wmma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
#else
    {   // sm_80 or newer (TF32 MMA); an older card keeps the warp kernel
        static int cc_major[64] = {};
        static int cc_minor[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc_major[dev] == 0) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // SLENDER_QSA_WARP=1|select (an A/B arm): the pre-sm_80 kernels on any card, as RTX 20 runs them
            const char* w = std::getenv("SLENDER_QSA_WARP");
            if (w && (!std::strcmp(w, "1") || !std::strcmp(w, "select"))) {
                cc_major[dev] = 7;
                cc_minor[dev] = 5;
            } else {
                cc_major[dev] = slender::cc_major_of(major);
                cc_minor[dev] = slender::cc_minor_of(minor);
            }
        }
        if (cc_major[dev] < 8) {
            if (pooled_fp16) return false;
            // no TF32 tensor cores: FP32 tiled block scorer. Default =2 on sm_75 Turing (SLENDER_SELECT_SIMT=0 or
            // SLENDER_SM75_PERF=0 opts out) and sm_70 Volta (SLENDER_SELECT_SIMT=0, SLENDER_SM70_PERF=0, or
            // SLENDER_NV_DEFAULTS=0 opts out); opt-in on Pascal.
            const bool t75 = (cc_major[dev] == 7 && cc_minor[dev] == 5);
            const bool v70 = (cc_major[dev] == 7 && cc_minor[dev] == 0);
            static const int simt_env = [] {
                const char* v = std::getenv("SLENDER_SELECT_SIMT");
                if (v == nullptr || v[0] == '\0') return -1;
                return v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
            }();
            static const bool sm70_on = [] {
                const char* nv = std::getenv("SLENDER_NV_DEFAULTS");
                if (nv != nullptr && nv[0] == '0') return false;
                const char* p = std::getenv("SLENDER_SM70_PERF");
                return p == nullptr || p[0] == '\0' || std::atoi(p) != 0;
            }();
            const int simt = (simt_env >= 0) ? simt_env : ((t75 && slender::sm75_series()) || (v70 && sm70_on) ? 2 : 0);
            if (!simt) return false;
            const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
            if (simt == 2) {
                // SLENDER_SIMT2_TILE=2: 64 x 64 tiles (measured slower: 400K 3.00 vs 2.82 ms)
                static const int tile = [] { const char* v = std::getenv("SLENDER_SIMT2_TILE"); return v ? std::atoi(v) : 1; }();
                if (tile != 2) {
                    const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
                    if (grid.y > 65535) return false;
                    block_scores_simt2_kernel<32, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                               max_blocks, reach, scores);
                } else {
                    const dim3 grid((unsigned) ((reach + 63) / 64), (unsigned) ((nq + 63) / 64));
                    if (grid.y > 65535) return false;
                    block_scores_simt2_kernel<64, 64><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                              max_blocks, reach, scores);
                }
                block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                        scores);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt): %s\n", cudaGetErrorString(e)); std::exit(1); }
                return true;
            }
            return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream,
                                     false);
        }
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    static const bool tc_v2_on = [] {
        const char* v = std::getenv("SLENDER_SELECT_TC_V2");
        return v == nullptr || v[0] != '0';
    }();
    static const int f16_sel = [] {
        const char* v = std::getenv("SLENDER_SELECT_F16");
        return v == nullptr ? 0 : (v[0] == '1' ? 1 : (v[0] == '2' ? 2 : 0));
    }();
    int adev = 0;
    if (cudaGetDevice(&adev) != cudaSuccess || adev < 0 || adev >= 64) { cudaGetLastError(); return false; }
    static std::atomic<int> v2_bin_ok[64]{};
    int bok = v2_bin_ok[adev].load(std::memory_order_acquire);
    if (bok == 0) {
        cudaFuncAttributes fa{};
        const bool ok80 = cudaFuncGetAttributes(&fa, block_scores_tc_v2_kernel<false>) == cudaSuccess && fa.binaryVersion >= 80;
        cudaGetLastError();
        bok = ok80 ? 1 : -1;
        v2_bin_ok[adev].store(bok, std::memory_order_release);
    }
    if (bok > 0 && f16_sel != 0) {
        const int64_t per_f16 = (int64_t) TCF_NB * TCF_ITER;
        const int64_t btiles_f16 = (reach + per_f16 - 1) / per_f16;
        if (btiles_f16 <= 65535 && (nq + TCF_QT - 1) / TCF_QT <= 65535) {
            static std::atomic<bool> carve_f16[64]{};
            if (!carve_f16[adev].load(std::memory_order_acquire)) {
                cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                carve_f16[adev].store(true, std::memory_order_release);
            }
            const dim3 grid((unsigned) ((nq + TCF_QT - 1) / TCF_QT), (unsigned) btiles_f16);
            if (f16_sel == 2) {
                if (pooled_fp16)
                    block_scores_tc_v2_f16_kernel<true, true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, scores);
                else
                    block_scores_tc_v2_f16_kernel<true, false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, scores);
            } else {
                if (pooled_fp16)
                    block_scores_tc_v2_f16_kernel<false, true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, scores);
                else
                    block_scores_tc_v2_f16_kernel<false, false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, scores);
            }
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (f16): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
    const int64_t per_v2 = (int64_t) TC_NB * TC2_ITER;
    const int64_t btiles_v2 = (reach + per_v2 - 1) / per_v2;
    if (bok > 0 && tc_v2_on && btiles_v2 <= 65535 && (nq + TC_QT - 1) / TC_QT <= 65535) {
        static std::atomic<bool> carve_v2[64]{};
        if (!carve_v2[adev].load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(block_scores_tc_v2_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(block_scores_tc_v2_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            carve_v2[adev].store(true, std::memory_order_release);
        }
        const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT), (unsigned) btiles_v2);
        if (pooled_fp16)
            block_scores_tc_v2_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                pooled, q_idx, steps, nq, max_blocks, reach, scores);
        else
            block_scores_tc_v2_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (v2): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
    static bool attr[2][64] = {};   // the shared-memory opt-in is per device (a layer split runs it on several)
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int fi = pooled_fp16 ? 1 : 0;
    if (!attr[fi][adev]) {
        const auto fn = pooled_fp16 ? block_scores_tc_kernel<true> : block_scores_tc_kernel<false>;
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[fi][adev] = true;
    }
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    if (pooled_fp16)
        block_scores_tc_kernel<true><<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                                  scores);
    else
        block_scores_tc_kernel<false><<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                                   scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

#if !defined(__HIPCC__)
// Turing (sm_75) and Ampere+ (sm_80/86/89/120): use the caller's active block count when known (prefill), keeping
// max_blocks as the score-row stride so large --max-context values do not force 6-pass wide fallback when active
// blocks fit in registers or sample top-k. Decode/captured graphs omit active_blocks and never query the device here.
static bool topk_active_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool enabled = false;
    if (dev != cached_device) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const int cc = slender::cc_major_of(major) * 10 + slender::cc_minor_of(minor);
        enabled = (cc == 75 || cc >= 80);
        cached_device = dev;
    }
    return enabled;
}
#endif

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
#if defined(__HIPCC__)
    (void) scores; (void) steps; (void) nq; (void) max_blocks; (void) cap; (void) s; (void) ids; (void) stream;
    return false;
#else
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    const size_t smem = (size_t) ((max_blocks + CL_N - 1) / CL_N) * sizeof(uint32_t);
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not. It needs sm_90+ (the
    // card's, or SLENDER_EMULATE_CC's) AND code built for it: a build with only older code JIT-compiles their PTX, whose
    // copy of this kernel is a trap - the function's PTX version says which. `opt`: the dynamic shared memory opted in.
    static int ok[64] = {};
    static size_t opt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool code = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          slender::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, block_topk_cluster_kernel) == cudaSuccess && fa.ptxVersion >= 90 &&
                          fa.binaryVersion >= 90;
        cudaGetLastError();
        ok[dev] = code ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    if (smem > opt[dev]) {   // a larger capacity: opt in, and check that a cluster of CL_N such CTAs can be resident
        int clusters = 0;
        cudaLaunchConfig_t q{};
        cudaLaunchAttribute qa[1];
        qa[0].id = cudaLaunchAttributeClusterDimension;
        qa[0].val.clusterDim.x = CL_N;
        qa[0].val.clusterDim.y = 1;
        qa[0].val.clusterDim.z = 1;
        q.gridDim = dim3(CL_N, 1, 1);
        q.blockDim = dim3(CL_T, 1, 1);
        q.dynamicSmemBytes = smem;
        q.attrs = qa;
        q.numAttrs = 1;
        if (cudaFuncSetAttribute(block_topk_cluster_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) !=
                cudaSuccess ||
            cudaOccupancyMaxActiveClusters(&clusters, block_topk_cluster_kernel, &q) != cudaSuccess || clusters < 1) {
            cudaGetLastError();
            return false;    // this capacity takes the one-CTA kernels; a smaller one may still fit
        }
        opt[dev] = smem;
    }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, block_topk_cluster_kernel, scores, steps, max_blocks, cap, ids);
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk cluster: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

#if !defined(__HIPCC__)
// ---- the decode top-k split over many CTAs, for cards without thread-block clusters (Turing: a decode window's 1-6
// queries ran block_topk_wide_kernel on 1-6 SMs, ~230 us a call at 420K cells, RTX 2080 Ti).  A query's blocks are
// cut into chunks of SP_CH; six launches: four radix passes (each chunk adds its 8-bit histogram to the query's global
// one), a count of each chunk's cells above / at the threshold, and the emit.  Each pass's CTAs take the previous
// digit from the complete histogram with block_topk_kernel's rule (the largest digit whose cells at or above it reach
// the width; 0 when none) - pure functions of integer counts, so every CTA finds the same digit, and the threshold,
// `above` and the emitted cells are block_topk_kernel's: identical ids.  SLENDER_TOPK_SPLIT=0 keeps the wide kernel.
constexpr int SP_T = 256, SP_W = SP_T / 32, SP_CH = 2048, SP_MAXQ = 16, SP_MAXCH = 512;
__device__ int g_sp_hist[SP_MAXQ][4][256];
__device__ int g_sp_state[5][SP_MAXQ][2];          // after p digits: prefix, above
__device__ int g_sp_cnt[SP_MAXQ][SP_MAXCH][2];     // per chunk: cells above the threshold, cells at it

// the digit of pass `p` from its complete histogram: block_topk_kernel's scan as a parallel suffix sum
__device__ void sp_digit(const int* __restrict__ h, int width, int above, int& digit, int& above_out, int* s_buf) {
    const int t = threadIdx.x;
    // s_buf[d] = sum of h[d'] for d' > d (exclusive suffix), d in 0..255
    const int lane = t & 31, w = t >> 5;
    __shared__ int s_w[SP_W];
    // scan in reverse order: thread t holds element r = 255 - t
    int e = h[255 - t];
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, e, o); if (lane >= o) e += y; }
    if (lane == 31) s_w[w] = e;
    __syncthreads();
    int add = 0;
    for (int i = 0; i < w; ++i) add += s_w[i];
    e += add;                                      // inclusive suffix sum of h from 255 down to r = 255 - t
    s_buf[255 - t] = e;                            // s_buf[r] = sum_{d >= r} h[d]
    __syncthreads();
    // the scan picks the largest d in 1..255 with above + sum_{d' >= d} h >= width, else 0
    __shared__ int s_best;
    if (t == 0) s_best = 0;
    __syncthreads();
    if (t >= 1 && above + s_buf[t] >= width) atomicMax(&s_best, t);
    __syncthreads();
    const int d = s_best;
    digit = d;
    above_out = above + (d == 255 ? 0 : s_buf[d + 1]);   // cells strictly above digit d (the scan's cum)
    if (d == 0) above_out = above + s_buf[1];
    __syncthreads();
}

template <int P>
__global__ void __launch_bounds__(SP_T) topk_split_hist_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks) {
    __shared__ int hist[SP_W][256];
    __shared__ int s_buf[256];
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width) return;
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    uint32_t prefix = 0;
    if constexpr (P > 0) {
        const int pa = g_sp_state[P - 1][q][0], ab = g_sp_state[P - 1][q][1];
        int d, ab2;
        sp_digit(g_sp_hist[q][P - 1], (int) width, ab, d, ab2, s_buf);
        prefix = (uint32_t) pa | ((uint32_t) d << (24 - 8 * (P - 1)));
        if (blockIdx.x == 0 && t == 0) { g_sp_state[P][q][0] = (int) prefix; g_sp_state[P][q][1] = ab2; }
    } else if (blockIdx.x == 0 && t == 0) {
        g_sp_state[0][q][0] = 0; g_sp_state[0][q][1] = 0;
    }
    if constexpr (P == 4) {
        return;
    } else {
    if (b0 >= nb) return;
    constexpr int shift = 24 - 8 * (P < 4 ? P : 0);
    const uint32_t hi_mask = P == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
    __syncwarp();
    const float* sc = scores + (int64_t) q * max_blocks;
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    for (int64_t b = b0 + t; b < b1; b += SP_T) {
        const int w = b < n_bid ? R : (int) (n_kv - n_bid * R);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
    }
    __syncthreads();
    int s = 0;
    for (int w2 = 0; w2 < SP_W; ++w2) s += hist[w2][t];
    if (s) atomicAdd(&g_sp_hist[q][P][t], s);
    }
}

// the threshold from pass 3's histogram, then each chunk's cells above / at it
__global__ void __launch_bounds__(SP_T) topk_split_count_kernel(const float* __restrict__ scores,
                                                                const int32_t* __restrict__ steps, int64_t max_blocks) {
    __shared__ int s_buf[256];
    __shared__ int s_r[2][SP_W];
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width) return;
    const int pa = g_sp_state[3][q][0], ab = g_sp_state[3][q][1];
    int d, ab2;
    sp_digit(g_sp_hist[q][3], (int) width, ab, d, ab2, s_buf);
    const uint32_t thr = (uint32_t) pa | (uint32_t) d;
    if (blockIdx.x == 0 && t == 0) { g_sp_state[4][q][0] = (int) thr; g_sp_state[4][q][1] = ab2; }
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    const float* sc = scores + (int64_t) q * max_blocks;
    int gt = 0, eq = 0;
    for (int64_t b = b0 + t; b < b1; b += SP_T) {
        const int w = b < n_bid ? R : (int) (n_kv - n_bid * R);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_r[0][warp] = gt; s_r[1][warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int g2 = 0, e2 = 0;
        for (int w2 = 0; w2 < SP_W; ++w2) { g2 += s_r[0][w2]; e2 += s_r[1][w2]; }
        g_sp_cnt[q][blockIdx.x][0] = g2;
        g_sp_cnt[q][blockIdx.x][1] = e2;
    }
}

// the emit: block_topk_wide_kernel's within a chunk, offset by the chunks before it
__global__ void __launch_bounds__(SP_T) topk_split_emit_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int s_gt[SP_W], s_eq[SP_W];
    __shared__ int s_sel0, s_eqb0;
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + (int64_t) q * cap;
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        const int64_t c0 = b0 * R, c1 = (b0 + SP_CH) * R < n_kv ? (b0 + SP_CH) * R : n_kv;
        for (int64_t j = c0 + t; j < c1; j += SP_T) out[j] = (int32_t) j;
        return;
    }
    if (b0 >= nb) return;
    const uint32_t thr = (uint32_t) g_sp_state[4][q][0];
    const int eq_budget = (int) (width - g_sp_state[4][q][1]);
    if (t == 0) {                                      // the cells the chunks before this one select / hold at thr
        int sel = 0, eqb = 0;
        for (int c = 0; c < (int) blockIdx.x; ++c) {
            const int g2 = g_sp_cnt[q][c][0], e2 = g_sp_cnt[q][c][1];
            const int take = eq_budget - eqb < 0 ? 0 : (eq_budget - eqb > e2 ? e2 : eq_budget - eqb);
            sel += g2 + take;
            eqb += e2;
        }
        s_sel0 = sel;
        s_eqb0 = eqb;
    }
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    const int64_t per = (SP_CH / 32) / SP_W;           // rows of 32 blocks per warp
    const int64_t w0 = b0 + (int64_t) warp * 32 * per, w1 = w0 + 32 * per < b1 ? w0 + 32 * per : b1;
    const float* sc = scores + (int64_t) q * max_blocks;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < w1; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = s_eqb0, sb = s_sel0;
        for (int w2 = 0; w2 < SP_W; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < w1; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < w1 ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

bool topk_split_device() {
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    static const int env = [] { const char* v = std::getenv("SLENDER_TOPK_SPLIT"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const int cc = slender::cc_major_of(major) * 10 + slender::cc_minor_of(minor);
        ok[dev] = (env == 1 || slender::sm75_default(major, minor) || cc >= 80) ? 1 : 2;   // Turing + Ampere/Ada/Blackwell (sm_80+)
    }
    return ok[dev] == 1;
}

bool qsa_block_topk_split(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                          int32_t* ids, cudaStream_t s) {
    const int64_t nch = (max_blocks + SP_CH - 1) / SP_CH;
    if (nq < 1 || nq > SP_MAXQ || nch > SP_MAXCH) return false;
    static void* hist_ptr[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (hist_ptr[dev] == nullptr && cudaGetSymbolAddress(&hist_ptr[dev], g_sp_hist) != cudaSuccess) {
        cudaGetLastError();
        hist_ptr[dev] = nullptr;
        return false;
    }
    if (cudaMemsetAsync(hist_ptr[dev], 0, (size_t) nq * 4 * 256 * sizeof(int), s) != cudaSuccess) return false;
    const dim3 grid((unsigned) nch, (unsigned) nq);
    topk_split_hist_kernel<0><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<1><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<2><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<3><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_count_kernel<<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_emit_kernel<<<grid, SP_T, 0, s>>>(scores, steps, max_blocks, cap, ids);
    return true;
}
#endif

#if !defined(__HIPCC__)
// ---- the prompt path's top-k with one full read of the scores (Turing).  block_topk_wide_kernel reads a query's scores
// six times (four radix passes, a count, the emit); past ~90K cells that is DRAM traffic (256 queries at 400K: 0.6 GB a
// layer, ~1.5 ms on an RTX 2080 Ti).  Here a CTA first reads every 32nd block and takes the KS-th largest of those keys
// as a bound LB, then reads all blocks once and keeps the ones with key >= LB in shared memory.  When those hold at
// least `width` cells, the width-th largest cell key (block_topk_kernel's threshold) is >= LB, so every block at or
// above the threshold is a candidate: the threshold, `above` and the tie budget computed over the candidates with
// block_topk_kernel's rule are the reference's, and the candidates sorted by block emit the reference's cells in its
// order.  Otherwise (too few cells above LB, or more than SM_CAP candidates) the query is flagged and
// block_topk_wide_kernel<true> runs it.  SLENDER_TOPK_SAMPLE=0 keeps the wide kernel alone.
constexpr int TS_STRIDE = 32, TS_CAP = 4096;
// Past TS_CAP * TS_STRIDE blocks (524,288 cells) the sampling stride doubles (64 up to 1M cells, 128 up to 2M) instead of
// failing every query at `ns > TS_CAP`, which handed the whole second half of a 1M prompt to the six-read wide kernel.
// The candidate budget, the threshold and the emit are unchanged, so the ids stay the reference's.
constexpr int TS_STRIDE_MAX = 128;

__device__ __forceinline__ int ts_block_scan(int v, int* s_w) {   // exclusive scan over the CTA's TK_T threads
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) s_w[w] = x;
    __syncthreads();
    if (w == 0) {
        int y = lane < TK_T / 32 ? s_w[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, y, o); if (lane >= o) y += z; }
        if (lane < TK_T / 32) s_w[lane] = y;   // inclusive warp totals
    }
    __syncthreads();
    const int base = w > 0 ? s_w[w - 1] : 0;
    const int r = base + x - v;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(TK_T) block_topk_sample_kernel(const float* __restrict__ scores,
                                                                 const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                 int64_t cap, int32_t* __restrict__ ids) {
    __shared__ uint32_t s_key[TS_CAP];
    __shared__ int32_t s_idx[TS_CAP];
    __shared__ int hist[256];
    __shared__ int s_w[TK_T / 32];
    __shared__ int s_cnt, s_cells, s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {
        if (t == 0) g_tk_fail[qi] = 0;
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    int ts = TS_STRIDE;                           // the sampling stride: a function of nb, so uniform over the CTA
    while (ts < TS_STRIDE_MAX && nb > (int64_t) TS_CAP * ts) ts <<= 1;
    const int ns = (int) ((nb + ts - 1) / ts);
    if (ns > TS_CAP) { if (t == 0) g_tk_fail[qi] = 1; return; }
    // 1. the bound: the KS-th largest of every ts-th block's key (a block without cells counts as the smallest key)
    for (int i = t; i < ns; i += TK_T) {
        const int64_t b = (int64_t) i * ts;
        s_key[i] = weight(b) ? order_key(sc[b]) : 0u;
    }
    const int ks_want = (int) (2 * ((width + R * ts - 1) / (R * ts)) + 16);
    int need = ks_want < ns ? ks_want : ns;
    uint32_t prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < ns; i += TK_T) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = 0, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = need - cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        need = s_above;
        __syncthreads();
    }
    const uint32_t lb = prefix;
    // 2. one read of every block: the candidates (key >= LB) and their cells
    if (t == 0) { s_cnt = 0; s_cells = 0; }
    __syncthreads();
    for (int64_t b = t; b < nb; b += TK_T) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k >= lb) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < TS_CAP) { s_key[pos] = k; s_idx[pos] = (int32_t) b; }
            atomicAdd(&s_cells, w);
        }
    }
    __syncthreads();
    const int n = s_cnt;
    if (n > TS_CAP || s_cells < width) {   // the bound was too low or too high: the wide kernel takes this query
        if (t == 0) g_tk_fail[qi] = 1;
        return;
    }
    if (t == 0) g_tk_fail[qi] = 0;
    // 3. block_topk_kernel's threshold over the candidates (weighted)
    prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n; i += TK_T) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], weight(s_idx[i]));
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);
    // 4. the candidates in block order (bitonic sort; padding sorts last)
    int n2 = 1;
    while (n2 < n) n2 <<= 1;
    for (int i = n + t; i < n2; i += TK_T) { s_idx[i] = 0x7fffffff; s_key[i] = 0u; }
    __syncthreads();
    for (int kk = 2; kk <= n2; kk <<= 1) {
        for (int j = kk >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n2; i += TK_T) {
                const int p = i ^ j;
                if (p > i) {
                    const bool up = (i & kk) == 0;
                    const int a = s_idx[i], b = s_idx[p];
                    if ((a > b) == up) {
                        s_idx[i] = b; s_idx[p] = a;
                        const uint32_t ka = s_key[i]; s_key[i] = s_key[p]; s_key[p] = ka;
                    }
                }
            }
            __syncthreads();
        }
    }
    // 5. the emit: cells above thr, and the first eq_budget cells at thr, in block order
    constexpr int PER = TS_CAP / TK_T;              // candidates per thread, consecutive
    int eqc[PER], gtc[PER];
    int my_eq = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = t * PER + r;
        const int w = i < n ? weight(s_idx[i]) : 0;
        const uint32_t k = s_key[i < n ? i : 0];
        gtc[r] = (i < n && k > thr) ? w : 0;
        eqc[r] = (i < n && k == thr) ? w : 0;
        my_eq += eqc[r];
    }
    int eq_before = ts_block_scan(my_eq, s_w);
    int sel[PER], my_sel = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int left = eq_budget - eq_before;
        const int take = left < 0 ? 0 : (left > eqc[r] ? eqc[r] : left);
        sel[r] = gtc[r] + take;
        my_sel += sel[r];
        eq_before += eqc[r];
    }
    int pos = ts_block_scan(my_sel, s_w);
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = t * PER + r;
        if (sel[r] > 0) {
            const int64_t b = s_idx[i];
            for (int c = 0; c < sel[r]; ++c) out[pos + c] = (int32_t) (b * R + c);
        }
        pos += sel[r];
    }
}

// The prompt path's one-read top-k: SLENDER_TOPK_SAMPLE=0 / 1 forces it off / on for any card; unset it is a Turing kernel
// of the series (SLENDER_SM75_PERF=1).  (As submitted in #2093 it was on for every CUDA card; same ids, but only measured
// on an RTX 2080 Ti, so the other cards keep the wide kernel.)
bool topk_sample_on() {
    static const int env = [] { const char* v = std::getenv("SLENDER_TOPK_SAMPLE"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const int cc = slender::cc_major_of(major) * 10 + slender::cc_minor_of(minor);
        ok[dev] = (slender::sm75_default(major, minor) || cc >= 80) ? 1 : 2;
    }
    return ok[dev] == 1;
}
// ---- Partitioned Radix Top-512 (`block_topk_radix_part_kernel`, default-ON on CUDA, SLENDER_QSA_RADIX_TOPK=0 opt-out):
// Adapted from NInfer/basalt's 1-pass top-exponent histogram + exact 64-bit radix fallback, extended with zero-VRAM
// streaming partitioning in SMEM so contexts of ANY length (4K..524K+) run with 1 CTA/query (256 threads, ~16 KiB SMEM,
// 4-6 CTAs/SM), reading each query's scores once coalesced and preserving exact ascending-block-index tie-breaking
// (including all tail-block score orderings and equal-score ties, 0-diff vs block_topk_kernel).
constexpr int RPART_T = 256;
constexpr int RPART_PART = 2048;
constexpr int RPART_ITEMS = RPART_PART / RPART_T;   // 8 keys/thread per partition (fits <=64 regs, 4 CTAs/SM, 0 spill)
constexpr int RPART_KMAX = 513;                     // ceil(2051 / 4) = 513 complete blocks
constexpr int RPART_CAND = 1024;                    // SMEM candidate buffer for streaming partitions (8 KiB)
constexpr int RPART_WIN_WORDS = 512;                // 512 x 32 = 16,384 blocks (64K cells) per emit bitmap window
constexpr int RPART_WIN_BLOCKS = RPART_WIN_WORDS * 32;

__device__ __forceinline__ uint64_t rpart_key(float s, int b) {
    return ((uint64_t) order_key(s) << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
}
__device__ __forceinline__ int rpart_id(uint64_t k) {
    return (int) (0xffffffffu - (uint32_t) k);
}
__device__ __forceinline__ uint32_t rpart_warp_or(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_or_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
__device__ __forceinline__ uint32_t rpart_warp_max(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, v);
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t y = __shfl_xor_sync(0xffffffffu, v, o);
        if (y > v) v = y;
    }
    return v;
#endif
}

struct RpartStorage {
    union {
        int hist[4][256];
        uint32_t diff[16];
        uint64_t ties[512];
    } temp;
    int scan_w[9];
    uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
};

__device__ __forceinline__ int rpart_excl_scan(int v, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = lane < 8 ? wsum[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < 8) wsum[lane] = z - w;
        if (lane == 7) wsum[8] = z;
    }
    __syncthreads();
    const int r = wsum[warp] + x - v;
    total = wsum[8];
    __syncthreads();
    return r;
}

template <int Items, class Store>
__device__ void rpart_select_exact(const uint64_t (&keys)[Items], int count, int K, RpartStorage& s, Store store) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull);
        int total_k = 0;
        int rank = rpart_excl_scan(kept, s.scan_w, total_k);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (keys[j] != 0ull) store(rank++, keys[j]);
        return;
    }
    if (tid == 0) {
        uint64_t a = 0ull;
#pragma unroll
        for (int j = 0; j < Items; ++j) if (a == 0ull) a = keys[j];
        s.anchor = a;
    }
    __syncthreads();
    if (s.anchor == 0ull) {
        __syncthreads();
        uint64_t mine = 0ull;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (mine == 0ull && keys[j] != 0ull) mine = keys[j];
        if (mine != 0ull) atomicMax((unsigned long long*) &s.anchor, (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = s.anchor;
    uint64_t diff = 0ull;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull) diff |= (keys[j] ^ anchor);
    const uint32_t low = rpart_warp_or((uint32_t) diff);
    const uint32_t high = rpart_warp_or((uint32_t) (diff >> 32));
    __syncthreads();
    if (lane == 0) {
        s.temp.diff[warp] = low;
        s.temp.diff[8 + warp] = high;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t lo = rpart_warp_or(lane < 8 ? s.temp.diff[lane] : 0u);
        const uint32_t hi = rpart_warp_or(lane < 8 ? s.temp.diff[8 + lane] : 0u);
        if (lane == 0) {
            const int bit = hi ? (63 - __clz(hi)) : (lo ? (31 - __clz(lo)) : 0);
            s.shift = (bit / 8) * 8;
            s.mask = s.shift >= 56 ? 0ull : (~uint64_t(0) << (s.shift + 8));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= 8) {
#pragma unroll
        for (int c = 0; c < 4; ++c) s.temp.hist[c][tid] = 0;
        __syncthreads();
        const uint64_t mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key != 0ull && (key & mask) == prefix)
                atomicAdd(&s.temp.hist[warp & 3][(int) ((key >> shift) & 255u)], 1);
        }
        __syncthreads();
        const int h = s.temp.hist[0][tid] + s.temp.hist[1][tid] + s.temp.hist[2][tid] + s.temp.hist[3][tid];
        __syncthreads();
        int total = 0;
        const int below = rpart_excl_scan(h, s.scan_w, total);
        const int above = total - below - h;
        const int rem = s.remaining;
        __syncthreads();
        if (above < rem && above + h >= rem) {
            s.prefix |= ((uint64_t) tid << shift);
            s.mask |= (uint64_t(255u) << shift);
            s.remaining = rem - above;
            s.selected_count = h;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t thr = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull && keys[j] >= thr);
    int total_k = 0;
    int rank = rpart_excl_scan(kept, s.scan_w, total_k);
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull && keys[j] >= thr) store(rank++, keys[j]);
}

template <int Items, class Store>
__device__ void rpart_select_fast(const uint64_t (&keys)[Items], int count, int K, RpartStorage& s, Store store) {
    static_assert(Items <= 16, "bitmask fits 16 bits");
    if (count <= K) {
        rpart_select_exact(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t highest = 0u;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const uint32_t hi = (uint32_t) (keys[j] >> 32);
        if (keys[j] != 0ull && hi > highest) highest = hi;
    }
    highest = rpart_warp_max(highest);
    if (lane == 0) s.temp.diff[warp] = highest;
    __syncthreads();
    if (warp == 0) {
        highest = rpart_warp_max(lane < 8 ? s.temp.diff[lane] : 0u);
        if (lane == 0) s.anchor = highest > (4u << 23) ? (uint64_t) (highest - (4u << 23)) : 0ull;
    }
    __syncthreads();
    const uint32_t base = (uint32_t) s.anchor;
    auto bin_for = [&](uint64_t key) -> uint32_t {
        const uint32_t sc = (uint32_t) (key >> 32);
        const uint32_t d = (sc > base ? sc - base : 0u) >> 17;
        return d < 255u ? d : 255u;
    };
#pragma unroll
    for (int c = 0; c < 4; ++c) s.temp.hist[c][tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull) atomicAdd(&s.temp.hist[warp & 3][(int) bin_for(keys[j])], 1);
    __syncthreads();
    const int n = s.temp.hist[0][tid] + s.temp.hist[1][tid] + s.temp.hist[2][tid] + s.temp.hist[3][tid];
    __syncthreads();
    int total = 0;
    const int below = rpart_excl_scan(n, s.scan_w, total);
    const int above = count - below - n;
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const uint32_t cutoff = (uint32_t) s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        rpart_select_exact(keys, count, K, s, store);
        return;
    }
    uint32_t in_mask = 0u, eq_mask = 0u;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] == 0ull) continue;
        const uint32_t bin = bin_for(keys[j]);
        if (bin > cutoff || (keep == boundary && bin == cutoff)) in_mask |= (1u << j);
        else if (bin == cutoff) eq_mask |= (1u << j);
    }
    int total_packed = 0;
    const int rank = rpart_excl_scan((__popc(in_mask) << 16) + __popc(eq_mask), s.scan_w, total_packed);
    uint64_t* ties = s.temp.ties;
    int pos_i = rank >> 16, pos_t = rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in_mask & (1u << j)) store(pos_i++, keys[j]);
        if (eq_mask & (1u << j)) ties[pos_t++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (int) (ties[p] > key);
        if (better < keep) store(K - keep + better, key);
    }
}

struct SmemRadixPart {
    RpartStorage s;
    uint64_t sel[RPART_KMAX];
    union {
        uint64_t cand[RPART_CAND];
        uint32_t bits[RPART_WIN_WORDS];
    } u;
    uint64_t wmin[8];
};

__global__ void __launch_bounds__(RPART_T, 4) block_topk_radix_part_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap,
    int32_t* __restrict__ ids) {
    __shared__ SmemRadixPart m;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += RPART_T) out[j] = j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int tail_cells = n_kv - n_bid * R;
    const int K_full = (width + R - 1) / R;   // <= RPART_KMAX (513)

    auto min_sel = [&](int K_n, uint64_t skip_key) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += RPART_T) {
            const uint64_t v = m.sel[i];
            if (v != skip_key && v < mn) mn = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    // Partition 0: blocks [0, min(RPART_PART, n_bid))
    {
        const int p0 = n_bid < RPART_PART ? n_bid : RPART_PART;
        uint64_t keys[RPART_ITEMS];
#pragma unroll
        for (int j = 0; j < RPART_ITEMS; ++j) {
            const int i = j * RPART_T + tid;
            keys[j] = i < p0 ? rpart_key(__ldg(sc + i), i) : 0ull;
        }
        rpart_select_fast(keys, p0, K_full, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }

    // Streaming partitions for n_bid > RPART_PART (zero extra persistent VRAM)
    if (n_bid > RPART_PART) {
        uint64_t kth_min = min_sel(K_full, 0ull);
        int cand_cnt = 0;
        auto flush_cand = [&]() {
            if (cand_cnt == 0) return;
            const int total_m = K_full + cand_cnt;   // <= 513 + 1024 = 1537 -> 7 items/thread
            uint64_t mkeys[7];
#pragma unroll
            for (int j = 0; j < 7; ++j) {
                const int idx = j * RPART_T + tid;
                if (idx < K_full) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = m.u.cand[idx - K_full];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            rpart_select_fast(mkeys, total_m, K_full, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
            __syncthreads();
            kth_min = min_sel(K_full, 0ull);
            cand_cnt = 0;
        };
        for (int base_b = RPART_PART; base_b < n_bid; base_b += RPART_PART) {
            const int pcnt = (n_bid - base_b) < RPART_PART ? (n_bid - base_b) : RPART_PART;
            uint64_t keys[RPART_ITEMS];
            uint32_t surv_mask = 0u;
#pragma unroll
            for (int j = 0; j < RPART_ITEMS; ++j) {
                const int i = j * RPART_T + tid;
                if (i < pcnt) {
                    const uint64_t k = rpart_key(__ldg(sc + base_b + i), base_b + i);
                    keys[j] = k;
                    if (k > kth_min) surv_mask |= (1u << j);
                } else {
                    keys[j] = 0ull;
                }
            }
            int n_surv = 0;
            const int pos = rpart_excl_scan(__popc(surv_mask), m.s.scan_w, n_surv);
            if (n_surv == 0) continue;
            if (n_surv <= RPART_CAND) {
                if (cand_cnt + n_surv > RPART_CAND) flush_cand();
                int wp = cand_cnt + pos;
#pragma unroll
                for (int j = 0; j < RPART_ITEMS; ++j)
                    if (surv_mask & (1u << j)) m.u.cand[wp++] = keys[j];
                cand_cnt += n_surv;
                __syncthreads();
                if (cand_cnt >= RPART_KMAX) flush_cand();
            } else {
                // Rare: > 1024 survivors in one partition -> reduce this partition to its top K_full, then merge
                flush_cand();
                rpart_select_fast(keys, pcnt, K_full, m.s, [&](int r, uint64_t k) { m.u.cand[r] = k; });
                cand_cnt = K_full;
                __syncthreads();
                flush_cand();
            }
        }
        flush_cand();
    }

    // Exact combination of top K_full complete blocks with tail block n_bid (0-diff vs block_topk_kernel for ALL scores)
    const uint64_t min0 = min_sel(K_full, 0ull);
    int cutoff_blk = rpart_id(min0);
    int cutoff_cells = width - (K_full - 1) * R;
    int tail_emit = 0;
    uint64_t drop_key = 0ull;
    bool filter_gt_tail = false;
    uint64_t tail_key = 0ull;

    if (tail_cells > 0) {
        tail_key = rpart_key(__ldg(sc + n_bid), n_bid);
        int my_gt = 0;
        for (int i = tid; i < K_full; i += RPART_T) my_gt += (int) (m.sel[i] > tail_key);
        int tail_better = 0;
        (void) rpart_excl_scan(my_gt, m.s.scan_w, tail_better);
        if (tail_better * R < width) {
            const int rem = width - tail_better * R;
            if (rem <= tail_cells) {
                // Tail block is itself the cutoff block
                filter_gt_tail = true;
                cutoff_blk = -1;
                cutoff_cells = R;
                tail_emit = rem;
            } else {
                // Tail block gets all its cells; remaining come from complete blocks
                tail_emit = tail_cells;
                const int from_c = width - tail_cells;
                const int K_c = (from_c + R - 1) / R;
                if (K_c == K_full) {
                    cutoff_blk = rpart_id(min0);
                    cutoff_cells = from_c - (K_full - 1) * R;
                } else {
                    // K_c == K_full - 1: drop the K_full-th best complete block (min0)
                    drop_key = min0;
                    const uint64_t min1 = min_sel(K_full, min0);
                    cutoff_blk = rpart_id(min1);
                    cutoff_cells = from_c - (K_c - 1) * R;
                }
            }
        }
    }

    // Windowed ascending cell emit (16,384 blocks/window -> 1 pass up to 64K context, unlimited context length)
    int run_base = 0;
    for (int wb0 = 0; wb0 < n_bid; wb0 += RPART_WIN_BLOCKS) {
        const int wlim = (n_bid - wb0) < RPART_WIN_BLOCKS ? (n_bid - wb0) : RPART_WIN_BLOCKS;
        const int words = (wlim + 31) / 32;
        for (int i = tid; i < words; i += RPART_T) m.u.bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < K_full; i += RPART_T) {
            const uint64_t k = m.sel[i];
            if (k == drop_key) continue;
            if (filter_gt_tail && !(k > tail_key)) continue;
            const int b = rpart_id(k) - wb0;
            if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        const int per = (words + RPART_T - 1) / RPART_T;
        const int w0 = tid * per;
        const int w1 = (w0 + per < words) ? (w0 + per) : words;
        int c = 0;
        for (int w = w0; w < w1; ++w) c += __popc(m.u.bits[w]);
        int win_total = 0;
        int run = run_base + rpart_excl_scan(c, m.s.scan_w, win_total);
        for (int w = w0; w < w1; ++w) {
            uint32_t bm = m.u.bits[w];
            while (bm != 0u) {
                const int bit = __ffs((int) bm) - 1;
                bm &= bm - 1u;
                const int b = wb0 + w * 32 + bit;
                int at = run * R;
                if (cutoff_blk >= 0 && b > cutoff_blk) at -= (R - cutoff_cells);
                const int nc = (b == cutoff_blk) ? cutoff_cells : R;
                for (int k = 0; k < nc; ++k) out[at + k] = b * R + k;
                ++run;
            }
        }
        run_base += win_total;
        if (wb0 + RPART_WIN_BLOCKS < n_bid) __syncthreads();
    }
    if (tail_emit > 0) {
        const int head = width - tail_emit;
        for (int k = tid; k < tail_emit; k += RPART_T) out[head + k] = n_bid * R + k;
    }
}

bool radix_topk_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_RADIX_TOPK");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

// ========================================================================================================
// Pillar L02: Universal sm_80+ 2-Launch Streaming Histogram-Filter + L2-Survivor Exact Top-K
// & Fused Indexer Prologue (0-ULP bit-identical, zero static __device__ globals, zero cudaMemsetAsync)
// ========================================================================================================
constexpr int L02_MAXQ = 16;
constexpr int L02_HIST_BINS = 1024;
constexpr int L02_HIST_STRIDE = 2056;       // [0..1023]: hist / hist_lo, [1024..2047]: hist_hi (bitplane), [2048]: bad
constexpr int L02_BORDER_CAP = 2048;
constexpr int L02_WIN_WORDS = 4096;         // 4096 x 32 = 131,072 blocks (512K cells in 1 bitmap pass!)
constexpr int L02_WIN_BLOCKS = L02_WIN_WORDS * 32;
constexpr uint32_t L02_HIST_BASE = 0xB7000000u;   // order_key(2^-17): sign=1, exp=110
constexpr uint32_t L02_HIST_SHIFT = 19u;          // 4 mantissa bits -> 16 sub-bins/exponent across exp 110..172

__device__ __forceinline__ int l02_hist_bin(uint32_t k) {
    if (k < L02_HIST_BASE) return 0;
    const uint32_t d = (k - L02_HIST_BASE) >> L02_HIST_SHIFT;
    return d < 1022u ? (int) (d + 1u) : 1023;
}
__device__ __forceinline__ uint32_t l02_hist_bin_lo(int bin) {
    return bin <= 0 ? 0u : (L02_HIST_BASE + ((uint32_t) (bin - 1) << L02_HIST_SHIFT));
}
__device__ __forceinline__ uint32_t l02_hist_bin_hi(int bin) {
    return bin >= 1023 ? 0xffffffffu : (L02_HIST_BASE + ((uint32_t) bin << L02_HIST_SHIFT) - 1u);
}

template <bool FP16>
__device__ __forceinline__ float4 load_pooled_f4_cs(const float* __restrict__ pooled, int64_t b, int lane) {
    if constexpr (FP16) {
        const __half2* hp = reinterpret_cast<const __half2*>(pooled) + b * (IDX_DIM / 2) + lane * 2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(hp));
        const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
        const float2 a = __half22float2(h0);
        const float2 c = __half22float2(h1);
        return make_float4(a.x, a.y, c.x, c.y);
#else
        const float2 a = __half22float2(hp[0]);
        const float2 c = __half22float2(hp[1]);
        return make_float4(a.x, a.y, c.x, c.y);
#endif
    } else {
        const float4* p = reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return __ldcs(p);
#else
        return *p;
#endif
    }
}

__device__ __forceinline__ int l02_excl_scan1024(int v, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = wsum[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        wsum[lane] = z - w;
        if (lane == 31) wsum[32] = z;
    }
    __syncthreads();
    const int r = wsum[warp] + x - v;
    total = wsum[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ uint64_t l02_min_u64_1024(uint64_t v, uint64_t* wmin) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint64_t y = __shfl_xor_sync(0xffffffffu, v, o);
        if (y < v) v = y;
    }
    if (lane == 0) wmin[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint64_t g = wmin[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, g, o);
            if (y < g) g = y;
        }
        if (lane == 0) wmin[0] = g;
    }
    __syncthreads();
    const uint64_t out = wmin[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t l02_max_u32_1024(uint32_t v, uint64_t* wmin) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = rpart_warp_max(v);
    if (lane == 0) wmin[warp] = (uint64_t) v;
    __syncthreads();
    if (warp == 0) {
        const uint32_t g = rpart_warp_max((uint32_t) wmin[lane]);
        if (lane == 0) wmin[0] = (uint64_t) g;
    }
    __syncthreads();
    const uint32_t out = (uint32_t) wmin[0];
    __syncthreads();
    return out;
}

struct SmemDecode2L {
    uint64_t sel[RPART_KMAX];      // 513 * 8 = 4,104 B
    int wsum[33];                  // 132 B
    uint64_t wmin[32];             // 256 B
    int meta[8];                   // [0]:cutoff_bin [1]:above [2]:border_cnt [3]:in_cnt [4]:bd_cnt [5]:sub_cut [6]:bdry [7]:keep
    uint64_t r64[3];               // [0]:anchor [1]:prefix [2]:mask
    union {
        int hist[L02_HIST_BINS];   // 4,096 B
        struct {
            uint64_t border[L02_BORDER_CAP];  // 16,384 B
            int rhist[256];                   //  1,024 B
            uint64_t ties[256];               //  2,048 B
            uint32_t diff[64];                //    256 B
        } bd;
        struct {
            int rhist[256];
            uint32_t prefix;
            int above;
            int digit;
        } ov;
        uint32_t bits[L02_WIN_WORDS];         // 16,384 B
    } u;
};

__device__ void l02_rpart1024_select_exact(const uint64_t (&keys)[2], int count, int K,
                                           int* rhist, uint32_t* diff_smem, int* wsum, uint64_t* r64, int* meta,
                                           uint64_t* dst) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (count <= K) {
        int kept = (keys[0] != 0ull ? 1 : 0) + (keys[1] != 0ull ? 1 : 0);
        int tot = 0;
        int rank = l02_excl_scan1024(kept, wsum, tot);
        if (keys[0] != 0ull) dst[rank++] = keys[0];
        if (keys[1] != 0ull) dst[rank++] = keys[1];
        __syncthreads();
        return;
    }
    if (tid == 0) r64[0] = keys[0] != 0ull ? keys[0] : keys[1];
    __syncthreads();
    if (r64[0] == 0ull) {
        __syncthreads();
        const uint64_t mine = keys[0] != 0ull ? keys[0] : keys[1];
        if (mine != 0ull) atomicMax(reinterpret_cast<unsigned long long*>(&r64[0]), (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = r64[0];
    uint64_t diff = 0ull;
    if (keys[0] != 0ull) diff |= (keys[0] ^ anchor);
    if (keys[1] != 0ull) diff |= (keys[1] ^ anchor);
    const uint32_t low = rpart_warp_or((uint32_t) diff);
    const uint32_t high = rpart_warp_or((uint32_t) (diff >> 32));
    if (lane == 0) {
        diff_smem[warp] = low;
        diff_smem[32 + warp] = high;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t lo = rpart_warp_or(diff_smem[lane]);
        const uint32_t hi = rpart_warp_or(diff_smem[32 + lane]);
        if (lane == 0) {
            const int bit = hi ? (63 - __clz(hi)) : (lo ? (31 - __clz(lo)) : 0);
            const int sh = (bit / 8) * 8;
            meta[5] = sh;
            r64[2] = sh >= 56 ? 0ull : (~uint64_t(0) << (sh + 8));
            r64[1] = anchor & r64[2];
            meta[7] = K;
            meta[6] = -1;
        }
    }
    __syncthreads();
    for (int shift = meta[5]; shift >= 0; shift -= 8) {
        if (tid < 256) rhist[tid] = 0;
        __syncthreads();
        const uint64_t mask = r64[2], prefix = r64[1];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint64_t key = keys[j];
            const int bin = (key != 0ull && (key & mask) == prefix) ? (int) ((key >> shift) & 255u) : -1;
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&rhist[bin], __popc(same));
        }
        __syncthreads();
        const int h = tid < 256 ? rhist[tid] : 0;
        int total = 0;
        const int below = l02_excl_scan1024(h, wsum, total);
        const int above = total - below - h;
        const int rem = meta[7];
        if (tid < 256 && above < rem && above + h >= rem) {
            r64[1] = prefix | ((uint64_t) tid << shift);
            r64[2] = mask | (uint64_t(255u) << shift);
            meta[7] = rem - above;
            meta[6] = h;
        }
        __syncthreads();
        if (meta[6] == meta[7]) break;
    }
    const uint64_t thr = r64[1];
    const int kept = (keys[0] != 0ull && keys[0] >= thr ? 1 : 0) + (keys[1] != 0ull && keys[1] >= thr ? 1 : 0);
    int total_k = 0;
    int rank = l02_excl_scan1024(kept, wsum, total_k);
    if (keys[0] != 0ull && keys[0] >= thr) dst[rank++] = keys[0];
    if (keys[1] != 0ull && keys[1] >= thr) dst[rank++] = keys[1];
    __syncthreads();
}

template <bool SINGLE_BIN>
__device__ void l02_rpart1024_select_fast(const uint64_t (&keys)[2], int count, int K,
                                          int* rhist, uint64_t* ties, uint32_t* diff_smem,
                                          int* wsum, uint64_t* wmin, uint64_t* r64, int* meta, uint64_t* dst) {
    const int tid = threadIdx.x, lane = tid & 31;
    if (count <= K) {
        l02_rpart1024_select_exact(keys, count, K, rhist, diff_smem, wsum, r64, meta, dst);
        return;
    }
    uint32_t base = 0u;
    if constexpr (!SINGLE_BIN) {
        uint32_t hi = 0u;
        if (keys[0] != 0ull) { const uint32_t s0 = (uint32_t) (keys[0] >> 32); if (s0 > hi) hi = s0; }
        if (keys[1] != 0ull) { const uint32_t s1 = (uint32_t) (keys[1] >> 32); if (s1 > hi) hi = s1; }
        const uint32_t highest = l02_max_u32_1024(hi, wmin);
        base = highest > (4u << 23) ? (highest - (4u << 23)) : 0u;
    }
    auto bin_for = [&](uint64_t key) -> uint32_t {
        const uint32_t sc = (uint32_t) (key >> 32);
        if constexpr (SINGLE_BIN) {
            return (sc >> 11) & 255u;
        } else {
            const uint32_t d = (sc > base ? sc - base : 0u) >> 17;
            return d < 255u ? d : 255u;
        }
    };
    if (tid < 256) rhist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int bin = keys[j] != 0ull ? (int) bin_for(keys[j]) : -1;
        const unsigned same = __match_any_sync(0xffffffffu, bin);
        if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&rhist[bin], __popc(same));
    }
    __syncthreads();
    const int n = tid < 256 ? rhist[tid] : 0;
    int total = 0;
    const int below = l02_excl_scan1024(n, wsum, total);
    const int above = count - below - n;
    if (tid < 256 && above < K && above + n >= K) {
        meta[5] = tid;
        meta[6] = n;
        meta[7] = K - above;
    }
    __syncthreads();
    const uint32_t cutoff = (uint32_t) meta[5];
    const int boundary = meta[6], keep = meta[7];
    if (boundary > 256 && keep != boundary) {
        l02_rpart1024_select_exact(keys, count, K, rhist, diff_smem, wsum, r64, meta, dst);
        return;
    }
    uint32_t in_mask = 0u, eq_mask = 0u;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (keys[j] == 0ull) continue;
        const uint32_t b = bin_for(keys[j]);
        if (b > cutoff || (keep == boundary && b == cutoff)) in_mask |= (1u << j);
        else if (b == cutoff) eq_mask |= (1u << j);
    }
    int tot_packed = 0;
    const int rank = l02_excl_scan1024((__popc(in_mask) << 16) + __popc(eq_mask), wsum, tot_packed);
    int pos_i = rank >> 16, pos_t = rank & 65535;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (in_mask & (1u << j)) dst[pos_i++] = keys[j];
        if (eq_mask & (1u << j)) ties[pos_t++] = keys[j];
    }
    if (keep == boundary) {
        __syncthreads();
        return;
    }
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (int) (ties[p] > key);
        if (better < keep) dst[K - keep + better] = key;
    }
    __syncthreads();
}

// Tail combination + 1024-thread windowed ascending bitmap emit (512K context in 1 pass, unlimited max ctx).
__device__ void l02_combine_and_emit1024(uint64_t* sel, const int32_t* cert_in, int n_cert_in, int K_have,
                                         int rem_width, int n_bid, int w_tail, float tail_score, int width,
                                         int* wsum, uint64_t* wmin, uint32_t* bits, int32_t* __restrict__ out) {
    const int tid = threadIdx.x;
    auto min_sel = [&](int K_n, uint64_t skip_key) -> uint64_t {
        uint64_t mn = ~0ull;
        if (tid < K_n) {
            const uint64_t v = sel[tid];
            if (v != skip_key) mn = v;
        }
        return l02_min_u64_1024(mn, wmin);
    };
    const int K_rem = (rem_width + R - 1) / R;
    const uint64_t min0 = K_have > 0 ? min_sel(K_have, 0ull) : 0ull;
    int cutoff_blk = K_have > 0 ? rpart_id(min0) : -1;
    int cutoff_cells = K_have > 0 ? (rem_width - (K_rem - 1) * R) : 0;
    int tail_emit = 0;
    uint64_t drop_key = 0ull;
    bool filter_gt_tail = false;
    uint64_t tail_key = 0ull;

    if (w_tail > 0) {
        tail_key = rpart_key(tail_score, n_bid);
        const int my_gt = (tid < K_have && sel[tid] > tail_key) ? 1 : 0;
        int tail_better = 0;
        (void) l02_excl_scan1024(my_gt, wsum, tail_better);
        if (tail_better * R < rem_width) {
            const int rem = rem_width - tail_better * R;
            if (rem <= w_tail) {
                filter_gt_tail = true;
                cutoff_blk = -1;
                cutoff_cells = R;
                tail_emit = rem;
            } else {
                tail_emit = w_tail;
                const int from_c = rem_width - w_tail;
                const int K_c = (from_c + R - 1) / R;
                if (K_c == K_have) {
                    cutoff_blk = K_have > 0 ? rpart_id(min0) : -1;
                    cutoff_cells = from_c - (K_c - 1) * R;
                } else {
                    drop_key = min0;
                    const uint64_t min1 = min_sel(K_have, min0);
                    cutoff_blk = rpart_id(min1);
                    cutoff_cells = from_c - (K_c - 1) * R;
                }
            }
        }
    }

    int run_base = 0;
    for (int wb0 = 0; wb0 < n_bid; wb0 += L02_WIN_BLOCKS) {
        const int wlim = (n_bid - wb0) < L02_WIN_BLOCKS ? (n_bid - wb0) : L02_WIN_BLOCKS;
        const int words = (wlim + 31) / 32;
        for (int i = tid; i < words; i += 1024) bits[i] = 0u;
        __syncthreads();
        if (cert_in != nullptr && tid < n_cert_in) {
            const int b = cert_in[tid] - wb0;
            if (b >= 0 && b < wlim) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        if (tid < K_have) {
            const uint64_t k = sel[tid];
            if (k != drop_key && (!filter_gt_tail || (k > tail_key))) {
                const int b = rpart_id(k) - wb0;
                if (b >= 0 && b < wlim) atomicOr(&bits[b >> 5], 1u << (b & 31));
            }
        }
        __syncthreads();
        const int per = (words + 1023) / 1024;
        const int w0 = tid * per;
        const int w1 = (w0 + per < words) ? (w0 + per) : words;
        int c = 0;
        for (int w = w0; w < w1; ++w) c += __popc(bits[w]);
        int win_total = 0;
        int run = run_base + l02_excl_scan1024(c, wsum, win_total);
        for (int w = w0; w < w1; ++w) {
            uint32_t bm = bits[w];
            while (bm != 0u) {
                const int bit = __ffs((int) bm) - 1;
                bm &= bm - 1u;
                const int b = wb0 + w * 32 + bit;
                int at = run * R;
                if (cutoff_blk >= 0 && b > cutoff_blk) at -= (R - cutoff_cells);
                const int nc = (b == cutoff_blk) ? cutoff_cells : R;
#pragma unroll
                for (int k = 0; k < R; ++k) {
                    if (k < nc) out[at + k] = b * R + k;
                }
                ++run;
            }
        }
        run_base += win_total;
        if (wb0 + L02_WIN_BLOCKS < n_bid) __syncthreads();
    }
    if (tail_emit > 0 && tid < tail_emit) {
        out[width - tail_emit + tid] = n_bid * R + tid;
    }
}

// Launch 1A (Fused Score + 10-bit Histogram, NQ = 1..4): reads `pooled` ONCE for all NQ queries with L2 streaming hint.
template <int NQ, bool FP16>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
qsa_decode_score_hist_rows_kernel(const float* pooled_, const float* dead_, const float* q_idx_,
                                  const int32_t* steps_, int nq, int64_t max_blocks,
                                  float* scores_out_, int32_t* d_hist_) {
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT pooled = pooled_;
    const float* SLENDER_PDL_RESTRICT dead = dead_;
    const float* SLENDER_PDL_RESTRICT q_idx = q_idx_;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;
    float* SLENDER_PDL_RESTRICT scores_out = scores_out_;
    int32_t* SLENDER_PDL_RESTRICT d_hist = d_hist_;

    __shared__ int64_t s_nkv[NQ], s_nbid[NQ], s_width[NQ];
    __shared__ int s_hist[NQ][L02_HIST_BINS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
        s_width[tid] = steps[tid * kStepCount + kStepWidth];
    }
    __syncthreads();

    int64_t top = -1;
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (qi < nq && s_nkv[qi] > s_width[qi]) {
            if (s_nbid[qi] > top) top = s_nbid[qi];
        }
    }
    if (top < 0 || (int64_t) blockIdx.x * SCORE_WARPS > top) {
        pdl_trigger();
        return;
    }

#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (qi < nq && s_nkv[qi] > s_width[qi]) {
            for (int i = tid; i < L02_HIST_BINS; i += SCORE_WARPS * 32) s_hist[qi][i] = 0;
        }
    }
    __syncthreads();

    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            qr[qi][h] = (qi < nq && s_nkv[qi] > s_width[qi])
                            ? *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                            : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;

    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= top && b < max_blocks; b += wstride) {
        const float4 kp = load_pooled_f4_cs<FP16>(pooled, b, lane);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            if (s_nkv[qi] <= s_width[qi]) continue;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + qsa_dpp_xor_f32<16>(hi16 ? d[i] : d[i + 2]);
            float r = (hi8 ? r2[1] : r2[0]) + qsa_dpp_xor_f32<8>(hi8 ? r2[0] : r2[1]);
            r += qsa_dpp_xor_f32<4>(r);
            r += qsa_dpp_xor_f32<2>(r);
            r += qsa_dpp_xor_f32<1>(r);
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                scores_out[qi * max_blocks + b] = score;
                if (b < n_bid) atomicAdd(&s_hist[qi][l02_hist_bin(order_key(score))], 1);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (qi < nq && s_nkv[qi] > s_width[qi]) {
            int32_t* gh = d_hist + qi * L02_HIST_STRIDE;
            for (int i = tid; i < L02_HIST_BINS; i += SCORE_WARPS * 32) {
                const int v = s_hist[qi][i];
                if (v != 0) atomicAdd(&gh[i], v);
            }
        }
    }
    pdl_trigger();
}

// Launch 1B (Fused Score + 10-bit Histogram, nq = 5..16): grid = (grid_x, nq), 4 KiB SMEM.
template <bool FP16>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
qsa_decode_score_hist_multi_kernel(const float* pooled_, const float* dead_, const float* q_idx_,
                                   const int32_t* steps_, int64_t max_blocks,
                                   float* scores_out_, int32_t* d_hist_) {
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT pooled = pooled_;
    const float* SLENDER_PDL_RESTRICT dead = dead_;
    const float* SLENDER_PDL_RESTRICT q_idx = q_idx_;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;
    float* SLENDER_PDL_RESTRICT scores_out = scores_out_;
    int32_t* SLENDER_PDL_RESTRICT d_hist = d_hist_;

    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width || (int64_t) blockIdx.x * SCORE_WARPS > n_bid) {
        pdl_trigger();
        return;
    }
    __shared__ int s_hist[L02_HIST_BINS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < L02_HIST_BINS; i += SCORE_WARPS * 32) s_hist[i] = 0;
    __syncthreads();

    float4 qr[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h)
        qr[h] = *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4);
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    float* out_q = scores_out + qi * max_blocks;

    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= n_bid && b < max_blocks; b += wstride) {
        const float4 k4 = (b == n_bid) ? kd : load_pooled_f4_cs<FP16>(pooled, b, lane);
        float d[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = qr[h];
            d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
        float r2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            r2[i] = (hi16 ? d[i + 2] : d[i]) + qsa_dpp_xor_f32<16>(hi16 ? d[i] : d[i + 2]);
        float r = (hi8 ? r2[1] : r2[0]) + qsa_dpp_xor_f32<8>(hi8 ? r2[0] : r2[1]);
        r += qsa_dpp_xor_f32<4>(r);
        r += qsa_dpp_xor_f32<2>(r);
        r += qsa_dpp_xor_f32<1>(r);
        const float s1 = __shfl_sync(0xffffffffu, r, 8);
        const float s2 = __shfl_sync(0xffffffffu, r, 16);
        const float s3 = __shfl_sync(0xffffffffu, r, 24);
        if (lane == 0) {
            float score = 0.0f;
            score += r > 0.0f ? r : 0.0f;
            score += s1 > 0.0f ? s1 : 0.0f;
            score += s2 > 0.0f ? s2 : 0.0f;
            score += s3 > 0.0f ? s3 : 0.0f;
            if (b == n_bid && n_kv % R != 0) score += 1e9f;
            out_q[b] = score;
            if (b < n_bid) atomicAdd(&s_hist[l02_hist_bin(order_key(score))], 1);
        }
    }
    __syncthreads();
    int32_t* gh = d_hist + qi * L02_HIST_STRIDE;
    for (int i = tid; i < L02_HIST_BINS; i += SCORE_WARPS * 32) {
        const int v = s_hist[i];
        if (v != 0) atomicAdd(&gh[i], v);
    }
    pdl_trigger();
}

// Launch 1C (Standalone Top-K Histogram-Only, grid = (grid_x, nq)): coalesced float4 + __match_any_sync warp agg.
__global__ void __launch_bounds__(256)
qsa_topk_hist_only_kernel(const float* scores_, const int32_t* steps_, int64_t max_blocks, int32_t* d_hist_) {
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT scores = scores_;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;
    int32_t* SLENDER_PDL_RESTRICT d_hist = d_hist_;

    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width || n_bid <= 0) {
        pdl_trigger();
        return;
    }
    __shared__ int s_hist[L02_HIST_BINS];
    const int tid = threadIdx.x, lane = tid & 31;
    for (int i = tid; i < L02_HIST_BINS; i += 256) s_hist[i] = 0;
    __syncthreads();

    const float* sc = scores + qi * max_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    const int head_req = (int) (((16u - (addr & 15u)) & 15u) >> 2);
    const int head = head_req < n_bid ? head_req : (int) n_bid;
    const int64_t rem = n_bid - head;
    const int64_t n_vec = rem >> 2;
    const int tail_rem = (int) (rem & 3);
    const float4* sc4 = reinterpret_cast<const float4*>(sc + head);

    if (blockIdx.x == 0) {
        if (tid < head) atomicAdd(&s_hist[l02_hist_bin(order_key(sc[tid]))], 1);
        if (tid < tail_rem) atomicAdd(&s_hist[l02_hist_bin(order_key(sc[head + (n_vec << 2) + tid]))], 1);
    }

    const int64_t step_v = (int64_t) gridDim.x * 256;
    for (int64_t base = (int64_t) blockIdx.x * 256; base < n_vec; base += step_v) {
        const int64_t vi = base + tid;
        const bool valid = vi < n_vec;
        const float4 v = valid ? __ldg(sc4 + vi) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int bin = valid ? l02_hist_bin(order_key(vals[e])) : -1;
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&s_hist[bin], __popc(same));
        }
    }
    __syncthreads();
    int32_t* gh = d_hist + qi * L02_HIST_STRIDE;
    for (int i = tid; i < L02_HIST_BINS; i += 256) {
        const int v = s_hist[i];
        if (v != 0) atomicAdd(&gh[i], v);
    }
    pdl_trigger();
}

// Launch 2 (Universal sm_80+ L2-Survivor Exact Resolve/Emit, <<<nq, 1024>>>, PDL-chained on sm_90+):
// Reads & clears d_hist (ZERO cudaMemsetAsync!), finds exact 10-bit cutoff bin in 1 scan, performs ONE coalesced
// float4 scan of L2-resident scores, runs exact rpart1024_select_fast over only the small borderline bucket (with
// exact radix fallback if border > 2048), combines tail exact, and emits strictly ascending cell IDs via bitmap!
__global__ void __launch_bounds__(1024)
qsa_decode_l2_resolve_emit_kernel(const float* scores_, const int32_t* steps_, int32_t* d_hist_,
                                  int64_t max_blocks, int64_t cap, int32_t* ids_) {
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT scores = scores_;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;
    int32_t* SLENDER_PDL_RESTRICT d_hist = d_hist_;
    int32_t* SLENDER_PDL_RESTRICT ids = ids_;

    __shared__ SmemDecode2L m;
    const int64_t qi = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31;
    int32_t* gh = d_hist + qi * L02_HIST_STRIDE;
    const int my_h = gh[tid];
    if (my_h != 0) gh[tid] = 0;

    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += 1024) out[j] = j;
        pdl_trigger();
        return;
    }

    const int w_tail = n_kv - n_bid * R;
    const int K_full = (width + R - 1) / R;
    const int K_have = n_bid < K_full ? n_bid : K_full;
    const float* sc = scores + qi * max_blocks;
    const float tail_score = w_tail > 0 ? __ldg(sc + n_bid) : 0.0f;

    // Step 1: Reverse 1024-bin suffix scan to find exact 10-bit cutoff bin [T_lo, T_hi].
    m.u.hist[1023 - tid] = my_h;
    if (tid < 8) m.meta[tid] = 0;
    __syncthreads();
    const int rev_cnt = m.u.hist[tid];
    int h_total = 0;
    const int excl = l02_excl_scan1024(rev_cnt, m.wsum, h_total);
    if (excl < K_have && excl + rev_cnt >= K_have) {
        m.meta[0] = 1023 - tid;   // cutoff_bin
        m.meta[1] = excl;         // above_blocks (< K_have <= 513)
        m.meta[2] = rev_cnt;      // border_blocks
    }
    __syncthreads();

    const int cutoff_bin = m.meta[0];
    const int above_blocks = m.meta[1];
    const int border_blocks = m.meta[2];
    const int K_rem = K_have - above_blocks;
    const uint32_t bin_lo_key = l02_hist_bin_lo(cutoff_bin);
    const uint32_t bin_hi_key = l02_hist_bin_hi(cutoff_bin);

    if (border_blocks <= L02_BORDER_CAP) {
        // Step 2 (Fast Path): ONE coalesced aligned float4 scan over L2-resident scores to collect certified-IN + borderline!
        const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
        const int head_req = (int) (((16u - (addr & 15u)) & 15u) >> 2);
        const int head = head_req < n_bid ? head_req : n_bid;
        const int rem_el = n_bid - head;
        const int n_vec = rem_el >> 2;
        const int tail_rem = rem_el & 3;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + head);

        auto push_item = [&](bool valid, float s, int b) {
            uint32_t k = 0u;
            bool is_in = false, is_bd = false;
            if (valid) {
                k = order_key(s);
                if (k >= bin_lo_key) {
                    if (k > bin_hi_key) is_in = true;
                    else is_bd = true;
                }
            }
            const unsigned m_in = __ballot_sync(0xffffffffu, is_in);
            if (m_in != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&m.meta[3], __popc(m_in));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_in) {
                    const int pos = base + __popc(m_in & ((1u << lane) - 1u));
                    m.sel[pos] = ((uint64_t) k << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
                }
            }
            const unsigned m_bd = __ballot_sync(0xffffffffu, is_bd);
            if (m_bd != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&m.meta[4], __popc(m_bd));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_bd) {
                    const int pos = base + __popc(m_bd & ((1u << lane) - 1u));
                    m.u.bd.border[pos] = ((uint64_t) k << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
                }
            }
        };

        if (head > 0) push_item(tid < head, tid < head ? __ldg(sc + tid) : 0.f, tid);
        for (int base_v = 0; base_v < n_vec; base_v += 1024) {
            const int vi = base_v + tid;
            const bool valid = vi < n_vec;
            const float4 v = valid ? __ldg(sc4 + vi) : make_float4(0.f, 0.f, 0.f, 0.f);
            const int b0 = head + (vi << 2);
            push_item(valid, v.x, b0 + 0);
            push_item(valid, v.y, b0 + 1);
            push_item(valid, v.z, b0 + 2);
            push_item(valid, v.w, b0 + 3);
        }
        if (tail_rem > 0) {
            const int b = head + (n_vec << 2) + tid;
            push_item(tid < tail_rem, tid < tail_rem ? __ldg(sc + b) : 0.f, b);
        }
        __syncthreads();

        // Step 3: Exact selection of top K_rem borderline blocks into m.sel[above_blocks .. K_have - 1].
        if (K_rem > 0) {
            const int n_bd = m.meta[4];
            if (n_bd <= K_rem) {
                if (tid < n_bd) m.sel[above_blocks + tid] = m.u.bd.border[tid];
                if (tid + 1024 < n_bd) m.sel[above_blocks + tid + 1024] = m.u.bd.border[tid + 1024];
                __syncthreads();
            } else {
                uint64_t keys[2];
                keys[0] = tid < n_bd ? m.u.bd.border[tid] : 0ull;
                keys[1] = (tid + 1024) < n_bd ? m.u.bd.border[tid + 1024] : 0ull;
                __syncthreads();
                if (cutoff_bin >= 1 && cutoff_bin <= 1022) {
                    l02_rpart1024_select_fast<true>(keys, n_bd, K_rem, m.u.bd.rhist, m.u.bd.ties, m.u.bd.diff,
                                                    m.wsum, m.wmin, m.r64, m.meta, m.sel + above_blocks);
                } else {
                    l02_rpart1024_select_fast<false>(keys, n_bd, K_rem, m.u.bd.rhist, m.u.bd.ties, m.u.bd.diff,
                                                     m.wsum, m.wmin, m.r64, m.meta, m.sel + above_blocks);
                }
            }
        }
    } else {
        // Step 2b (Adversarial Overflow Path, e.g. all-equal / all-negative > 2048 blocks in cutoff_bin):
        // Exact 4-pass warp-aggregated 8-bit radix select over bin == cutoff_bin on L2-resident scores.
        uint32_t prefix = 0u, hmask = 0u;
        int rad_above = 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) m.u.ov.rhist[tid] = 0;
            __syncthreads();
            for (int b0 = 0; b0 < n_bid; b0 += 1024) {
                const int b = b0 + tid;
                int digit = -1;
                if (b < n_bid) {
                    const uint32_t k = order_key(__ldg(sc + b));
                    if (k >= bin_lo_key && k <= bin_hi_key && (k & hmask) == prefix)
                        digit = (int) ((k >> shift) & 255u);
                }
                const unsigned same = __match_any_sync(0xffffffffu, digit);
                if (digit >= 0 && lane == __ffs(same) - 1) atomicAdd(&m.u.ov.rhist[digit], __popc(same));
            }
            __syncthreads();
            const int h = tid < 256 ? m.u.ov.rhist[255 - tid] : 0;
            int tot = 0;
            const int excl_r = l02_excl_scan1024(h, m.wsum, tot);
            const int need = K_rem - rad_above;
            if (tid < 256 && excl_r < need && excl_r + h >= need) {
                m.u.ov.digit = 255 - tid;
                m.u.ov.above = rad_above + excl_r;
            }
            __syncthreads();
            prefix |= ((uint32_t) m.u.ov.digit << shift);
            rad_above = m.u.ov.above;
            hmask |= (255u << shift);
        }
        const uint32_t thr = prefix;
        const int eq_budget = K_rem - rad_above;
        const int seg = (n_bid + 1023) / 1024;
        const int s0 = tid * seg < n_bid ? tid * seg : n_bid;
        const int s1 = (s0 + seg) < n_bid ? (s0 + seg) : n_bid;
        int my_gt = 0, my_eq = 0;
        for (int b = s0; b < s1; ++b) {
            const uint32_t k = order_key(__ldg(sc + b));
            if (k > thr) ++my_gt;
            else if (k == thr) ++my_eq;
        }
        int tot_eq = 0;
        const int eq_before = l02_excl_scan1024(my_eq, m.wsum, tot_eq);
        int eq_left = eq_budget - eq_before;
        if (eq_left < 0) eq_left = 0;
        if (eq_left > my_eq) eq_left = my_eq;
        int tot_sel = 0;
        int dst_p = l02_excl_scan1024(my_gt + eq_left, m.wsum, tot_sel);
        for (int b = s0; b < s1; ++b) {
            const uint32_t k = order_key(__ldg(sc + b));
            if (k > thr) {
                m.sel[dst_p++] = ((uint64_t) k << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
            } else if (k == thr && eq_left > 0) {
                m.sel[dst_p++] = ((uint64_t) k << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
                --eq_left;
            }
        }
        __syncthreads();
    }

    // Step 4: Exact tail combination + 1024-thread ascending bitmap emit.
    l02_combine_and_emit1024(m.sel, nullptr, 0, K_have, width, n_bid, w_tail, tail_score, width,
                             m.wsum, m.wmin, m.u.bits, out);
    pdl_trigger();
}

// ========================================================================================================
// Pillar L02: Fused Indexer Prologue Kernels (4 launches -> 2 launches, 0-ULP bit-identical!)
// ========================================================================================================
// Launch 1: Fused wiq (512 rows x n_q) + wik (128 rows x n_k) BF16 GEMV reading `x` once per RPB rows.
// Exact pair-loop ordered FMA + warp/block sum matches bf16_f32_mmvf_kernel<256> bit-for-bit!
template <int NT_MAX, int RPB, bool EXACT_1>
__global__ void __launch_bounds__(256)
qsa_idx_qk_proj_bf16_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ wiq,
                            const uint16_t* __restrict__ wik, float* q_out_, float* k_out_,
                            int n_in, int n_q, int n_k) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    constexpr int Q_BLOCKS = (IDX_HEADS * IDX_DIM) / RPB;   // 512 / RPB
    const bool is_k = (int) blockIdx.x >= Q_BLOCKS;
    const int r0 = (is_k ? ((int) blockIdx.x - Q_BLOCKS) : (int) blockIdx.x) * RPB;
    const uint16_t* wbase = is_k ? wik : wiq;
    const int n_tok = EXACT_1 ? 1 : (is_k ? n_k : n_q);

    // Prefetch weights for n_in == 2048 before pdl_wait() on sm_90+ when EXACT_1 (low register pressure).
    constexpr int PRE = (EXACT_1 && kPdlPrefetch) ? 4 : 0;
    uint32_t wpre[RPB][PRE > 0 ? PRE : 1];
    if constexpr (PRE == 4) {
        if (n_in == 2048) {
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wbase + (size_t) (r0 + r) * 2048);
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) wpre[r][qq] = __ldg(w2 + t + qq * 256);
            }
        }
    }
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT y = is_k ? k_out_ : q_out_;
    const int64_t ldy = is_k ? (int64_t) IDX_DIM : (int64_t) (IDX_HEADS * IDX_DIM);

    float acc[RPB][NT_MAX];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT_MAX; ++k) acc[r][k] = 0.0f;

    if (n_in == 2048) {
        if constexpr (EXACT_1) {
            float2 xv[4];
            const float2* x2 = reinterpret_cast<const float2*>(x);
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) xv[qq] = __ldg(x2 + t + qq * 256);
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wbase + (size_t) (r0 + r) * 2048);
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    const uint32_t wv = (PRE == 4) ? wpre[r][qq] : __ldg(w2 + t + qq * 256);
                    acc[r][0] = __fmaf_rn(f32_from_bf16((uint16_t) wv), xv[qq].x, acc[r][0]);
                    acc[r][0] = __fmaf_rn(f32_from_bf16((uint16_t) (wv >> 16)), xv[qq].y, acc[r][0]);
                }
            }
        } else {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const int pair = t + qq * 256;
                float2 xv[NT_MAX];
#pragma unroll
                for (int k = 0; k < NT_MAX; ++k)
                    xv[k] = k < n_tok ? __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair)
                                      : make_float2(0.f, 0.f);
#pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(wbase + (size_t) (r0 + r) * 2048) + pair);
                    const float w0 = f32_from_bf16((uint16_t) wv), w1 = f32_from_bf16((uint16_t) (wv >> 16));
#pragma unroll
                    for (int k = 0; k < NT_MAX; ++k) {
                        if (k < n_tok) {
                            acc[r][k] = __fmaf_rn(w0, xv[k].x, acc[r][k]);
                            acc[r][k] = __fmaf_rn(w1, xv[k].y, acc[r][k]);
                        }
                    }
                }
            }
        }
    } else {
        for (int pair = t; pair < n_in / 2; pair += 256) {
            float2 xv[NT_MAX];
#pragma unroll
            for (int k = 0; k < NT_MAX; ++k)
                xv[k] = (EXACT_1 || k < n_tok)
                            ? __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair)
                            : make_float2(0.f, 0.f);
#pragma unroll
            for (int r = 0; r < RPB; ++r) {
                const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(wbase + (size_t) (r0 + r) * n_in) + pair);
                const float w0 = f32_from_bf16((uint16_t) wv), w1 = f32_from_bf16((uint16_t) (wv >> 16));
#pragma unroll
                for (int k = 0; k < NT_MAX; ++k) {
                    if (EXACT_1 || k < n_tok) {
                        acc[r][k] = __fmaf_rn(w0, xv[k].x, acc[r][k]);
                        acc[r][k] = __fmaf_rn(w1, xv[k].y, acc[r][k]);
                    }
                }
            }
        }
    }

    __shared__ float partials[RPB][NT_MAX][8];
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
#pragma unroll
        for (int k = 0; k < NT_MAX; ++k) {
            if (EXACT_1 || k < n_tok) {
                float v = acc[r][k];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) partials[r][k][warp] = v;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
#pragma unroll
            for (int k = 0; k < NT_MAX; ++k) {
                if (EXACT_1 || k < n_tok) {
                    float v = lane < 8 ? partials[r][k][lane] : 0.0f;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (lane == 0) y[(size_t) k * ldy + r0 + r] = v;
                }
            }
        }
    }
    pdl_trigger();
}

template <bool FP16, bool SPLIT>
__device__ __forceinline__ void l02_store_pooled(float* __restrict__ pooled, size_t blk, int d, float y) {
    if constexpr (FP16) {
        reinterpret_cast<__half*>(pooled)[blk * IDX_DIM + d] = __float2half_rn(y);
    } else if constexpr (SPLIT) {
        const uint32_t u = __float_as_uint(y);
        uint16_t* p16 = reinterpret_cast<uint16_t*>(pooled) + blk * (2 * IDX_DIM);
        p16[d] = (uint16_t) (u >> 16);
        p16[IDX_DIM + d] = (uint16_t) (u & 0xffffu);
    } else {
        pooled[blk * IDX_DIM + d] = y;
    }
}

// Fast-math RoPE angle matching native_rope.cu & native_qsa_indexer.cu (compiled with --use_fast_math) bit-for-bit
// while keeping STACK:0 LOCAL:0 in qsa_select.cu (which is compiled without --use_fast_math for exact FP32 bounds).
__device__ __forceinline__ void l02_rope_scaled_angle_fm(float theta_extrap, float freq_scale, float corr_low,
                                                         float corr_high, float ext_factor, float mscale_in,
                                                         int pair, float& cos_out, float& sin_out) {
    float theta = freq_scale * theta_extrap;
    float mscale = mscale_in;
    if (ext_factor != 0.0f) {
        const float denom = corr_high - corr_low > 0.001f ? (corr_high - corr_low) : 0.001f;
        const float y = __fdividef((float) pair - corr_low, denom);
        const float clamped = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
        const float ramp_mix = (1.0f - clamped) * ext_factor;
        theta = theta * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * __logf(__fdividef(1.0f, freq_scale));
    }
    cos_out = __cosf(theta) * mscale;
    sin_out = __sinf(theta) * mscale;
}

// Launch 2: Fused q_idx RMSNorm+RoPE (4*n_q CTAs) + optional tail_snap copy + idx_append (1 CTA).
// 0-ULP bit-identical to native_qsa_rms_norm_rope + native_qsa_indexer_append_steps!
template <bool TAB, bool FP16, bool SPLIT>
__global__ void __launch_bounds__(256)
qsa_idx_prep_append_kernel(float* q_idx_, const float* __restrict__ q_gamma, const int32_t* q_pos_, int n_q_rows,
                           const float* k_raw_, const int32_t* k_pos_dev_, int k_pos_stride, int n_k, int pos_base,
                           const float* __restrict__ k_gamma, float epsilon,
                           float* tail_, float* dead_, float* pooled_, int32_t* block_pos_, float* tail_snap_dst_,
                           int max_cells, float theta_scale, float freq_scale, float corr_low, float corr_high,
                           float ext_factor, float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    pdl_wait();
    constexpr int ROT = 64;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if ((int) blockIdx.x < n_q_rows) {
        // Exact native_rope.cu:norm_rope_kernel<TAB> for n_cols=128, n_rot=64, in_stride=128 (in-place).
        float* SLENDER_PDL_RESTRICT row = q_idx_ + (size_t) blockIdx.x * IDX_DIM;
        const int32_t* SLENDER_PDL_RESTRICT q_pos = q_pos_;
        const float x_tid = tid < IDX_DIM ? row[tid] : 0.0f;
        const float x_hi = tid < (ROT / 2) ? row[tid + (ROT / 2)] : 0.0f;
        float partial = tid < IDX_DIM ? (x_tid * x_tid) : 0.0f;
        __shared__ float sums[32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) partial += __shfl_xor_sync(0xffffffffu, partial, o);
        if (lane == 0) sums[warp] = partial;
        __syncthreads();
        partial = lane < 8 ? sums[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) partial += __shfl_xor_sync(0xffffffffu, partial, o);
        const float scale = rsqrtf(partial / (float) IDX_DIM + epsilon);
        if (tid >= ROT && tid < IDX_DIM) {
            row[tid] = (scale * x_tid) * q_gamma[tid];
        } else if (tid < (ROT / 2)) {
            const int pair = tid;
            float a = (scale * x_tid) * q_gamma[pair];
            float b = (scale * x_hi) * q_gamma[pair + ROT / 2];
#if defined(__CUDA_ARCH__)
            asm volatile("mov.f32 %0, %1;" : "=f"(a) : "f"(a));
            asm volatile("mov.f32 %0, %1;" : "=f"(b) : "f"(b));
#endif
            float c, s;
            const int pos = q_pos[blockIdx.x];
            if (!(TAB && rope_tab_cs(rt, mrope_pos(mtab, pos, pair), pair, c, s))) {
                const float theta_extrap = mrope_pos(mtab, pos, pair) * __powf(theta_scale, (float) pair);
                l02_rope_scaled_angle_fm(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
            }
            float bs = b * s;
            float bc = b * c;
#if defined(__CUDA_ARCH__)
            asm volatile("mov.f32 %0, %1;" : "=f"(bs) : "f"(bs));
            asm volatile("mov.f32 %0, %1;" : "=f"(bc) : "f"(bc));
#endif
            row[pair] = fmaf(a, c, -bs);
            row[pair + ROT / 2] = fmaf(a, s, bc);
        }
        pdl_trigger();
        return;
    }

    // CTA n_q_rows: optional tail snapshot copy + exact native_qsa_indexer.cu:append_body<TAB, FP16, SPLIT>.
    const float* SLENDER_PDL_RESTRICT k_raw = k_raw_;
    const int32_t* SLENDER_PDL_RESTRICT k_pos_dev = k_pos_dev_;
    float* SLENDER_PDL_RESTRICT tail = tail_;
    float* SLENDER_PDL_RESTRICT dead = dead_;
    float* SLENDER_PDL_RESTRICT pooled = pooled_;
    int32_t* SLENDER_PDL_RESTRICT block_pos = block_pos_;
    if (tail_snap_dst_ != nullptr) {
        for (int j = tid; j < (R - 1) * IDX_DIM; j += 256) tail_snap_dst_[j] = tail[j];
        __syncthreads();
    }

    __shared__ float values[IDX_DIM];
    __shared__ float partials[32];
    const int d = tid;
    for (int step_idx = 0; step_idx < n_k; ++step_idx) {
        const int pos = k_pos_dev[(size_t) step_idx * k_pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = k_raw + (size_t) step_idx * IDX_DIM;
            const int slot = pos % R;
            float incoming = 0.0f;
            if (d < IDX_DIM) {
                incoming = __half2float(__float2half_rn(raw_step[d]));
                if (slot < R - 1) tail[slot * IDX_DIM + d] = incoming;
            }
            if (pos == 0 || slot == R - 1) {
                float mean = 0.0f;
                if (d < IDX_DIM) {
                    float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < R; ++j)
                        sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * IDX_DIM + d]);
                    mean = __fmaf_rn(0.25f, sum, 0.0f);
                }
                float sq = d < IDX_DIM ? (mean * mean) : 0.0f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                if (lane == 0) partials[warp] = sq;
                __syncthreads();
                sq = lane < 8 ? partials[lane] : 0.0f;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                const float scale = rsqrtf(sq / (float) IDX_DIM + epsilon);
                if (d < IDX_DIM) values[d] = scale * mean * k_gamma[d];
                __syncthreads();
                if (d < IDX_DIM) {
                    const int b = pos / R;
                    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
                    float y = values[d];
                    if (d < ROT) {
                        const int pair = d % (ROT / 2);
                        float c, s;
                        if (!(TAB && rope_tab_cs(rt, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
                            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) * __powf(theta_scale, (float) pair);
                            l02_rope_scaled_angle_fm(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                        }
                        const float a = values[pair], z = values[pair + ROT / 2];
                        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
                    }
                    l02_store_pooled<FP16, SPLIT>(pooled, (size_t) b, d, y);
                    if (pos == 0) dead[d] = y;
                    else l02_store_pooled<FP16, SPLIT>(pooled, (size_t) (b + 1), d, dead[d]);
                    if (d == 0 && pos != 0) *block_pos = rope_pos;
                }
            }
        }
        if (n_k > 1) __syncthreads();
    }
    pdl_trigger();
}

// Host helpers for Pillar L02 (zero static __device__ globals, multi-stream & graph-capture safe!)
int l02_sm_grid_x() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 64; }
    if (cached[dev] == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            cudaGetLastError();
            sms = 36;
        }
        int g = sms * 2;
        if (g < 32) g = 32;
        if (g > 128) g = 128;
        cached[dev] = g;
    }
    return cached[dev];
}

int32_t* l02_hist_workspace(cudaStream_t stream) {
    struct HistSlot {
        int device;
        cudaStream_t stream;
        int32_t* ptr;
    };
    static std::mutex mu;
    static std::vector<HistSlot> slots;
    static cudaStream_t init_streams[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return nullptr; }
    std::lock_guard<std::mutex> lock(mu);
    for (const HistSlot& s : slots) {
        if (s.device == dev && s.stream == stream) return s.ptr;
    }
    // One-time zero-initialized allocation for (dev, stream), safe during cudaStreamCaptureModeThreadLocal.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    int32_t* ptr = nullptr;
    const size_t bytes = (size_t) L02_MAXQ * L02_HIST_STRIDE * sizeof(int32_t);
    if (init_streams[dev] == nullptr) {
        (void) cudaStreamCreateWithFlags(&init_streams[dev], cudaStreamNonBlocking);
    }
    if (cudaMalloc(&ptr, bytes) == cudaSuccess && ptr != nullptr) {
        if (init_streams[dev] != nullptr) {
            (void) cudaMemsetAsync(ptr, 0, bytes, init_streams[dev]);
            (void) cudaStreamSynchronize(init_streams[dev]);
        } else {
            (void) cudaMemset(ptr, 0, bytes);
        }
        slots.push_back({dev, stream, ptr});
    } else {
        cudaGetLastError();
        ptr = nullptr;
    }
    if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&mode);
    return ptr;
}

bool qsa_block_topk_2launch_impl(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                 int64_t cap, const QsaShapes& s, int32_t* ids, cudaStream_t st) {
    if (nq <= 0) return true;
    if (nq > L02_MAXQ || s.idx_block != R || qsa_selection_width(kTopkMaxCells, s) > RPART_KMAX * R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || max_blocks <= 0)
        return false;
    int32_t* d_hist = l02_hist_workspace(st);
    if (d_hist == nullptr) return false;
    const unsigned gx = (unsigned) l02_sm_grid_x();
    launch_pdl(qsa_topk_hist_only_kernel, dim3(gx, (unsigned) nq), dim3(256), 0, st,
               scores, steps, max_blocks, d_hist);
    launch_pdl(qsa_decode_l2_resolve_emit_kernel, dim3((unsigned) nq), dim3(1024), 0, st,
               scores, steps, d_hist, max_blocks, cap, ids);
    return true;
}
#elif !defined(SLENDER_HIP_GFX906)
// ========================================================================================================
// Pillar A07: HIP Wave32 Multi-CU 2-Launch Streaming Histogram-Filter + L2-Survivor Exact Top-K
// & Multi-CTA SLENDER_SELECT_LONG Decode Engine (0-ULP bit-identical, zero hipMemsetAsync, graph-safe)
// ========================================================================================================
constexpr int HIP_RPART_KMAX = 513;
constexpr int HIP_L02_MAXQ = 16;
constexpr int HIP_L02_HIST_BINS = 1024;
constexpr int HIP_L02_HIST_STRIDE = 2056;
constexpr int HIP_L02_BORDER_CAP = 2048;
constexpr int HIP_L02_WIN_WORDS = 4096;
constexpr int HIP_L02_WIN_BLOCKS = HIP_L02_WIN_WORDS * 32;
constexpr uint32_t HIP_L02_HIST_BASE = 0xB7000000u;
constexpr uint32_t HIP_L02_HIST_SHIFT = 19u;

__device__ __forceinline__ int hip_l02_hist_bin(uint32_t k) {
    if (k < HIP_L02_HIST_BASE) return 0;
    const uint32_t d = (k - HIP_L02_HIST_BASE) >> HIP_L02_HIST_SHIFT;
    return d < 1022u ? (int) (d + 1u) : 1023;
}
__device__ __forceinline__ uint32_t hip_l02_hist_bin_lo(int bin) {
    return bin <= 0 ? 0u : (HIP_L02_HIST_BASE + ((uint32_t) (bin - 1) << HIP_L02_HIST_SHIFT));
}
__device__ __forceinline__ uint32_t hip_l02_hist_bin_hi(int bin) {
    return bin >= 1023 ? 0xffffffffu : (HIP_L02_HIST_BASE + ((uint32_t) bin << HIP_L02_HIST_SHIFT) - 1u);
}
__device__ __forceinline__ uint64_t hip_rpart_key(float s, int b) {
    return ((uint64_t) order_key(s) << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
}
__device__ __forceinline__ int hip_rpart_id(uint64_t k) {
    return (int) (0xffffffffu - (uint32_t) k);
}

// 1-cycle ballot-based exact Wave32 match_any for bin values in [-1, (1 << BITS) - 1].
template <int BITS>
__device__ __forceinline__ unsigned hip_match_any_bin(int val) {
    unsigned eq = 0xffffffffu;
#pragma unroll
    for (int bit = 0; bit < BITS; ++bit) {
        const int b = (val >> bit) & 1;
        const unsigned m = __ballot_sync(0xffffffffu, b);
        eq &= b ? m : ~m;
    }
    const int neg = (val < 0) ? 1 : 0;
    const unsigned mn = __ballot_sync(0xffffffffu, neg);
    eq &= neg ? mn : ~mn;
    return eq;
}

template <int O>
__device__ __forceinline__ uint64_t hip_dpp_xor_u64(uint64_t v) {
    const uint32_t lo = (uint32_t) qsa_dpp_xor_i32<O>((int) (uint32_t) v);
    const uint32_t hi = (uint32_t) qsa_dpp_xor_i32<O>((int) (uint32_t) (v >> 32));
    return ((uint64_t) hi << 32) | (uint64_t) lo;
}

__device__ __forceinline__ uint32_t hip_warp_or_u32(uint32_t v) {
    v |= (uint32_t) qsa_dpp_xor_i32<16>((int) v);
    v |= (uint32_t) qsa_dpp_xor_i32<8>((int) v);
    v |= (uint32_t) qsa_dpp_xor_i32<4>((int) v);
    v |= (uint32_t) qsa_dpp_xor_i32<2>((int) v);
    v |= (uint32_t) qsa_dpp_xor_i32<1>((int) v);
    return v;
}

__device__ __forceinline__ uint32_t hip_warp_max_u32(uint32_t v) {
    uint32_t y;
    y = (uint32_t) qsa_dpp_xor_i32<16>((int) v); if (y > v) v = y;
    y = (uint32_t) qsa_dpp_xor_i32<8>((int) v);  if (y > v) v = y;
    y = (uint32_t) qsa_dpp_xor_i32<4>((int) v);  if (y > v) v = y;
    y = (uint32_t) qsa_dpp_xor_i32<2>((int) v);  if (y > v) v = y;
    y = (uint32_t) qsa_dpp_xor_i32<1>((int) v);  if (y > v) v = y;
    return v;
}

__device__ __forceinline__ int hip_l02_excl_scan1024(int v, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = wsum[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        wsum[lane] = z - w;
        if (lane == 31) wsum[32] = z;
    }
    __syncthreads();
    const int r = wsum[warp] + x - v;
    total = wsum[32];
    __syncthreads();
    return r;
}

__device__ __forceinline__ uint64_t hip_l02_min_u64_1024(uint64_t v, uint64_t* wmin) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint64_t y;
    y = hip_dpp_xor_u64<16>(v); if (y < v) v = y;
    y = hip_dpp_xor_u64<8>(v);  if (y < v) v = y;
    y = hip_dpp_xor_u64<4>(v);  if (y < v) v = y;
    y = hip_dpp_xor_u64<2>(v);  if (y < v) v = y;
    y = hip_dpp_xor_u64<1>(v);  if (y < v) v = y;
    if (lane == 0) wmin[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint64_t g = wmin[lane];
        y = hip_dpp_xor_u64<16>(g); if (y < g) g = y;
        y = hip_dpp_xor_u64<8>(g);  if (y < g) g = y;
        y = hip_dpp_xor_u64<4>(g);  if (y < g) g = y;
        y = hip_dpp_xor_u64<2>(g);  if (y < g) g = y;
        y = hip_dpp_xor_u64<1>(g);  if (y < g) g = y;
        if (lane == 0) wmin[0] = g;
    }
    __syncthreads();
    const uint64_t out = wmin[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t hip_l02_max_u32_1024(uint32_t v, uint64_t* wmin) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = hip_warp_max_u32(v);
    if (lane == 0) wmin[warp] = (uint64_t) v;
    __syncthreads();
    if (warp == 0) {
        const uint32_t g = hip_warp_max_u32((uint32_t) wmin[lane]);
        if (lane == 0) wmin[0] = (uint64_t) g;
    }
    __syncthreads();
    const uint32_t out = (uint32_t) wmin[0];
    __syncthreads();
    return out;
}

struct HipSmemDecode2L {
    uint64_t sel[HIP_RPART_KMAX];      // 4,104 B
    int wsum[33];                      //   132 B
    uint64_t wmin[32];                 //   256 B
    int meta[8];                       //    32 B
    uint64_t r64[3];                   //    24 B
    union {
        int hist[HIP_L02_HIST_BINS];   // 4,096 B
        struct {
            uint64_t border[HIP_L02_BORDER_CAP];  // 16,384 B
            int rhist[256];                       //  1,024 B
            uint64_t ties[256];                   //  2,048 B
            uint32_t diff[64];                    //    256 B
        } bd;
        struct {
            int rhist[256];
            uint32_t prefix;
            int above;
            int digit;
        } ov;
        uint32_t bits[HIP_L02_WIN_WORDS];         // 16,384 B
    } u;
};

__device__ void hip_l02_rpart1024_select_exact(const uint64_t (&keys)[2], int count, int K,
                                               int* rhist, uint32_t* diff_smem, int* wsum, uint64_t* r64, int* meta,
                                               uint64_t* dst) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (count <= K) {
        int kept = (keys[0] != 0ull ? 1 : 0) + (keys[1] != 0ull ? 1 : 0);
        int tot = 0;
        int rank = hip_l02_excl_scan1024(kept, wsum, tot);
        if (keys[0] != 0ull) dst[rank++] = keys[0];
        if (keys[1] != 0ull) dst[rank++] = keys[1];
        __syncthreads();
        return;
    }
    if (tid == 0) r64[0] = keys[0] != 0ull ? keys[0] : keys[1];
    __syncthreads();
    if (r64[0] == 0ull) {
        __syncthreads();
        const uint64_t mine = keys[0] != 0ull ? keys[0] : keys[1];
        if (mine != 0ull) atomicMax(reinterpret_cast<unsigned long long*>(&r64[0]), (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = r64[0];
    uint64_t diff = 0ull;
    if (keys[0] != 0ull) diff |= (keys[0] ^ anchor);
    if (keys[1] != 0ull) diff |= (keys[1] ^ anchor);
    const uint32_t low = hip_warp_or_u32((uint32_t) diff);
    const uint32_t high = hip_warp_or_u32((uint32_t) (diff >> 32));
    if (lane == 0) {
        diff_smem[warp] = low;
        diff_smem[32 + warp] = high;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t lo = hip_warp_or_u32(diff_smem[lane]);
        const uint32_t hi = hip_warp_or_u32(diff_smem[32 + lane]);
        if (lane == 0) {
            const int bit = hi ? (63 - __clz(hi)) : (lo ? (31 - __clz(lo)) : 0);
            const int sh = (bit / 8) * 8;
            meta[5] = sh;
            r64[2] = sh >= 56 ? 0ull : (~uint64_t(0) << (sh + 8));
            r64[1] = anchor & r64[2];
            meta[7] = K;
            meta[6] = -1;
        }
    }
    __syncthreads();
    for (int shift = meta[5]; shift >= 0; shift -= 8) {
        if (tid < 256) rhist[tid] = 0;
        __syncthreads();
        const uint64_t mask = r64[2], prefix = r64[1];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint64_t key = keys[j];
            const int bin = (key != 0ull && (key & mask) == prefix) ? (int) ((key >> shift) & 255u) : -1;
            const unsigned same = hip_match_any_bin<8>(bin);
            if (bin >= 0 && lane == __ffs((int) same) - 1) atomicAdd(&rhist[bin], __popc(same));
        }
        __syncthreads();
        const int h = tid < 256 ? rhist[tid] : 0;
        int total = 0;
        const int below = hip_l02_excl_scan1024(h, wsum, total);
        const int above = total - below - h;
        const int rem = meta[7];
        if (tid < 256 && above < rem && above + h >= rem) {
            r64[1] = prefix | ((uint64_t) tid << shift);
            r64[2] = mask | (uint64_t(255u) << shift);
            meta[7] = rem - above;
            meta[6] = h;
        }
        __syncthreads();
        if (meta[6] == meta[7]) break;
    }
    const uint64_t thr = r64[1];
    const int kept = (keys[0] != 0ull && keys[0] >= thr ? 1 : 0) + (keys[1] != 0ull && keys[1] >= thr ? 1 : 0);
    int total_k = 0;
    int rank = hip_l02_excl_scan1024(kept, wsum, total_k);
    if (keys[0] != 0ull && keys[0] >= thr) dst[rank++] = keys[0];
    if (keys[1] != 0ull && keys[1] >= thr) dst[rank++] = keys[1];
    __syncthreads();
}

template <bool SINGLE_BIN>
__device__ void hip_l02_rpart1024_select_fast(const uint64_t (&keys)[2], int count, int K,
                                              int* rhist, uint64_t* ties, uint32_t* diff_smem,
                                              int* wsum, uint64_t* wmin, uint64_t* r64, int* meta, uint64_t* dst) {
    const int tid = threadIdx.x, lane = tid & 31;
    if (count <= K) {
        hip_l02_rpart1024_select_exact(keys, count, K, rhist, diff_smem, wsum, r64, meta, dst);
        return;
    }
    uint32_t base = 0u;
    if constexpr (!SINGLE_BIN) {
        uint32_t hi = 0u;
        if (keys[0] != 0ull) { const uint32_t s0 = (uint32_t) (keys[0] >> 32); if (s0 > hi) hi = s0; }
        if (keys[1] != 0ull) { const uint32_t s1 = (uint32_t) (keys[1] >> 32); if (s1 > hi) hi = s1; }
        const uint32_t highest = hip_l02_max_u32_1024(hi, wmin);
        base = highest > (4u << 23) ? (highest - (4u << 23)) : 0u;
    }
    auto bin_for = [&](uint64_t key) -> uint32_t {
        const uint32_t sc = (uint32_t) (key >> 32);
        if constexpr (SINGLE_BIN) {
            return (sc >> 11) & 255u;
        } else {
            const uint32_t d = (sc > base ? sc - base : 0u) >> 17;
            return d < 255u ? d : 255u;
        }
    };
    if (tid < 256) rhist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int bin = keys[j] != 0ull ? (int) bin_for(keys[j]) : -1;
        const unsigned same = hip_match_any_bin<8>(bin);
        if (bin >= 0 && lane == __ffs((int) same) - 1) atomicAdd(&rhist[bin], __popc(same));
    }
    __syncthreads();
    const int n = tid < 256 ? rhist[tid] : 0;
    int total = 0;
    const int below = hip_l02_excl_scan1024(n, wsum, total);
    const int above = count - below - n;
    if (tid < 256 && above < K && above + n >= K) {
        meta[5] = tid;
        meta[6] = n;
        meta[7] = K - above;
    }
    __syncthreads();
    const uint32_t cutoff = (uint32_t) meta[5];
    const int boundary = meta[6], keep = meta[7];
    if (boundary > 256 && keep != boundary) {
        hip_l02_rpart1024_select_exact(keys, count, K, rhist, diff_smem, wsum, r64, meta, dst);
        return;
    }
    uint32_t in_mask = 0u, eq_mask = 0u;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (keys[j] == 0ull) continue;
        const uint32_t b = bin_for(keys[j]);
        if (b > cutoff || (keep == boundary && b == cutoff)) in_mask |= (1u << j);
        else if (b == cutoff) eq_mask |= (1u << j);
    }
    int tot_packed = 0;
    const int rank = hip_l02_excl_scan1024((__popc(in_mask) << 16) + __popc(eq_mask), wsum, tot_packed);
    int pos_i = rank >> 16, pos_t = rank & 65535;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (in_mask & (1u << j)) dst[pos_i++] = keys[j];
        if (eq_mask & (1u << j)) ties[pos_t++] = keys[j];
    }
    if (keep == boundary) {
        __syncthreads();
        return;
    }
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (int) (ties[p] > key);
        if (better < keep) dst[K - keep + better] = key;
    }
    __syncthreads();
}

__device__ void hip_l02_combine_and_emit1024(uint64_t* sel, int K_have,
                                             int rem_width, int n_bid, int w_tail, float tail_score, int width,
                                             int* wsum, uint64_t* wmin, uint32_t* bits, int32_t* __restrict__ out) {
    const int tid = threadIdx.x;
    auto min_sel = [&](int K_n, uint64_t skip_key) -> uint64_t {
        uint64_t mn = ~0ull;
        if (tid < K_n) {
            const uint64_t v = sel[tid];
            if (v != skip_key) mn = v;
        }
        return hip_l02_min_u64_1024(mn, wmin);
    };
    const int K_rem = (rem_width + R - 1) / R;
    const uint64_t min0 = K_have > 0 ? min_sel(K_have, 0ull) : 0ull;
    int cutoff_blk = K_have > 0 ? hip_rpart_id(min0) : -1;
    int cutoff_cells = K_have > 0 ? (rem_width - (K_rem - 1) * R) : 0;
    int tail_emit = 0;
    uint64_t drop_key = 0ull;
    bool filter_gt_tail = false;
    uint64_t tail_key = 0ull;

    if (w_tail > 0) {
        tail_key = hip_rpart_key(tail_score, n_bid);
        const int my_gt = (tid < K_have && sel[tid] > tail_key) ? 1 : 0;
        int tail_better = 0;
        (void) hip_l02_excl_scan1024(my_gt, wsum, tail_better);
        if (tail_better * R < rem_width) {
            const int rem = rem_width - tail_better * R;
            if (rem <= w_tail) {
                filter_gt_tail = true;
                cutoff_blk = -1;
                cutoff_cells = R;
                tail_emit = rem;
            } else {
                tail_emit = w_tail;
                const int from_c = rem_width - w_tail;
                const int K_c = (from_c + R - 1) / R;
                if (K_c == K_have) {
                    cutoff_blk = K_have > 0 ? hip_rpart_id(min0) : -1;
                    cutoff_cells = from_c - (K_c - 1) * R;
                } else {
                    drop_key = min0;
                    const uint64_t min1 = min_sel(K_have, min0);
                    cutoff_blk = hip_rpart_id(min1);
                    cutoff_cells = from_c - (K_c - 1) * R;
                }
            }
        }
    }

    int run_base = 0;
    for (int wb0 = 0; wb0 < n_bid; wb0 += HIP_L02_WIN_BLOCKS) {
        const int wlim = (n_bid - wb0) < HIP_L02_WIN_BLOCKS ? (n_bid - wb0) : HIP_L02_WIN_BLOCKS;
        const int words = (wlim + 31) / 32;
        for (int i = tid; i < words; i += 1024) bits[i] = 0u;
        __syncthreads();
        if (tid < K_have) {
            const uint64_t k = sel[tid];
            if (k != drop_key && (!filter_gt_tail || (k > tail_key))) {
                const int b = hip_rpart_id(k) - wb0;
                if (b >= 0 && b < wlim) atomicOr(&bits[b >> 5], 1u << (b & 31));
            }
        }
        __syncthreads();
        const int per = (words + 1023) / 1024;
        const int w0 = tid * per;
        const int w1 = (w0 + per < words) ? (w0 + per) : words;
        int c = 0;
        for (int w = w0; w < w1; ++w) c += __popc(bits[w]);
        int win_total = 0;
        int run = run_base + hip_l02_excl_scan1024(c, wsum, win_total);
        for (int w = w0; w < w1; ++w) {
            uint32_t bm = bits[w];
            while (bm != 0u) {
                const int bit = __ffs((int) bm) - 1;
                bm &= bm - 1u;
                const int b = wb0 + w * 32 + bit;
                int at = run * R;
                if (cutoff_blk >= 0 && b > cutoff_blk) at -= (R - cutoff_cells);
                const int nc = (b == cutoff_blk) ? cutoff_cells : R;
#pragma unroll
                for (int k = 0; k < R; ++k) {
                    if (k < nc) out[at + k] = b * R + k;
                }
                ++run;
            }
        }
        run_base += win_total;
        if (wb0 + HIP_L02_WIN_BLOCKS < n_bid) __syncthreads();
    }
    if (tail_emit > 0 && tid < tail_emit) {
        out[width - tail_emit + tid] = n_bid * R + tid;
    }
}

// Launch 1A (Fused Score + 10-bit Histogram, NQ = 1..4): 100% 1-cycle DPP (zero ds_bpermute), 0-ULP exact, 0 B scratch!
// For NQ == 1, qr[4] stays in registers (16 VGPRs, 0 LDS reads/block, 4 KB LDS -> 4 CTAs/CU = 32 waves/CU!).
// For NQ = 2..4, s_q stages queries in 0-bank-conflict LDS (0 B scratch, <= 48 VGPRs!).
template <int NQ, bool FP16>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
hip_qsa_decode_score_hist_rows_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                                      const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                      int64_t max_blocks,
                                      float* __restrict__ scores_out, int32_t* __restrict__ d_hist) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ], s_width[NQ];
    __shared__ int s_hist[NQ][HIP_L02_HIST_BINS];
    __shared__ __align__(16) float4 s_q[NQ > 1 ? NQ : 1][IDX_HEADS][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < NQ) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
        s_width[tid] = steps[tid * kStepCount + kStepWidth];
    }
    __syncthreads();

    int64_t top = -1;
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (s_nkv[qi] > s_width[qi]) {
            if (s_nbid[qi] > top) top = s_nbid[qi];
        }
    }
    if (top < 0 || (int64_t) blockIdx.x * SCORE_WARPS > top) return;

#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (s_nkv[qi] > s_width[qi]) {
            for (int i = tid; i < HIP_L02_HIST_BINS; i += SCORE_WARPS * 32) s_hist[qi][i] = 0;
            if constexpr (NQ > 1) {
                const float4* q4_src = reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM);
                for (int i = tid; i < IDX_HEADS * 32; i += SCORE_WARPS * 32) s_q[qi][i >> 5][i & 31] = q4_src[i];
            }
        }
    }
    __syncthreads();

    float4 qr0[IDX_HEADS];
    if constexpr (NQ == 1) {
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr0[h] = *reinterpret_cast<const float4*>(q_idx + h * IDX_DIM + lane * 4);
    }
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;

    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= top && b < max_blocks; b += wstride) {
        const float4 kp = load_pooled_f4<FP16>(pooled, b, lane);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (s_nkv[qi] <= s_width[qi]) continue;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = (NQ == 1) ? qr0[h] : s_q[qi][h][lane];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + qsa_dpp_xor_f32<16>(hi16 ? d[i] : d[i + 2]);
            float r = (hi8 ? r2[1] : r2[0]) + qsa_dpp_xor_f32<8>(hi8 ? r2[0] : r2[1]);
            r += qsa_dpp_xor_f32<4>(r);
            r += qsa_dpp_xor_f32<2>(r);
            r += qsa_dpp_xor_f32<1>(r);
            // Zero ds_bpermute head gather to lane 0 via 1-cycle DPP/permlanex16 (exact head 0..3 order).
            const float s1 = qsa_dpp_xor_f32<8>(r);
            const float r_hi = qsa_dpp_xor_f32<16>(r);
            const float s2 = r_hi;
            const float s3 = qsa_dpp_xor_f32<8>(r_hi);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                scores_out[qi * max_blocks + b] = score;
                if (b < n_bid) atomicAdd(&s_hist[qi][hip_l02_hist_bin(order_key(score))], 1);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (s_nkv[qi] > s_width[qi]) {
            int32_t* gh = d_hist + qi * HIP_L02_HIST_STRIDE;
            for (int i = tid; i < HIP_L02_HIST_BINS; i += SCORE_WARPS * 32) {
                const int v = s_hist[qi][i];
                if (v != 0) atomicAdd(&gh[i], v);
            }
        }
    }
}

// Launch 1B (Fused Score + 10-bit Histogram, nq = 5..16): grid = (grid_x, nq).
template <bool FP16>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
hip_qsa_decode_score_hist_multi_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                                       const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                       int64_t max_blocks, float* __restrict__ scores_out,
                                       int32_t* __restrict__ d_hist) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width || (int64_t) blockIdx.x * SCORE_WARPS > n_bid) return;
    __shared__ int s_hist[HIP_L02_HIST_BINS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < HIP_L02_HIST_BINS; i += SCORE_WARPS * 32) s_hist[i] = 0;
    __syncthreads();

    float4 qr[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h)
        qr[h] = *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4);
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    float* out_q = scores_out + qi * max_blocks;

    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= n_bid && b < max_blocks; b += wstride) {
        const float4 k4 = (b == n_bid) ? kd : load_pooled_f4<FP16>(pooled, b, lane);
        float d[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = qr[h];
            d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
        float r2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            r2[i] = (hi16 ? d[i + 2] : d[i]) + qsa_dpp_xor_f32<16>(hi16 ? d[i] : d[i + 2]);
        float r = (hi8 ? r2[1] : r2[0]) + qsa_dpp_xor_f32<8>(hi8 ? r2[0] : r2[1]);
        r += qsa_dpp_xor_f32<4>(r);
        r += qsa_dpp_xor_f32<2>(r);
        r += qsa_dpp_xor_f32<1>(r);
        const float s1 = qsa_dpp_xor_f32<8>(r);
        const float r_hi = qsa_dpp_xor_f32<16>(r);
        const float s2 = r_hi;
        const float s3 = qsa_dpp_xor_f32<8>(r_hi);
        if (lane == 0) {
            float score = 0.0f;
            score += r > 0.0f ? r : 0.0f;
            score += s1 > 0.0f ? s1 : 0.0f;
            score += s2 > 0.0f ? s2 : 0.0f;
            score += s3 > 0.0f ? s3 : 0.0f;
            if (b == n_bid && n_kv % R != 0) score += 1e9f;
            out_q[b] = score;
            if (b < n_bid) atomicAdd(&s_hist[hip_l02_hist_bin(order_key(score))], 1);
        }
    }
    __syncthreads();
    int32_t* gh = d_hist + qi * HIP_L02_HIST_STRIDE;
    for (int i = tid; i < HIP_L02_HIST_BINS; i += SCORE_WARPS * 32) {
        const int v = s_hist[i];
        if (v != 0) atomicAdd(&gh[i], v);
    }
}

// Launch 1C (Standalone Top-K Histogram-Only, grid = (grid_x, nq)): coalesced float4 + ballot warp agg.
__global__ void __launch_bounds__(256)
hip_qsa_topk_hist_only_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                              int64_t max_blocks, int32_t* __restrict__ d_hist) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width || n_bid <= 0) return;
    __shared__ int s_hist[HIP_L02_HIST_BINS];
    const int tid = threadIdx.x, lane = tid & 31;
    for (int i = tid; i < HIP_L02_HIST_BINS; i += 256) s_hist[i] = 0;
    __syncthreads();

    const float* sc = scores + qi * max_blocks;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    const int head_req = (int) (((16u - (addr & 15u)) & 15u) >> 2);
    const int head = head_req < n_bid ? head_req : (int) n_bid;
    const int64_t rem = n_bid - head;
    const int64_t n_vec = rem >> 2;
    const int tail_rem = (int) (rem & 3);
    const float4* sc4 = reinterpret_cast<const float4*>(sc + head);

    if (blockIdx.x == 0) {
        if (tid < head) atomicAdd(&s_hist[hip_l02_hist_bin(order_key(sc[tid]))], 1);
        if (tid < tail_rem) atomicAdd(&s_hist[hip_l02_hist_bin(order_key(sc[head + (n_vec << 2) + tid]))], 1);
    }

    const int64_t step_v = (int64_t) gridDim.x * 256;
    for (int64_t base = (int64_t) blockIdx.x * 256; base < n_vec; base += step_v) {
        const int64_t vi = base + tid;
        const bool valid = vi < n_vec;
        const float4 v = valid ? __ldg(sc4 + vi) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int bin = valid ? hip_l02_hist_bin(order_key(vals[e])) : -1;
            const unsigned same = hip_match_any_bin<10>(bin);
            if (bin >= 0 && lane == __ffs((int) same) - 1) atomicAdd(&s_hist[bin], __popc(same));
        }
    }
    __syncthreads();
    int32_t* gh = d_hist + qi * HIP_L02_HIST_STRIDE;
    for (int i = tid; i < HIP_L02_HIST_BINS; i += 256) {
        const int v = s_hist[i];
        if (v != 0) atomicAdd(&gh[i], v);
    }
}

// Launch 2 (L2-Survivor Exact Resolve/Emit, <<<nq, 1024>>>): self-clears d_hist, 0-ULP bit-exact!
__global__ void __launch_bounds__(1024)
hip_qsa_decode_l2_resolve_emit_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                      int32_t* __restrict__ d_hist, int64_t max_blocks, int64_t cap,
                                      int32_t* __restrict__ ids) {
    __shared__ HipSmemDecode2L m;
    const int64_t qi = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31;
    int32_t* gh = d_hist + qi * HIP_L02_HIST_STRIDE;
    const int my_h = gh[tid];
    if (my_h != 0) gh[tid] = 0;

    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += 1024) out[j] = j;
        return;
    }

    const int w_tail = n_kv - n_bid * R;
    const int K_full = (width + R - 1) / R;
    const int K_have = n_bid < K_full ? n_bid : K_full;
    const float* sc = scores + qi * max_blocks;
    const float tail_score = w_tail > 0 ? __ldg(sc + n_bid) : 0.0f;

    m.u.hist[1023 - tid] = my_h;
    if (tid < 8) m.meta[tid] = 0;
    __syncthreads();
    const int rev_cnt = m.u.hist[tid];
    int h_total = 0;
    const int excl = hip_l02_excl_scan1024(rev_cnt, m.wsum, h_total);
    if (excl < K_have && excl + rev_cnt >= K_have) {
        m.meta[0] = 1023 - tid;
        m.meta[1] = excl;
        m.meta[2] = rev_cnt;
    }
    __syncthreads();

    const int cutoff_bin = m.meta[0];
    const int above_blocks = m.meta[1];
    const int border_blocks = m.meta[2];
    const int K_rem = K_have - above_blocks;
    const uint32_t bin_lo_key = hip_l02_hist_bin_lo(cutoff_bin);
    const uint32_t bin_hi_key = hip_l02_hist_bin_hi(cutoff_bin);

    if (border_blocks <= HIP_L02_BORDER_CAP) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
        const int head_req = (int) (((16u - (addr & 15u)) & 15u) >> 2);
        const int head = head_req < n_bid ? head_req : n_bid;
        const int rem_el = n_bid - head;
        const int n_vec = rem_el >> 2;
        const int tail_rem = rem_el & 3;
        const float4* sc4 = reinterpret_cast<const float4*>(sc + head);

        auto push_item = [&](bool valid, float s, int b) {
            uint32_t k = 0u;
            bool is_in = false, is_bd = false;
            if (valid) {
                k = order_key(s);
                if (k >= bin_lo_key) {
                    if (k > bin_hi_key) is_in = true;
                    else is_bd = true;
                }
            }
            const unsigned m_in = __ballot_sync(0xffffffffu, is_in);
            if (m_in != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&m.meta[3], __popc(m_in));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_in) {
                    const int pos = base + __popc(m_in & ((1u << lane) - 1u));
                    m.sel[pos] = ((uint64_t) k << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
                }
            }
            const unsigned m_bd = __ballot_sync(0xffffffffu, is_bd);
            if (m_bd != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&m.meta[4], __popc(m_bd));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_bd) {
                    const int pos = base + __popc(m_bd & ((1u << lane) - 1u));
                    m.u.bd.border[pos] = ((uint64_t) k << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
                }
            }
        };

        if (head > 0) push_item(tid < head, tid < head ? __ldg(sc + tid) : 0.f, tid);
        for (int base_v = 0; base_v < n_vec; base_v += 1024) {
            const int vi = base_v + tid;
            const bool valid = vi < n_vec;
            const float4 v = valid ? __ldg(sc4 + vi) : make_float4(0.f, 0.f, 0.f, 0.f);
            const int b0 = head + (vi << 2);
            push_item(valid, v.x, b0 + 0);
            push_item(valid, v.y, b0 + 1);
            push_item(valid, v.z, b0 + 2);
            push_item(valid, v.w, b0 + 3);
        }
        if (tail_rem > 0) {
            const int b = head + (n_vec << 2) + tid;
            push_item(tid < tail_rem, tid < tail_rem ? __ldg(sc + b) : 0.f, b);
        }
        __syncthreads();

        if (K_rem > 0) {
            const int n_bd = m.meta[4];
            if (n_bd <= K_rem) {
                if (tid < n_bd) m.sel[above_blocks + tid] = m.u.bd.border[tid];
                if (tid + 1024 < n_bd) m.sel[above_blocks + tid + 1024] = m.u.bd.border[tid + 1024];
                __syncthreads();
            } else {
                uint64_t keys[2];
                keys[0] = tid < n_bd ? m.u.bd.border[tid] : 0ull;
                keys[1] = (tid + 1024) < n_bd ? m.u.bd.border[tid + 1024] : 0ull;
                __syncthreads();
                if (cutoff_bin >= 1 && cutoff_bin <= 1022) {
                    hip_l02_rpart1024_select_fast<true>(keys, n_bd, K_rem, m.u.bd.rhist, m.u.bd.ties, m.u.bd.diff,
                                                        m.wsum, m.wmin, m.r64, m.meta, m.sel + above_blocks);
                } else {
                    hip_l02_rpart1024_select_fast<false>(keys, n_bd, K_rem, m.u.bd.rhist, m.u.bd.ties, m.u.bd.diff,
                                                         m.wsum, m.wmin, m.r64, m.meta, m.sel + above_blocks);
                }
            }
        }
    } else {
        uint32_t prefix = 0u, hmask = 0u;
        int rad_above = 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) m.u.ov.rhist[tid] = 0;
            __syncthreads();
            for (int b0 = 0; b0 < n_bid; b0 += 1024) {
                const int b = b0 + tid;
                int digit = -1;
                if (b < n_bid) {
                    const uint32_t k = order_key(__ldg(sc + b));
                    if (k >= bin_lo_key && k <= bin_hi_key && (k & hmask) == prefix)
                        digit = (int) ((k >> shift) & 255u);
                }
                const unsigned same = hip_match_any_bin<8>(digit);
                if (digit >= 0 && lane == __ffs((int) same) - 1) atomicAdd(&m.u.ov.rhist[digit], __popc(same));
            }
            __syncthreads();
            const int h = tid < 256 ? m.u.ov.rhist[255 - tid] : 0;
            int tot = 0;
            const int excl_r = hip_l02_excl_scan1024(h, m.wsum, tot);
            const int need = K_rem - rad_above;
            if (tid < 256 && excl_r < need && excl_r + h >= need) {
                m.u.ov.digit = 255 - tid;
                m.u.ov.above = rad_above + excl_r;
            }
            __syncthreads();
            prefix |= ((uint32_t) m.u.ov.digit << shift);
            rad_above = m.u.ov.above;
            hmask |= (255u << shift);
        }
        const uint32_t thr = prefix;
        const int eq_budget = K_rem - rad_above;
        const int seg = (n_bid + 1023) / 1024;
        const int s0 = tid * seg < n_bid ? tid * seg : n_bid;
        const int s1 = (s0 + seg) < n_bid ? (s0 + seg) : n_bid;
        int my_gt = 0, my_eq = 0;
        for (int b = s0; b < s1; ++b) {
            const uint32_t k = order_key(__ldg(sc + b));
            if (k > thr) ++my_gt;
            else if (k == thr) ++my_eq;
        }
        int tot_eq = 0;
        const int eq_before = hip_l02_excl_scan1024(my_eq, m.wsum, tot_eq);
        int eq_left = eq_budget - eq_before;
        if (eq_left < 0) eq_left = 0;
        if (eq_left > my_eq) eq_left = my_eq;
        int tot_sel = 0;
        int dst_p = hip_l02_excl_scan1024(my_gt + eq_left, m.wsum, tot_sel);
        for (int b = s0; b < s1; ++b) {
            const uint32_t k = order_key(__ldg(sc + b));
            if (k > thr) {
                m.sel[dst_p++] = ((uint64_t) k << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
            } else if (k == thr && eq_left > 0) {
                m.sel[dst_p++] = ((uint64_t) k << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
                --eq_left;
            }
        }
        __syncthreads();
    }

    hip_l02_combine_and_emit1024(m.sel, K_have, width, n_bid, w_tail, tail_score, width,
                                 m.wsum, m.wmin, m.u.bits, out);
}

int hip_l02_cu_grid_x(int mult = 4) {
    static int cached_cus[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 112; }
    if (cached_cus[dev] == 0) {
        int cus = 0;
        if (cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || cus <= 0) {
            cudaGetLastError();
            cus = 28;
        }
        cached_cus[dev] = cus;
    }
    int g = cached_cus[dev] * mult;
    if (g < 56) g = 56;
    if (g > 256) g = 256;
    return g;
}

int32_t* hip_l02_hist_workspace(cudaStream_t stream) {
    struct HistSlot {
        int device;
        cudaStream_t stream;
        int32_t* ptr;
    };
    static std::mutex mu;
    static std::vector<HistSlot> slots;
    static cudaStream_t init_streams[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return nullptr; }
    std::lock_guard<std::mutex> lock(mu);
    for (const HistSlot& s : slots) {
        if (s.device == dev && s.stream == stream) return s.ptr;
    }
    hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
    const bool swapped = (hipThreadExchangeStreamCaptureMode(&mode) == hipSuccess);
    int32_t* ptr = nullptr;
    const size_t bytes = (size_t) HIP_L02_MAXQ * HIP_L02_HIST_STRIDE * sizeof(int32_t);
    if (init_streams[dev] == nullptr) {
        (void) cudaStreamCreateWithFlags(&init_streams[dev], cudaStreamNonBlocking);
    }
    if (cudaMalloc(&ptr, bytes) == cudaSuccess && ptr != nullptr) {
        if (init_streams[dev] != nullptr) {
            (void) cudaMemsetAsync(ptr, 0, bytes, init_streams[dev]);
            (void) cudaStreamSynchronize(init_streams[dev]);
        } else {
            (void) cudaMemset(ptr, 0, bytes);
        }
        slots.push_back({dev, stream, ptr});
    } else {
        cudaGetLastError();
        ptr = nullptr;
    }
    if (swapped) (void) hipThreadExchangeStreamCaptureMode(&mode);
    return ptr;
}

bool hip_qsa_block_topk_2launch_impl(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                     int64_t cap, const QsaShapes& s, int32_t* ids, cudaStream_t st) {
    if (nq <= 0) return true;
    if (nq > HIP_L02_MAXQ || s.idx_block != R || qsa_selection_width(kTopkMaxCells, s) > HIP_RPART_KMAX * R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || max_blocks <= 0)
        return false;
    int32_t* d_hist = hip_l02_hist_workspace(st);
    if (d_hist == nullptr) return false;
    const unsigned gx = (unsigned) hip_l02_cu_grid_x(nq <= 2 ? 4 : 2);
    hip_qsa_topk_hist_only_kernel<<<dim3(gx, (unsigned) nq), 256, 0, st>>>(scores, steps, max_blocks, d_hist);
    hip_qsa_decode_l2_resolve_emit_kernel<<<dim3((unsigned) nq), 1024, 0, st>>>(
        scores, steps, d_hist, max_blocks, cap, ids);
    return true;
}

// ---- Multi-CTA SLENDER_SELECT_LONG kernels for HIP wave32 (0-ULP bit-exact with block_topk_kernel) ----
constexpr int HIP_MT_T = 256;
constexpr int HIP_MT_W = HIP_MT_T / 32;
constexpr int HIP_MT_U = 4;
constexpr int HIP_MT_NMAX = 32;
constexpr int HIP_MT_MAXQ = 16;
constexpr int HIP_MT_ACC = HIP_MT_NMAX * 256;
constexpr int HIP_MT_STATE = HIP_MT_ACC + 3 * 256;
constexpr int HIP_MT_CNT = HIP_MT_STATE + 16;
constexpr int HIP_MT_Q_INTS = HIP_MT_CNT + 2 * HIP_MT_NMAX * HIP_MT_W + 64;

struct HipMtQuery {
    int64_t n_kv, n_bid, width, lo, hi, row0;
    int rpw, wtail;
    bool all;
};

__device__ __forceinline__ HipMtQuery hip_mt_query(const int32_t* __restrict__ steps) {
    const int32_t* st = steps + (int64_t) blockIdx.y * kStepCount;
    HipMtQuery m;
    m.n_kv = st[kStepNKv];
    m.n_bid = st[kStepNBid];
    m.width = st[kStepWidth];
    m.all = m.n_kv <= m.width;
    m.wtail = (int) (m.n_kv - m.n_bid * R);
    const int64_t nbe = m.n_bid + (m.wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + gridDim.x - 1) / gridDim.x;
    m.lo = (int64_t) blockIdx.x * per < nbe ? (int64_t) blockIdx.x * per : nbe;
    m.hi = m.lo + per < nbe ? m.lo + per : nbe;
    m.rpw = (int) (((m.hi - m.lo + 31) / 32 + HIP_MT_W - 1) / HIP_MT_W);
    m.row0 = m.lo + (int64_t) (threadIdx.x >> 5) * m.rpw * 32;
    return m;
}

__device__ __forceinline__ void hip_mt_load(const HipMtQuery& m, const float* __restrict__ sc, int j0,
                                            uint32_t (&key)[HIP_MT_U]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int u = 0; u < HIP_MT_U; ++u) {
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        key[u] = (j0 + u < m.rpw && b < m.hi) ? order_key(__ldg(sc + b)) : 0u;
    }
}

__device__ __forceinline__ int hip_mt_incl_scan(int v, int* s_w) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_w[warp] = x;
    __syncthreads();
    int off = 0;
    for (int w = 0; w < warp; ++w) off += s_w[w];
    __syncthreads();
    return x + off;
}

__device__ __forceinline__ void hip_mt_choose(int v, int64_t width, int shift, uint32_t& prefix, int& above, int* s_w,
                                              int* s_ex, int* s_i) {
    const int t = threadIdx.x;
    if (t == 0) *s_i = 255;
    const int incl = hip_mt_incl_scan(v, s_w);
    s_ex[t] = incl - v;
    const int64_t need = width - above;
    if (t < 255 && incl >= need && incl - v < need) *s_i = t;
    __syncthreads();
    const int i = *s_i;
    prefix |= (uint32_t) (255 - i) << shift;
    above += s_ex[i];
    __syncthreads();
}

template <int PASS>
__global__ void __launch_bounds__(HIP_MT_T) hip_block_topk_multi_hist_kernel(const float* __restrict__ scores,
                                                                             const int32_t* __restrict__ steps,
                                                                             int64_t max_blocks,
                                                                             int32_t* __restrict__ scratch) {
    __shared__ int h[HIP_MT_W][256];
    __shared__ int s_w[HIP_MT_W], s_ex[256], s_i;
    const HipMtQuery m = hip_mt_query(steps);
    if (m.all) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[HIP_MT_U];
    hip_mt_load(m, sc, 0, key);
    for (int i = t; i < HIP_MT_W * 256; i += HIP_MT_T) (&h[0][0])[i] = 0;
    int32_t* qs = scratch + (int64_t) blockIdx.y * HIP_MT_Q_INTS;
    uint32_t prefix = 0;
    int above = 0;
    if (PASS == 0) {
        if (blockIdx.x == 0)
            for (int i = t; i < 3 * 256; i += HIP_MT_T) qs[HIP_MT_ACC + i] = 0;
    } else {
        int v = 0;
        if (PASS == 1) {
#pragma unroll 8
            for (unsigned r = 0; r < gridDim.x; ++r) v += qs[r * 256 + 255 - t];
        } else {
            prefix = (uint32_t) qs[HIP_MT_STATE + 2 * (PASS - 1)];
            above = qs[HIP_MT_STATE + 2 * (PASS - 1) + 1];
            v = qs[HIP_MT_ACC + (PASS - 2) * 256 + 255 - t];
        }
        hip_mt_choose(v, m.width, 32 - 8 * PASS, prefix, above, s_w, s_ex, &s_i);
        if (blockIdx.x == 0 && t == 0) {
            qs[HIP_MT_STATE + 2 * PASS] = (int) prefix;
            qs[HIP_MT_STATE + 2 * PASS + 1] = above;
        }
    }
    __syncthreads();
    const int shift = 24 - 8 * PASS;
    const uint32_t hmask = PASS == 0 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += HIP_MT_U) {
        if (j0 > 0) hip_mt_load(m, sc, j0, key);
#pragma unroll
        for (int u = 0; u < HIP_MT_U; ++u) {
            if (j0 + u >= m.rpw) break;
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            const int bin = (b < m.hi && (key[u] & hmask) == prefix) ? (int) ((key[u] >> shift) & 255) : -1;
            const unsigned same = hip_match_any_bin<8>(bin);
            if (bin >= 0 && lane == __ffs((int) same) - 1) atomicAdd(&h[warp][bin], __popc(same) * R);
            if (bin >= 0 && b == m.n_bid) atomicAdd(&h[warp][bin], m.wtail - R);
        }
    }
    __syncthreads();
    int sum = 0;
#pragma unroll
    for (int w = 0; w < HIP_MT_W; ++w) sum += h[w][t];
    if (PASS == 0) qs[blockIdx.x * 256 + t] = sum;
    else if (sum != 0) atomicAdd(&qs[HIP_MT_ACC + (PASS - 1) * 256 + t], sum);
}

__global__ void __launch_bounds__(HIP_MT_T) hip_block_topk_multi_count_kernel(const float* __restrict__ scores,
                                                                              const int32_t* __restrict__ steps,
                                                                              int64_t max_blocks,
                                                                              int32_t* __restrict__ scratch) {
    __shared__ int s_w[HIP_MT_W], s_ex[256], s_i;
    const HipMtQuery m = hip_mt_query(steps);
    if (m.all) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[HIP_MT_U];
    hip_mt_load(m, sc, 0, key);
    int32_t* qs = scratch + (int64_t) blockIdx.y * HIP_MT_Q_INTS;
    uint32_t prefix = (uint32_t) qs[HIP_MT_STATE + 6];
    int above = qs[HIP_MT_STATE + 7];
    hip_mt_choose(qs[HIP_MT_ACC + 2 * 256 + 255 - t], m.width, 0, prefix, above, s_w, s_ex, &s_i);
    if (blockIdx.x == 0 && t == 0) {
        qs[HIP_MT_STATE + 8] = (int) prefix;
        qs[HIP_MT_STATE + 9] = above;
    }
    const uint32_t thr = prefix;
    int gt = 0, eq = 0;
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += HIP_MT_U) {
        if (j0 > 0) hip_mt_load(m, sc, j0, key);
#pragma unroll
        for (int u = 0; u < HIP_MT_U; ++u) {
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            if (j0 + u >= m.rpw || b >= m.hi) continue;
            const int w = b == m.n_bid ? m.wtail : R;
            if (key[u] > thr) gt += w;
            else if (key[u] == thr) eq += w;
        }
    }
    gt += qsa_dpp_xor_i32<16>(gt); gt += qsa_dpp_xor_i32<8>(gt); gt += qsa_dpp_xor_i32<4>(gt);
    gt += qsa_dpp_xor_i32<2>(gt);  gt += qsa_dpp_xor_i32<1>(gt);
    eq += qsa_dpp_xor_i32<16>(eq); eq += qsa_dpp_xor_i32<8>(eq); eq += qsa_dpp_xor_i32<4>(eq);
    eq += qsa_dpp_xor_i32<2>(eq);  eq += qsa_dpp_xor_i32<1>(eq);
    if (lane == 0) {
        qs[HIP_MT_CNT + 2 * (blockIdx.x * HIP_MT_W + warp)] = gt;
        qs[HIP_MT_CNT + 2 * (blockIdx.x * HIP_MT_W + warp) + 1] = eq;
    }
}

__global__ void __launch_bounds__(HIP_MT_T) hip_block_topk_multi_emit_kernel(const float* __restrict__ scores,
                                                                             const int32_t* __restrict__ steps,
                                                                             int64_t max_blocks, int64_t cap,
                                                                             int32_t* __restrict__ ids,
                                                                             const int32_t* __restrict__ scratch) {
    __shared__ int s_gt[HIP_MT_W], s_eq[HIP_MT_W];
    const HipMtQuery m = hip_mt_query(steps);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int32_t* out = ids + (int64_t) blockIdx.y * cap;
    if (m.all) {
        for (int64_t j = (int64_t) blockIdx.x * HIP_MT_T + t; j < m.n_kv; j += (int64_t) gridDim.x * HIP_MT_T)
            out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[HIP_MT_U];
    hip_mt_load(m, sc, 0, key);
    const int32_t* qs = scratch + (int64_t) blockIdx.y * HIP_MT_Q_INTS;
    const uint32_t thr = (uint32_t) qs[HIP_MT_STATE + 8];
    const int eq_budget = (int) (m.width - qs[HIP_MT_STATE + 9]);
    int cg = 0, ce = 0;
    if (t < (int) blockIdx.x * HIP_MT_W) {
        cg = qs[HIP_MT_CNT + 2 * t];
        ce = qs[HIP_MT_CNT + 2 * t + 1];
    }
    cg += qsa_dpp_xor_i32<16>(cg); cg += qsa_dpp_xor_i32<8>(cg); cg += qsa_dpp_xor_i32<4>(cg);
    cg += qsa_dpp_xor_i32<2>(cg);  cg += qsa_dpp_xor_i32<1>(cg);
    ce += qsa_dpp_xor_i32<16>(ce); ce += qsa_dpp_xor_i32<8>(ce); ce += qsa_dpp_xor_i32<4>(ce);
    ce += qsa_dpp_xor_i32<2>(ce);  ce += qsa_dpp_xor_i32<1>(ce);
    if (lane == 0) { s_gt[warp] = cg; s_eq[warp] = ce; }
    __syncthreads();
    int gt_before = 0, eq_before = 0;
    for (int w = 0; w < HIP_MT_W; ++w) { gt_before += s_gt[w]; eq_before += s_eq[w]; }
    for (int w = 0; w < warp; ++w) {
        const int i = (int) blockIdx.x * HIP_MT_W + w;
        gt_before += qs[HIP_MT_CNT + 2 * i];
        eq_before += qs[HIP_MT_CNT + 2 * i + 1];
    }
    int run_sel = gt_before + (eq_before < eq_budget ? eq_before : eq_budget), run_eq = eq_before;
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += HIP_MT_U) {
        if (j0 > 0) hip_mt_load(m, sc, j0, key);
#pragma unroll
        for (int u = 0; u < HIP_MT_U; ++u) {
            if (j0 + u >= m.rpw) break;
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            const int w = b < m.hi ? (b == m.n_bid ? m.wtail : R) : 0;
            const uint32_t k = key[u];
            const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
            if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
            int pe = my_eq;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, pe, o);
                if (lane >= o) pe += y;
            }
            const int left = eq_budget - (run_eq + pe - my_eq);
            const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
            const int my_sel = my_gt + take;
            int ps = my_sel;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, ps, o);
                if (lane >= o) ps += y;
            }
            int32_t* dst = out + run_sel + ps - my_sel;
            for (int cc = 0; cc < my_sel; ++cc) dst[cc] = (int32_t) (b * R + cc);
            run_eq += __shfl_sync(0xffffffffu, pe, 31);
            run_sel += __shfl_sync(0xffffffffu, ps, 31);
        }
    }
}

bool hip_qsa_block_topk_multi(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                              int32_t* ids, void* stream, int32_t* scratch) {
    static const int n_env = [] { const char* v = std::getenv("SLENDER_TOPK_MULTI_N"); return v ? std::atoi(v) : 0; }();
    int64_t n = n_env > 0 ? n_env : (max_blocks + 2047) / 2048;
    n = n < 1 ? 1 : n > HIP_MT_NMAX ? HIP_MT_NMAX : n;
    const dim3 grid((unsigned) n, (unsigned) nq);
    const cudaStream_t st = (cudaStream_t) stream;
    hip_block_topk_multi_hist_kernel<0><<<grid, HIP_MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    hip_block_topk_multi_hist_kernel<1><<<grid, HIP_MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    hip_block_topk_multi_hist_kernel<2><<<grid, HIP_MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    hip_block_topk_multi_hist_kernel<3><<<grid, HIP_MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    hip_block_topk_multi_count_kernel<<<grid, HIP_MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    hip_block_topk_multi_emit_kernel<<<grid, HIP_MT_T, 0, st>>>(scores, steps, max_blocks, cap, ids, scratch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk multi (hip): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

bool qsa_topk_2launch_on() {
#if defined(__HIPCC__)
#if defined(SLENDER_HIP_GFX906)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_TOPK_2LAUNCH");
        if (v == nullptr || v[0] == '\0') return true;
        return std::atoi(v) != 0;
    }();
    return on;
#endif
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_QSA_TOPK_2LAUNCH");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          (env == 1 ? (slender::cc_major_of(major) >= 7) : (slender::cc_major_of(major) >= 8));
        cudaGetLastError();
        ok[dev] = good ? 1 : 2;
    }
    return ok[dev] == 1;
#endif
}

bool qsa_select_decode_2launch(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, float* scores_scratch,
                               int32_t* ids, void* stream, bool pooled_fp16) {
#if defined(__HIPCC__)
#if defined(SLENDER_HIP_GFX906)
    (void) pooled; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) cap; (void) s;
    (void) scores_scratch; (void) ids; (void) stream; (void) pooled_fp16;
    return false;
#else
    if (nq <= 0) return true;
    if (nq > HIP_L02_MAXQ || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        qsa_selection_width(kTopkMaxCells, s) > HIP_RPART_KMAX * R || cap < qsa_selection_width(kTopkMaxCells, s) ||
        scores_scratch == nullptr || ids == nullptr || max_blocks <= 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    int32_t* d_hist = hip_l02_hist_workspace(st);
    if (d_hist == nullptr) return false;
    const unsigned gx = (unsigned) hip_l02_cu_grid_x(nq <= 2 ? 4 : 2);
    auto launch_s1 = [&](auto fp16_tag) {
        constexpr bool F = decltype(fp16_tag)::value;
        if (nq == 1)
            hip_qsa_decode_score_hist_rows_kernel<1, F><<<dim3(gx), dim3(SCORE_WARPS * 32), 0, st>>>(
                pooled, dead, q_idx, steps, max_blocks, scores_scratch, d_hist);
        else if (nq == 2)
            hip_qsa_decode_score_hist_rows_kernel<2, F><<<dim3(gx), dim3(SCORE_WARPS * 32), 0, st>>>(
                pooled, dead, q_idx, steps, max_blocks, scores_scratch, d_hist);
        else if (nq == 3)
            hip_qsa_decode_score_hist_rows_kernel<3, F><<<dim3(gx), dim3(SCORE_WARPS * 32), 0, st>>>(
                pooled, dead, q_idx, steps, max_blocks, scores_scratch, d_hist);
        else if (nq == 4)
            hip_qsa_decode_score_hist_rows_kernel<4, F><<<dim3(gx), dim3(SCORE_WARPS * 32), 0, st>>>(
                pooled, dead, q_idx, steps, max_blocks, scores_scratch, d_hist);
        else
            hip_qsa_decode_score_hist_multi_kernel<F><<<dim3(gx, (unsigned) nq), dim3(SCORE_WARPS * 32), 0, st>>>(
                pooled, dead, q_idx, steps, max_blocks, scores_scratch, d_hist);
    };
    if (pooled_fp16) launch_s1(std::true_type{});
    else launch_s1(std::false_type{});
    hip_qsa_decode_l2_resolve_emit_kernel<<<dim3((unsigned) nq), dim3(1024), 0, st>>>(
        scores_scratch, steps, d_hist, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_decode_2launch (hip): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
#else
    if (nq <= 0) return true;
    if (nq > L02_MAXQ || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        qsa_selection_width(kTopkMaxCells, s) > RPART_KMAX * R || cap < qsa_selection_width(kTopkMaxCells, s) ||
        scores_scratch == nullptr || ids == nullptr || max_blocks <= 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    int32_t* d_hist = l02_hist_workspace(st);
    if (d_hist == nullptr) return false;
    const unsigned gx = (unsigned) l02_sm_grid_x();
    auto launch_s1 = [&](auto fp16_tag) {
        constexpr bool F = decltype(fp16_tag)::value;
        if (nq == 1)
            launch_pdl(qsa_decode_score_hist_rows_kernel<1, F>, dim3(gx), dim3(SCORE_WARPS * 32), 0, st,
                       pooled, dead, q_idx, steps, 1, max_blocks, scores_scratch, d_hist);
        else if (nq == 2)
            launch_pdl(qsa_decode_score_hist_rows_kernel<2, F>, dim3(gx), dim3(SCORE_WARPS * 32), 0, st,
                       pooled, dead, q_idx, steps, 2, max_blocks, scores_scratch, d_hist);
        else if (nq == 3)
            launch_pdl(qsa_decode_score_hist_rows_kernel<3, F>, dim3(gx), dim3(SCORE_WARPS * 32), 0, st,
                       pooled, dead, q_idx, steps, 3, max_blocks, scores_scratch, d_hist);
        else if (nq == 4)
            launch_pdl(qsa_decode_score_hist_rows_kernel<4, F>, dim3(gx), dim3(SCORE_WARPS * 32), 0, st,
                       pooled, dead, q_idx, steps, 4, max_blocks, scores_scratch, d_hist);
        else
            launch_pdl(qsa_decode_score_hist_multi_kernel<F>, dim3(gx, (unsigned) nq), dim3(SCORE_WARPS * 32), 0, st,
                       pooled, dead, q_idx, steps, max_blocks, scores_scratch, d_hist);
    };
    if (pooled_fp16) launch_s1(std::true_type{});
    else launch_s1(std::false_type{});
    launch_pdl(qsa_decode_l2_resolve_emit_kernel, dim3((unsigned) nq), dim3(1024), 0, st,
               scores_scratch, steps, d_hist, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_decode_2launch: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

bool qsa_fused_prologue_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_FUSED_PROLOGUE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool qsa_idx_qk_proj_bf16(const float* x, int64_t ldx, const uint16_t* wiq, const uint16_t* wik,
                          float* q_out, float* k_out, int64_t n_in, int n_q, int n_k, void* stream) {
#if defined(__HIPCC__)
    (void) x; (void) ldx; (void) wiq; (void) wik; (void) q_out; (void) k_out; (void) n_in; (void) n_q; (void) n_k; (void) stream;
    return false;
#else
    if (x == nullptr || wiq == nullptr || wik == nullptr || q_out == nullptr || k_out == nullptr ||
        n_in < 512 || (n_in & 1) != 0 || (ldx & 1) != 0 || n_q < 1 || n_q > 8 || n_k < 1 || n_k > 8 ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(wiq) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(wik) & 3u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int n_max = n_q > n_k ? n_q : n_k;
    if (n_max == 1) {
        constexpr int RPB = 4;
        const unsigned grid = (unsigned) ((IDX_HEADS * IDX_DIM + IDX_DIM) / RPB);
        launch_pdl(qsa_idx_qk_proj_bf16_kernel<1, RPB, true>, dim3(grid), dim3(256), 0, st,
                   x, ldx, wiq, wik, q_out, k_out, (int) n_in, n_q, n_k);
    } else if (n_max <= 4) {
        constexpr int RPB = 4;
        const unsigned grid = (unsigned) ((IDX_HEADS * IDX_DIM + IDX_DIM) / RPB);
        launch_pdl(qsa_idx_qk_proj_bf16_kernel<4, RPB, false>, dim3(grid), dim3(256), 0, st,
                   x, ldx, wiq, wik, q_out, k_out, (int) n_in, n_q, n_k);
    } else {
        constexpr int RPB = 2;
        const unsigned grid = (unsigned) ((IDX_HEADS * IDX_DIM + IDX_DIM) / RPB);
        launch_pdl(qsa_idx_qk_proj_bf16_kernel<8, RPB, false>, dim3(grid), dim3(256), 0, st,
                   x, ldx, wiq, wik, q_out, k_out, (int) n_in, n_q, n_k);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_idx_qk_proj_bf16: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

bool qsa_idx_prep_append(float* q_idx, const float* q_gamma, const int32_t* q_pos, int n_q,
                         const float* k_raw, const int32_t* k_pos_dev, int k_pos_stride, int n_k, int32_t pos_base,
                         const float* k_gamma, float epsilon, const QsaIndexerBuffers& b, float* tail_snap_dst,
                         const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
#if defined(__HIPCC__)
    (void) q_idx; (void) q_gamma; (void) q_pos; (void) n_q; (void) k_raw; (void) k_pos_dev; (void) k_pos_stride;
    (void) n_k; (void) pos_base; (void) k_gamma; (void) epsilon; (void) b; (void) tail_snap_dst; (void) s;
    (void) max_cells; (void) scaling; (void) stream;
    return false;
#else
    if (q_idx == nullptr || q_gamma == nullptr || q_pos == nullptr || k_raw == nullptr || k_pos_dev == nullptr ||
        k_gamma == nullptr || b.tail == nullptr || b.dead == nullptr || b.pooled == nullptr || b.block_pos == nullptr ||
        n_q < 1 || n_q > 16 || n_k < 1 || n_k > 16 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS ||
        s.idx_block != R || s.n_rot != 64 || max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 ||
        (pos_base % R) != 0 || (int64_t) pos_base + max_cells > INT32_MAX || !std::isfinite(epsilon) ||
        epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        return false;
    const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / 64.0f);
    const RopeKernelArgs k = scaling.kernel_args(64);
    const RopeTab rt = rope_table_for(scaling);
    const int32_t* mtab = mrope_table();
    const bool split = !b.pooled_fp16 && native_qsa_indexer_bitplane_split();
    const int n_q_rows = n_q * IDX_HEADS;
    const cudaStream_t st = (cudaStream_t) stream;
    auto launch_prep = [&](auto tab_tag, auto fp16_tag, auto split_tag) {
        launch_pdl(qsa_idx_prep_append_kernel<decltype(tab_tag)::value, decltype(fp16_tag)::value,
                                              decltype(split_tag)::value>,
                   dim3((unsigned) (n_q_rows + 1)), dim3(256), 0, st,
                   q_idx, q_gamma, q_pos, n_q_rows, k_raw, k_pos_dev, k_pos_stride, n_k, (int) pos_base,
                   k_gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos, tail_snap_dst, (int) max_cells,
                   theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
    };
    if (rt.cos != nullptr) {
        if (b.pooled_fp16) launch_prep(std::true_type{}, std::true_type{}, std::false_type{});
        else if (split) launch_prep(std::true_type{}, std::false_type{}, std::true_type{});
        else launch_prep(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (b.pooled_fp16) launch_prep(std::false_type{}, std::true_type{}, std::false_type{});
        else if (split) launch_prep(std::false_type{}, std::false_type{}, std::true_type{});
        else launch_prep(std::false_type{}, std::false_type{}, std::false_type{});
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_idx_prep_append: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else (CUDA) the same threads
    // reading them from memory; the same ids. SLENDER_TOPK_OLD=1: the original kernel
    static const bool old = std::getenv("SLENDER_TOPK_OLD") != nullptr;
    if (nq <= 0) return;
#if !defined(__HIPCC__)
    // Pillar L02: Universal sm_80+ 2-launch streaming histogram-filter + L2-survivor exact top-k (SLENDER_QSA_TOPK_2LAUNCH=1).
    // Replaces 7-launch qsa_block_topk_split (sm_80/86/89) and 8-SM cluster bottleneck (sm_90/120) for decode windows.
    if (!old && active_blocks <= 0 && nq <= L02_MAXQ && qsa_topk_2launch_on() &&
        qsa_block_topk_2launch_impl(scores, steps, nq, max_blocks, cap, s, ids, (cudaStream_t) stream)) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (2launch): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    // sm_90+: a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids.
    // SLENDER_QSA_CLUSTER=0: the one-CTA kernels below
    static const bool cluster = [] {
        const char* v = std::getenv("SLENDER_QSA_CLUSTER");
        return !v || std::atoi(v) != 0;
    }();
    if (cluster && !old && nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream))
        return;
#elif !defined(SLENDER_HIP_GFX906)
    // Pillar A07: Multi-CU 2-launch streaming histogram + L2-survivor exact top-k for HIP wave32 decode windows
    // (0-ULP bit-identical with block_topk_kernel, uses all 28-96 CUs instead of 1 CU; active_blocks <= 0 is decode only).
    if (!old && active_blocks <= 0 && nq <= HIP_L02_MAXQ && qsa_topk_2launch_on() &&
        hip_qsa_block_topk_2launch_impl(scores, steps, nq, max_blocks, cap, s, ids, (cudaStream_t) stream)) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (hip 2launch): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
#if !defined(__HIPCC__)
    // Multi-CTA split radix top-k for decode windows on Turing / Ampere / Ada (where sm_90+ cluster top-k is
    // unavailable): 0-ULP bit-exact with block_topk_kernel. Default threshold lowered from 16384 -> 4096 blocks
    // (16K+ context, covering 50K = 12,500 blocks!) so 1-query MTP-shared decode uses multiple CTAs instead of 1 CTA.
    static const int64_t split_min_blocks = [] {
        const char* v = std::getenv("SLENDER_TOPK_SPLIT_MIN_BLOCKS");
        if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_TOPK_SPLIT_MIN_BLOCKS");
        if (v != nullptr && v[0] != '\0') {
            const int64_t req = (int64_t) std::atoll(v);
            if (req > 0) return req;
        }
        return (int64_t) 4096;
    }();
    if (!old && active_blocks <= 0 && max_blocks >= split_min_blocks && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s) && topk_split_device() &&
        qsa_block_topk_split(scores, steps, nq, max_blocks, cap, ids, (cudaStream_t) stream)) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (split): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    // Partitioned Radix Top-512 (default-ON on CUDA, SLENDER_QSA_RADIX_TOPK=0 opt-out): 1 CTA/query (256 threads),
    // zero extra persistent VRAM, 0-diff exact tie-breaking vs block_topk_kernel across all contexts (4K..524K+).
    if (!old && radix_topk_on() && s.idx_block == R &&
        qsa_selection_width(kTopkMaxCells, s) <= RPART_KMAX * R &&
        cap >= qsa_selection_width(kTopkMaxCells, s)) {
        block_topk_radix_part_kernel<<<(unsigned) nq, RPART_T, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (radix_part): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    // the blocks a query can have: the call's active count when the caller knows it (the prompt path), else the capacity.
    // Decode (no count) keeps the capacity rule and the original register width: nothing changes there.
#if defined(__HIPCC__)
    const bool counted = active_blocks > 0;
#else
    // Turing: --max-context 262144 makes the stride 65538, even while a 131K prompt's active blocks fit in
    // TK_T * TK_PER registers. Use the prefill bound on sm_75, keeping max_blocks as the score-row stride.
    // Other CUDA devices keep 0.1.32's capacity rule: #337 was measured on RDNA4, and RTX 5070 64K prompts were
    // 1-3% slower. Decode/captured graphs omit the bound and never query the device here.
    static const bool capacity_guard = std::getenv("SLENDER_TOPK_CAPACITY_GUARD") != nullptr;
    // SLENDER_TOPK_ACTIVE_ANY=1 (tests): the Turing dispatch on any CUDA card, so qsa_topk_active_parity checks it
    // on whatever card runs the tests (the kernels are the same on every architecture)
    static const bool any_card = [] { const char* v = std::getenv("SLENDER_TOPK_ACTIVE_ANY"); return v && v[0] == '1'; }();
    const bool counted = !capacity_guard && active_blocks > 0 && active_blocks <= max_blocks &&
                         (any_card || topk_active_device());
#endif
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t) TK_T * (counted ? TK_PER_MAX : TK_PER);
#if defined(__HIPCC__)
    // gfx1201: below ~28K cells (7,168 blocks) the 1,024-thread kernel's fixed cost loses to the ref.  SLENDER_TOPK_REG_MIN_BLOCKS
    // moves the line (0: the register kernel always); gfx1151's table sets 4096, the crossover with the cooperative scan
    static const int64_t kRegMinBlocks = [] {
        const char* v = std::getenv("SLENDER_TOPK_REG_MIN_BLOCKS");
        return v != nullptr ? (int64_t) std::atoll(v) : (int64_t) 7168;
    }();
    const bool too_small = counted && reach < kRegMinBlocks;
    // campaign3: `reach > fit` no longer forces the ref radix - the wide kernel below takes it (same ids).
    if (old || too_small) {
#else
    constexpr int64_t kWideMinBlocks = 4608;   // RTX 3060: a prompt batch below ~18K cells is faster on the ref
    const bool too_small = reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks;
    if (old || too_small) {
#endif
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    // Turing prefill (the `counted` bound) above ~90K cells (22,528 blocks): the wide kernel, which reads the keys
    // coalesced, instead of the register kernel's uncoalesced per-thread runs (PR #743: 131K, 1.03 -> 0.75 ms); the
    // same ids.  SLENDER_TOPK_STREAM=0 restores the register kernel there.
    // campaign3: on HIP too (was CUDA-only; gfx11 has no sm_90 cluster path and fell to the ref radix past the
    // register kernel's reach - the deep-decode top-k cost).  Same ids as the ref kernel.
    static const bool turing_wide = [] {
        const char* v = std::getenv("SLENDER_TOPK_STREAM");
        return v == nullptr || v[0] != '0';
    }();
#if !defined(__HIPCC__)
    static const int topk_w2_min = [] {
        const char* v = std::getenv("SLENDER_TOPK_WIDE_V2");
        if (v != nullptr && v[0] == '0' && v[1] == '\0') return -1;
        if (v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n > 1) return n;
        }
        return 4096;   // 2-pass coalesced float4 12-bit radix + SMEM resolve for active reach >= 4096 blocks (16K+ cells)
    }();
    static const bool topk_512 = [] {
        const char* v = std::getenv("SLENDER_TOPK_512");
        return v == nullptr || v[0] != '0';
    }();
    const bool has_active = !capacity_guard && active_blocks > 0 && active_blocks <= max_blocks;
    const int64_t act_reach = has_active ? active_blocks : reach;
    if (has_active && topk_w2_min >= 0 && act_reach >= topk_w2_min) {
        block_topk_wide_v2_kernel<<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (w2): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    if (has_active && topk_512 && act_reach <= 512 * 8) {
        block_topk_reg512_kernel<8, 1><<<(unsigned) nq, 512, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (512): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    if (reach > fit || (turing_wide && counted && reach > 22528)) {   // past the register kernel's reach, or Turing's band
#if !defined(__HIPCC__)
        if (counted && nq <= TS_MAXQ && reach > 28672 && topk_sample_on()) {   // one read of the scores (below ~115K cells the wide kernel is as fast)
            block_topk_sample_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
            block_topk_wide_kernel<true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        } else
#endif
        block_topk_wide_kernel<false><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    } else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

#if !defined(__HIPCC__) && defined(SLENDER_EXPERIMENTAL_SM60)
// SLENDER_SCORES_DX: 0 off, 1 on for any CUDA card; unset: on for compute capability 6.x (block_scores_dx_kernel).
// `sms`: the device's multiprocessors (the grid: as many CTAs as fit on each).
static bool scores_dx_device(int& sms) {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_SCORES_DX");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    static thread_local int cached_device = -1, cached_sms = 0;
    static thread_local bool pascal = false;
    if (dev != cached_device) {
        int major = 0;
        pascal = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                 slender::cc_major_of(major) == 6;
        if (cudaDeviceGetAttribute(&cached_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) cached_sms = 0;
        cudaGetLastError();
        cached_device = dev;
    }
    sms = cached_sms;
    return sms > 0 && (env > 0 || pascal);
}

template <int NQ>
static void scores_dx_launch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t max_blocks,
                             float* scores, int sms, cudaStream_t st) {
    const size_t smem = (size_t) (DX_NB * DX_KS + NQ * IDX_HEADS * IDX_DIM + NQ * IDX_HEADS * DX_NB) * sizeof(float);
    static thread_local int per_sm[64][9] = {};          // CTAs per multiprocessor, by device and NQ
    int dev = 0;
    cudaGetDevice(&dev);
    int& occ = per_sm[dev & 63][NQ];
    if (occ == 0 && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, block_scores_dx_kernel<NQ>, DX_T, smem) !=
                         cudaSuccess || occ < 1)) {
        cudaGetLastError();
        occ = 2;
    }
    const int64_t tiles = (max_blocks + DX_NB - 1) / DX_NB, want = (int64_t) occ * sms;
    const unsigned grid = (unsigned) (want < tiles ? want : tiles);
    block_scores_dx_kernel<NQ><<<grid, DX_T, smem, st>>>(pooled, q_idx, steps, max_blocks, scores);
}

static bool qsa_block_scores_dx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                int64_t nq, int64_t max_blocks, float* scores, void* stream) {
    int sms = 0;
    if (nq < 1 || nq > MQ || !scores_dx_device(sms)) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    switch (nq) {
        case 1: scores_dx_launch<1>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 2: scores_dx_launch<2>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 3: scores_dx_launch<3>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 4: scores_dx_launch<4>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 5: scores_dx_launch<5>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 6: scores_dx_launch<6>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 7: scores_dx_launch<7>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        default: scores_dx_launch<8>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
    }
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (dx): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

#if !defined(__HIPCC__) && defined(SLENDER_EXPERIMENTAL_SM60)
// SLENDER_TOPK_MULTI: 0 off, 1 on for any CUDA card and capacity; unset: on for compute capability 6.x past the register
// kernel's reach (GP100: 0.39 -> 0.04 ms per call at 300K cells; see block_topk_multi_hist_kernel)
static int topk_multi_mode() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_TOPK_MULTI");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env >= 0) return env != 0 ? 1 : 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return 0; }
    static thread_local int cached_device = -1;
    static thread_local int mode = 0;
    if (dev != cached_device) {
        int major = 0;
        mode = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       slender::cc_major_of(major) == 6 ? 2 : 0;
        cudaGetLastError();
        cached_device = dev;
    }
    return mode;
}

static bool qsa_block_topk_multi(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                 int32_t* ids, void* stream, int32_t* scratch) {
    // CTAs per query from the capacity (the grid is fixed in a captured graph; each CTA's share follows n_bid): one per
    // 2,048 blocks, at most MT_NMAX. SLENDER_TOPK_MULTI_N: a fixed count (tests)
    static const int n_env = [] { const char* v = std::getenv("SLENDER_TOPK_MULTI_N"); return v ? std::atoi(v) : 0; }();
    int64_t n = n_env > 0 ? n_env : (max_blocks + 2047) / 2048;
    n = n < 1 ? 1 : n > MT_NMAX ? MT_NMAX : n;
    const dim3 grid((unsigned) n, (unsigned) nq);
    const cudaStream_t st = (cudaStream_t) stream;
    block_topk_multi_hist_kernel<0><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<1><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<2><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<3><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_count_kernel<<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_emit_kernel<<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, cap, ids, scratch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

// ---- SLENDER_SELECT_LONG (verify.cpp, opt-in): the decode select past ~64K cells.  Outside the SM60 build (and on HIP)
// these are the plain calls; the scratch is never asked for.
int64_t qsa_topk_multi_scratch_ints(int64_t nq) {
#if !defined(__HIPCC__) && defined(SLENDER_EXPERIMENTAL_SM60)
    return (nq < MT_MAXQ ? nq : MT_MAXQ) * (int64_t) MT_Q_INTS;
#elif defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    return (nq < HIP_MT_MAXQ ? nq : HIP_MT_MAXQ) * (int64_t) HIP_MT_Q_INTS;
#else
    (void) nq;
    return 0;
#endif
}

void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch) {
#if !defined(__HIPCC__) && defined(SLENDER_EXPERIMENTAL_SM60)
    // several CTAs per query through the caller's scratch (decode calls: no active count, a few queries)
    static const bool old = std::getenv("SLENDER_TOPK_OLD") != nullptr;
    if (nq > 0 && multi_scratch != nullptr && !old && active_blocks <= 0 && nq <= MT_MAXQ && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s)) {
        const int mode = topk_multi_mode();
        if ((mode == 1 || (mode == 2 && max_blocks > (int64_t) TK_T * TK_PER)) &&
            qsa_block_topk_multi(scores, steps, nq, max_blocks, cap, ids, stream, multi_scratch))
            return;
    }
#elif defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    static const bool old = std::getenv("SLENDER_TOPK_OLD") != nullptr;
    static const int mt_env = [] {
        const char* v = std::getenv("SLENDER_TOPK_MULTI");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (nq > 0 && multi_scratch != nullptr && !old && active_blocks <= 0 && nq <= HIP_MT_MAXQ && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s) && (mt_env == 1 || (mt_env < 0 && !qsa_topk_2launch_on()))) {
        if (hip_qsa_block_topk_multi(scores, steps, nq, max_blocks, cap, ids, stream, multi_scratch))
            return;
    }
#else
    (void) multi_scratch;
#endif
    qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
}

void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           bool pooled_fp16) {
#if !defined(__HIPCC__) && defined(SLENDER_EXPERIMENTAL_SM60)
    if (!pooled_fp16 && nq > 0 && s.idx_dim == IDX_DIM && s.idx_n_head == IDX_HEADS && s.idx_block == R && scores_multi_on() &&
        nq <= MQ && active_blocks <= 0 &&
        qsa_block_scores_dx(pooled, dead, q_idx, steps, nq, max_blocks, scores, stream))
        return;
#endif
    qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks, pooled_fp16);
}

namespace {

constexpr int SHARE_TAIL_T = 256;

__global__ void __launch_bounds__(SHARE_TAIL_T) qsa_share_selection_tail_kernel(int32_t* __restrict__ ids,
                                                                                const int32_t* __restrict__ steps,
                                                                                int64_t cap) {
    const int64_t r = (int64_t) blockIdx.x + 1;   // target row 1..n_q-1 of the contiguous speculative chain
    const int32_t* st0 = steps;
    const int32_t* str = steps + r * kStepCount;
    const int64_t pos0 = (int64_t) __ldg(st0 + kStepPos);
    const int64_t w0 = (int64_t) __ldg(st0 + kStepWidth);
    const int64_t pos_r = (int64_t) __ldg(str + kStepPos);
    const int64_t n_kv_r = (int64_t) __ldg(str + kStepNKv);
    const int64_t wr = (int64_t) __ldg(str + kStepWidth);
    const int32_t* src = ids;
    int32_t* dst = ids + r * cap;
    const int t = threadIdx.x;
    if (wr <= 0) return;
    if (n_kv_r <= wr) {
        // Short context (seq_len <= topk): exact identity [0..n_kv_r-1]
        for (int64_t j = t; j < n_kv_r; j += SHARE_TAIL_T) dst[j] = (int32_t) j;
        return;
    }
    // Long context (seq_len > topk): reuse row 0's selected indices (preserving front attention sinks and recent
    // local tokens up to pos0) and append all newly added causal positions pos0 + 1 .. pos_r.
    int64_t n_new = pos_r - pos0;
    if (n_new < 0) n_new = 0;
    if (n_new > wr) n_new = wr;
    const int64_t keep = wr - n_new;
    const int64_t drop = w0 > keep ? (w0 - keep) : 0;
    const int64_t sink = keep < 64 ? keep : 64;
    const int64_t last0 = w0 > 0 ? (w0 - 1) : 0;
    for (int64_t j = t; j < wr; j += SHARE_TAIL_T) {
        int32_t val;
        if (j < sink) {
            val = __ldg(src + (j <= last0 ? j : last0));
        } else if (j < keep) {
            const int64_t si = j + drop;
            val = __ldg(src + (si <= last0 ? si : last0));
        } else {
            val = (int32_t) (pos0 + 1 + (j - keep));
        }
        dst[j] = val;
    }
}

constexpr int TRANSLATE_T = 256;

__global__ void __launch_bounds__(TRANSLATE_T) qsa_translate_slots_kernel(const int32_t* __restrict__ ids,
                                                                          const int32_t* __restrict__ page_table,
                                                                          const int32_t* __restrict__ steps,
                                                                          int64_t cap, int n_kv_heads, int page_size,
                                                                          int page_shift,
                                                                          int32_t* __restrict__ phys_slots) {
    const int64_t qi = (int64_t) blockIdx.y;
    const int64_t j = (int64_t) blockIdx.x * TRANSLATE_T + threadIdx.x;
    if (j >= cap) return;
    const int width = __ldg(steps + qi * kStepCount + kStepWidth);
    if (j >= width) return;
    const int cell = __ldg(ids + qi * cap + j);
    int pg_idx, pg_off;
    if (page_shift >= 0) {
        pg_idx = cell >> page_shift;
        pg_off = cell & (page_size - 1);
    } else {
        pg_idx = cell / page_size;
        pg_off = cell % page_size;
    }
    const int32_t page = __ldg(page_table + pg_idx);
    phys_slots[qi * cap + j] =
        (page >= 0) ? (int32_t) ((int64_t) page * n_kv_heads * page_size + pg_off) : -1;
}

}  // namespace

void qsa_share_selection_tail(int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, void* stream) {
    if (n_q <= 1 || !ids || !steps || cap <= 0) return;
    qsa_share_selection_tail_kernel<<<(unsigned) (n_q - 1), SHARE_TAIL_T, 0, (cudaStream_t) stream>>>(ids, steps, cap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_share_selection_tail: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_translate_slots(const int32_t* ids, const int32_t* page_table, const int32_t* steps, int64_t n_q,
                         int64_t cap, const QsaShapes& s, int32_t* phys_slots, void* stream) {
    if (n_q <= 0 || cap <= 0) return;
    if (!ids || !page_table || !steps || !phys_slots || s.page_size <= 0 || s.n_head_kv <= 0) {
        std::fprintf(stderr, "qsa_translate_slots: missing buffers or invalid geometry\n");
        std::exit(1);
    }
    const int ps = (int) s.page_size;
    int shift = -1;
    if ((ps & (ps - 1)) == 0) {
        shift = 0;
        for (int v = ps; v > 1; v >>= 1) ++shift;
    }
    const dim3 grid((unsigned) ((cap + TRANSLATE_T - 1) / TRANSLATE_T), (unsigned) n_q);
    qsa_translate_slots_kernel<<<grid, TRANSLATE_T, 0, (cudaStream_t) stream>>>(
        ids, page_table, steps, cap, (int) s.n_head_kv, ps, shift, phys_slots);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_translate_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

QsaSelectWindow qsa_select_window(int64_t nq_total, int64_t sel_batch, int64_t max_blocks, int64_t chunk_last_block,
                                  uint64_t scratch_bytes) {
    QsaSelectWindow w;
    w.batch = sel_batch > 0 ? sel_batch : 256;
    w.stride = max_blocks > 0 ? max_blocks : 0;
    if (max_blocks <= 0 || sel_batch <= 0 || chunk_last_block < 0) return w;
    // Align chunk reach + 2 up to 64 floats (256 B) and clamp to session capacity max_blocks.
    const int64_t aligned = ((chunk_last_block + 2 + 63) / 64) * 64;
    const int64_t cols = aligned < max_blocks ? aligned : max_blocks;
    if (cols <= 0) return w;
    const int64_t cap_rows = (sel_batch * max_blocks) / cols;
    const int64_t l2_rows = two_pass::kWindowScoreBytes / (cols * (int64_t) sizeof(float));
    int64_t rows = cap_rows < l2_rows ? cap_rows : l2_rows;
    if (rows >= 256) rows = (rows / 256) * 256;
    else if (rows >= TC_QT) rows = (rows / TC_QT) * TC_QT;
    else rows = sel_batch;
    if (rows > 4096) rows = 4096;
    if (nq_total > 0 && rows > nq_total) {
        const int64_t nq_up = ((nq_total + TC_QT - 1) / TC_QT) * TC_QT;
        rows = nq_up < rows ? nq_up : rows;
    }
    if (scratch_bytes > 0) {
        while (rows > sel_batch && two_pass::layout(rows, cols).total > scratch_bytes) {
            const int64_t half = ((rows / 2) / TC_QT) * TC_QT;
            rows = half >= sel_batch ? half : sel_batch;
        }
    }
    if (rows <= 0) rows = sel_batch;
    w.batch = rows;
    w.stride = cols;
    return w;
}

// ==== SLENDER_SELECT_TWO_PASS (exact 2-pass QSA block scoring; qsa_two_pass.hpp has the bound) ====
// qsa_block_scores_tc computes every block score in 3xTF32.  Here every block is scored once in single-pass TF32
// (S1), a per-block bound eps encloses today's 3xTF32 score S3 in [S1 - eps, S1 + eps], and only the blocks whose
// interval reaches the query's top-k cut-off are scored again, with block_scores_tc_kernel's arithmetic, bit for bit.
// qsa_block_topk then reads a row whose every block lies on the same side of the threshold as in today's row and
// whose blocks at the threshold hold today's exact scores: the same threshold, the same ties, the same cells.
#if !defined(__HIPCC__)
__device__ unsigned long long g_tp_stats[two_pass::kStatCount];

namespace {
namespace tp = slender::kernels::two_pass;

constexpr int TP1_ITER = 8;      // 32-block tiles per single-pass CTA (its query fragments are loaded once)
constexpr int TPB_T = 512;       // the band kernel's threads (one query per CTA)
static_assert(TPB_T == IDX_HEADS * IDX_DIM, "the band kernel reads one query element per thread");

__device__ __forceinline__ float tp_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float tp_key_float(uint32_t k) {   // order_key's inverse (keys of non-NaN floats)
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// The single-pass enclosure of block b's 3xTF32 score from its single-pass score s: [lo, hi], eps rounded up and the
// ends rounded outwards.  False: no bound (a non-finite score, norm or coefficient, or a bound past kMaxEps).
__device__ __forceinline__ bool tp_interval(float s, float2 kn, float P, float Q, float& lo, float& hi, float& e) {
    e = __fmaf_ru(P, kn.y, __fmaf_ru(Q, kn.x, tp::kAbs));
    if (!(e <= tp::kMaxEps) || !(fabsf(s) <= FLT_MAX)) return false;
    lo = __fsub_rd(s, e);
    hi = __fadd_ru(s, e);
    return true;
}

// The key norms (upper bounds): per pooled block |tf32(k)| and |tf32(k - tf32(k))|, the split block_scores_tc_kernel
// makes, in double with every operation rounded up; a non-finite norm becomes +inf (its blocks are never bounded).
__global__ void __launch_bounds__(256) tp_keys_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                      float2* __restrict__ kn) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(pooled + b * IDX_DIM)[lane];
    const float x[4] = {v.x, v.y, v.z, v.w};
    double sh = 0.0, sl = 0.0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float h = __uint_as_float(tf32_hi(x[j]));
        const float l = __uint_as_float(tf32_hi(x[j] - h));
        sh = __dadd_ru(sh, __dmul_ru((double) h, (double) h));
        sl = __dadd_ru(sl, __dmul_ru((double) l, (double) l));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sh = __dadd_ru(sh, __shfl_xor_sync(0xffffffffu, sh, o));
        sl = __dadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
    }
    if (lane == 0) {
        float kh = __double2float_ru(__dsqrt_ru(sh)), kl = __double2float_ru(__dsqrt_ru(sl));
        if (!(kh <= FLT_MAX)) kh = tp_inf();
        if (!(kl <= FLT_MAX)) kl = tp_inf();
        kn[b] = make_float2(kh, kl);
    }
}

// Pass 1: S1 = sum over the heads of relu(tf32(q) . tf32(k)), one MMA per step (block_scores_tc_kernel makes three).
// Warp h is head h and keeps its 16 steps of A fragments in registers; a CTA is one 16-query tile (blockIdx.x, so the
// CTAs that run together read the same keys) and TP1_ITER tiles of 32 blocks.  Blocks < n_bid only, as today; the
// tail block is block_scores_tail_kernel's.  Also clears the tile flags the band kernel sets.
__global__ void __launch_bounds__(128) tp_score1_kernel(const float* __restrict__ pooled,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int64_t nq,
                                                        int64_t max_blocks, int64_t reach, float* __restrict__ out,
                                                        int* __restrict__ tiles) {
    __shared__ __align__(16) uint32_t sK[TC_NB * TC_KS];   // XOR-swizzled by row & 7
    __shared__ float red[IDX_HEADS][TC_QT][TC_NB + 1];
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    if (blockIdx.y == 0 && t == 0) tiles[blockIdx.x] = 0;
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    uint32_t a[16][4];   // rows gid and gid + 8, k = 8s + tig and 8s + tig + 4 (the m16n8k8 A fragment)
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            a[s][0] = tf32_hi(r0 ? qa[8 * s] : 0.f);
            a[s][1] = tf32_hi(r1 ? qb[8 * s] : 0.f);
            a[s][2] = tf32_hi(r0 ? qa[8 * s + 4] : 0.f);
            a[s][3] = tf32_hi(r1 ? qb[8 * s + 4] : 0.f);
        }
    }
    __syncthreads();
    int hi_nbid = 0;
    for (int i = 0; i < TC_QT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    for (int it = 0; it < TP1_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TP1_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();                              // the previous tile's sK and red reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            *reinterpret_cast<uint4*>(sK + r * TC_KS + (c ^ (r & 7)) * 4) =
                make_uint4(tf32_hi(v.x), tf32_hi(v.y), tf32_hi(v.z), tf32_hi(v.w));
        }
        __syncthreads();
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int off0 = ((8 * s) ^ (gid * 4)) + tig;
            const int off1 = ((8 * s + 4) ^ (gid * 4)) + tig;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = sK + (n * 8 + gid) * TC_KS;
                const uint32_t b[2] = {kr[off0], kr[off1]};
                mma_tf32(acc[n], a[s], b);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            red[h][gid][c] = acc[n][0] > 0.0f ? acc[n][0] : 0.0f;
            red[h][gid][c + 1] = acc[n][1] > 0.0f ? acc[n][1] : 0.0f;
            red[h][gid + 8][c] = acc[n][2] > 0.0f ? acc[n][2] : 0.0f;
            red[h][gid + 8][c + 1] = acc[n][3] > 0.0f ? acc[n][3] : 0.0f;
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e / TC_NB, c = e % TC_NB;
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= s_nbid[r] || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
}

// Exact power-of-2 scaling helper for FP16 Pass-1 screening:
// scale = 2^floor(log2(amax)) clamped to [2^-114, 2^115], inv = 2^-floor(log2(amax)) so scale * inv == 1.0f exact,
// multiplying by inv shifts only the FP32 exponent (0-ULP mantissa preservation), and |v * inv| < 2.0f never overflows FP16.
__device__ __forceinline__ void tp_pow2_scale(float amax, float& scale, float& inv) {
    if (!(amax > 0.0f) || !(amax <= FLT_MAX)) {
        scale = 1.0f;
        inv = 1.0f;
        return;
    }
    uint32_t eb = __float_as_uint(amax) & 0x7f800000u;
    if (eb < 0x06800000u) eb = 0x06800000u;        // 2^-114
    else if (eb > 0x79000000u) eb = 0x79000000u;   // 2^+115
    scale = __uint_as_float(eb);
    inv = __uint_as_float((254u << 23) - eb);
}

// Pass 1 (FP16 MMA, sm_80+, opt-out SLENDER_IDX_FP16_P1=0):
// Computes power-of-2 scaled S1 = sum_h relu(scale_q * scale_k * (f16(q/scale_q) . f16(k/scale_k))) using
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (2x Tensor Core throughput + TCF_QT=32 halves pooled loads).
// Because normal FP16 shares TF32's 10-bit mantissa grid (|f16(v) - (vh + vl)| <= |vl| + 2^-21 |v|), pairing with
// tp_band_kernel<true> (+2^-16 * a * kSlack on Q) certifies S3 in [S1 - eps, S1 + eps] -> 0-ULP identical top-k IDs.
__global__ void __launch_bounds__(128, 3) tp_score1_f16_kernel(const float* __restrict__ pooled,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps, int64_t nq,
                                                               int64_t max_blocks, int64_t reach,
                                                               float* __restrict__ out, int* __restrict__ tiles) {
#if !SLENDER_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out; (void) tiles;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16 U;
    __shared__ float sScaleK[TCF_NB];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TCF_QT;
    // Clear BOTH 16-query tile flags covered by this 32-query CTA before any early return.
    if (blockIdx.y == 0 && t == 0) {
        tiles[blockIdx.x * 2] = 0;
        if (q0 + TC_QT < nq) tiles[blockIdx.x * 2 + 1] = 0;
    }
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    float scale_q[2][2], inv_q[2][2];
    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        float ma = 0.0f, mb = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (ra) {
                const float2 va0 = qa2[8 * s + tig], va1 = qa2[8 * s + 4 + tig];
                ma = fmaxf(ma, fmaxf(fmaxf(fabsf(va0.x), fabsf(va0.y)), fmaxf(fabsf(va1.x), fabsf(va1.y))));
            }
            if (rb) {
                const float2 vb0 = qb2[8 * s + tig], vb1 = qb2[8 * s + 4 + tig];
                mb = fmaxf(mb, fmaxf(fmaxf(fabsf(vb0.x), fabsf(vb0.y)), fmaxf(fabsf(vb1.x), fabsf(vb1.y))));
            }
        }
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
        tp_pow2_scale(ma, scale_q[m][0], inv_q[m][0]);
        tp_pow2_scale(mb, scale_q[m][1], inv_q[m][1]);
        const float ia = inv_q[m][0], ib = inv_q[m][1];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = pack_f16x2<false>(va0.x * ia, va0.y * ia);
            aq[m][s][1] = pack_f16x2<false>(vb0.x * ib, vb0.y * ib);
            aq[m][s][2] = pack_f16x2<false>(va1.x * ia, va1.y * ia);
            aq[m][s][3] = pack_f16x2<false>(vb1.x * ib, vb1.y * ib);
        }
    }

    const int kr_id = h * 8 + gid;  // 0..31: one key block per 4-thread group (tig = 0..3)
    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
        float4 kv[8];
        float mk = 0.0f;
        const bool k_valid = (b0 + kr_id < b_lim);
        const float4* kptr = reinterpret_cast<const float4*>(pooled + (k_valid ? (b0 + kr_id) : 0) * IDX_DIM);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = u * 4 + tig;
            kv[u] = k_valid ? kptr[c] : make_float4(0.f, 0.f, 0.f, 0.f);
            mk = fmaxf(mk, fmaxf(fmaxf(fabsf(kv[u].x), fabsf(kv[u].y)), fmaxf(fabsf(kv[u].z), fabsf(kv[u].w))));
        }
        mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, 2));
        mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, 1));
        float sk = 1.0f, ik = 1.0f;
        tp_pow2_scale(mk, sk, ik);
        if (tig == 0) sScaleK[kr_id] = sk;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = u * 4 + tig;
            const uint32_t p0 = pack_f16x2<false>(kv[u].x * ik, kv[u].y * ik);
            const uint32_t p1 = pack_f16x2<false>(kv[u].z * ik, kv[u].w * ik);
            const int col_swz = (2 * c) ^ ((kr_id & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[kr_id][col_swz]) = make_uint2(p0, p1);
        }
        __syncthreads();
        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int swz = gid << 2;
            const int c0 = (8 * s + tig) ^ swz;
            const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = &U.sK[n * 8 + gid][0];
                const uint32_t k0 = kr[c0], k1 = kr[c1];
                mma_f16_k16<false>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<false>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const float sk0 = sScaleK[c], sk1 = sScaleK[c + 1];
            const float d00 = (acc0[n][0] * scale_q[0][0]) * sk0;
            const float d01 = (acc0[n][1] * scale_q[0][0]) * sk1;
            const float d02 = (acc0[n][2] * scale_q[0][1]) * sk0;
            const float d03 = (acc0[n][3] * scale_q[0][1]) * sk1;
            const float d10 = (acc1[n][0] * scale_q[1][0]) * sk0;
            const float d11 = (acc1[n][1] * scale_q[1][0]) * sk1;
            const float d12 = (acc1[n][2] * scale_q[1][1]) * sk0;
            const float d13 = (acc1[n][3] * scale_q[1][1]) * sk1;
            *reinterpret_cast<float2*>(&U.red[h][gid][c]) =
                make_float2(d00 > 0.0f ? d00 : 0.0f, d01 > 0.0f ? d01 : 0.0f);
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) =
                make_float2(d02 > 0.0f ? d02 : 0.0f, d03 > 0.0f ? d03 : 0.0f);
            *reinterpret_cast<float2*>(&U.red[h][16 + gid][c]) =
                make_float2(d10 > 0.0f ? d10 : 0.0f, d11 > 0.0f ? d11 : 0.0f);
            *reinterpret_cast<float2*>(&U.red[h][16 + gid + 8][c]) =
                make_float2(d12 > 0.0f ? d12 : 0.0f, d13 > 0.0f ? d13 : 0.0f);
        }
        __syncthreads();
        for (int e = t; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

// block_topk_kernel's threshold over a list in shared memory: the largest key k such that the weighted entries with
// a key >= k reach `width`, 8 bits a pass with that kernel's digit rule.
__device__ uint32_t tp_select(const uint32_t* __restrict__ key, const int32_t* __restrict__ blk, int n, int width,
                              bool unit, int64_t n_bid, int w_tail, int* hist, int* s_misc) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TPB_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i0 = 0; i0 < n; i0 += TPB_T) {       // the same trip count in every thread: whole warps match
            const int i = i0 + t;
            const uint32_t k = i < n ? key[i] : 0u;
            const bool hit = i < n && (k & hi_mask) == (prefix & hi_mask);
            const bool tail = hit && !unit && blk[i] == n_bid;
            const int d = (int) ((k >> shift) & 255u);
            const int g = hit && !tail ? d : 256;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
            if (g < 256) atomicAdd(&hist[d], unit ? 1 : R);
#else
            const unsigned grp = __match_any_sync(0xffffffffu, g);   // one add per digit and warp
            if (g < 256 && lane == __ffs(grp) - 1) atomicAdd(&hist[d], (unit ? 1 : R) * __popc(grp));
#endif
            if (tail) atomicAdd(&hist[d], w_tail);
        }
        __syncthreads();
        if (warp == 0) {                              // the digit: lane l holds digits 8l .. 8l + 7
            int v[8], local = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = hist[lane * 8 + j]; local += v[j]; }
            int suf = local;                          // cells in this lane's digits and every higher one
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += y;
            }
            int cum = above + suf - local, best = -1, best_cum = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                const int dd = lane * 8 + j;
                if (best < 0 && dd >= 1 && cum + v[j] >= width) { best = dd; best_cum = cum; }
                cum += v[j];
            }
            const unsigned m = __ballot_sync(0xffffffffu, best >= 0);
            const int top = m ? 31 - __clz((int) m) : 0;
            const int dsel = __shfl_sync(0xffffffffu, best, top), csel = __shfl_sync(0xffffffffu, best_cum, top);
            const int all = __shfl_sync(0xffffffffu, suf, 0), h0 = __shfl_sync(0xffffffffu, v[0], 0);
            if (lane == 0) {
                s_misc[0] = m ? dsel : 0;
                s_misc[1] = m ? csel : above + all - h0;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_misc[0] << shift;
        above = s_misc[1];
        __syncthreads();
    }
    return prefix;
}

// Per query: certified error-band identification.  Lists blocks whose [S1 - eps, S1 + eps] reaches [max(T1 - E, F), T1 + E]
// by residue b % 8 for bit-exact 3xTF32 re-scoring; flags any unsettled query so its 16-query tile runs tp_full_kernel.
// F16P1=true adds certified FP16 Pass-1 tie/subnormal margin (+2^-16 * a * kSlack on Q; >4x worst-case 2^-18 bound).
template <bool F16P1 = false>
__global__ void __launch_bounds__(TPB_T) tp_band_kernel(const float* __restrict__ scores,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int64_t max_blocks,
                                                        const float2* __restrict__ kn, float2* __restrict__ qc,
                                                        int* __restrict__ mode, int* __restrict__ cnt,
                                                        int* __restrict__ ids, int* __restrict__ tiles) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_key = tp_sm;                                           // [kCandCap] S1 keys (first: the sample)
    int32_t* c_blk = reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap);  // [kCandCap] their blocks
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_n, s_bad, s_wf[TPB_T / 32], s_cnt[8];
    __shared__ float s_e[TPB_T / 32], s_P, s_Q, s_E;
    __shared__ double s_hn[TPB_T / 32][2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (qi == 0 && t == 0) atomicAdd(&g_tp_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {                              // every cell is selected: qsa_block_topk reads no score
        if (t == 0) { mode[qi] = 0; atomicAdd(&g_tp_stats[tp::kStIdentity], 1ull); }
        return;
    }
    {   // 1. a = sum_h |tf32(q_h)|, c = sum_h |tf32(q_h - tf32(q_h))|, rounded up; warps 4h .. 4h + 3 hold head h
        const float x = q_idx[qi * IDX_HEADS * IDX_DIM + t];
        const float hx = __uint_as_float(tf32_hi(x));
        const float lx = __uint_as_float(tf32_hi(x - hx));
        double sh = __dmul_ru((double) hx, (double) hx), sl = __dmul_ru((double) lx, (double) lx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sh = __dadd_ru(sh, __shfl_xor_sync(0xffffffffu, sh, o));
            sl = __dadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
        }
        if (lane == 0) { s_hn[warp][0] = sh; s_hn[warp][1] = sl; }
        if (t == 0) { s_n = 0; s_bad = 0; }
        if (t < 8) s_cnt[t] = 0;
        __syncthreads();
        if (t == 0) {
            double a = 0.0, c = 0.0;
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                double eh = 0.0, el = 0.0;
                for (int w = 0; w < 4; ++w) { eh = __dadd_ru(eh, s_hn[4 * hh + w][0]); el = __dadd_ru(el, s_hn[4 * hh + w][1]); }
                a = __dadd_ru(a, __dsqrt_ru(eh));
                c = __dadd_ru(c, __dsqrt_ru(el));
            }
            double P = 0.0, Q = 0.0;
            tp::coefficients(a, c, P, Q);             // RN in double: far inside kSlack
            if constexpr (F16P1) {
                // Covers FP16 subnormal tail (2 * 2^-21) + tie cross-term (2^-19) with >4x safety margin.
                Q = __dadd_ru(Q, __dmul_ru(0x1p-16 * tp::kSlack, a));
            }
            s_P = __double2float_ru(P);
            s_Q = __double2float_ru(Q);
        }
        __syncthreads();
    }
    const float P = s_P, Q = s_Q;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const float* sc = scores + qi * max_blocks;
    bool full = !(P <= tp::kMaxEps && Q <= tp::kMaxEps);
    float F = -tp_inf();
    if (!full && nb > tp::kCandCap) {                 // 2. the sample
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPB_T) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;                          // no bound, or no cells: the lowest key
            if (b < n_bid) {
                float lo, hi, e;
                if (tp_interval(sc[b], kn[b], P, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                k = order_key(sc[b]);
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        const uint32_t fk = tp_select(c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_misc);
        if (fk != 0u) F = tp_key_float(fk);
    }
    int wf = 0;
    float emax = 0.0f;
    bool bad = false;
    if (!full) {                                      // 3. one read of every block
        for (int64_t b = t; b < nb; b += TPB_T) {
            float lo, hi, e = 0.0f, s;
            int w;
            if (b < n_bid) {
                w = R;
                s = sc[b];
                if (!tp_interval(s, kn[b], P, Q, lo, hi, e)) { bad = true; continue; }
            } else {
                w = w_tail;
                if (w == 0) continue;
                s = lo = hi = sc[b];                  // the tail kernel's score: today's
            }
            if (lo >= F) wf += w;
            if (hi >= F) {
                const int pos = atomicAdd(&s_n, 1);
                if (pos < tp::kCandCap) { c_key[pos] = order_key(s); c_blk[pos] = (int32_t) b; }
                emax = fmaxf(emax, e);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        wf += __shfl_xor_sync(0xffffffffu, wf, o);
        emax = fmaxf(emax, __shfl_xor_sync(0xffffffffu, emax, o));
    }
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { s_wf[warp] = wf; s_e[warp] = emax; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        float E = 0.0f;
        for (int w = 0; w < TPB_T / 32; ++w) { W += s_wf[w]; E = fmaxf(E, s_e[w]); }
        s_misc[0] = W;
        s_E = E;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_misc[0] < width;
    if (!full) {
        // 4. T1, then 5. the window [lo_b, hi_b] that holds today's threshold
        const uint32_t t1k = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        const float T1 = tp_key_float(t1k), E = s_E;
        const float lo_b = fmaxf(__fsub_rd(T1, E), F), hi_b = __fadd_ru(T1, E);
        for (int i = t; i < n; i += TPB_T) {
            const int64_t b = c_blk[i];
            if (b >= n_bid) continue;                 // the tail block holds today's score already
            float lo, hi, e;
            tp_interval(tp_key_float(c_key[i]), kn[b], P, Q, lo, hi, e);   // bounded in 3: the same result
            if (hi >= lo_b && lo <= hi_b) {
                const int r = (int) (b & 7);
                const int p = atomicAdd(&s_cnt[r], 1);
                if (p < tp::kResCap) ids[(qi * 8 + r) * tp::kResCap + p] = (int32_t) b;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int tot = 0, mx = 0;
        for (int r = 0; r < 8; ++r) { tot += s_cnt[r]; mx = max(mx, s_cnt[r]); }
        if (mx > tp::kResCap) full = true;
        atomicAdd(&g_tp_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            if (atomicExch(&tiles[qi / TC_QT], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_stats[tp::kStFull], 1ull);
        } else {
            for (int r = 0; r < 8; ++r) cnt[qi * 8 + r] = s_cnt[r];
            qc[qi] = make_float2(P, Q);
            mode[qi] = 1;
            atomicAdd(&g_tp_stats[tp::kStBand], (unsigned long long) tot);
            atomicMax(&g_tp_stats[tp::kStBandMax], (unsigned long long) tot);
            atomicAdd(&g_tp_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}

// The listed blocks scored again bit-for-bit as block_scores_tc_kernel scores them: the query in its row of the m16
// tile (qi % 16), each block in its column of the n8 tile (b % 8), the same TF32 splits, three MMAs per step, and relu sum.
__global__ void __launch_bounds__(128) tp_rescore_kernel(const float* __restrict__ pooled,
                                                         const float* __restrict__ q_idx, int64_t max_blocks,
                                                         const int* __restrict__ mode, const int* __restrict__ cnt,
                                                         const int* __restrict__ ids, const int* __restrict__ tiles,
                                                         float* __restrict__ out) {
    __shared__ __align__(16) float sq[IDX_HEADS * IDX_DIM];
    __shared__ int s_cnt[8];
    const int64_t qi = blockIdx.x;
    if (mode[qi] != 1 || tiles[qi / TC_QT] != 0) return;   // nothing listed, or the full kernel takes the tile
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += 128) sq[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    if (t < 8) s_cnt[t] = cnt[qi * 8 + t];
    __syncthreads();
    int ntile = 0;
    for (int r = 0; r < 8; ++r) ntile = max(ntile, s_cnt[r]);
    const int row = (int) (qi % TC_QT);
    const bool mine0 = gid == (row & 7) && row < 8, mine1 = gid == (row & 7) && row >= 8;
    const int* lst = ids + qi * 8 * tp::kResCap;
    for (int j = warp; j < ntile; j += 4) {
        const int bcol = j < s_cnt[gid] ? lst[gid * tp::kResCap + j] : -1;   // this lane's column: gid
        const float* kr = pooled + (int64_t) (bcol >= 0 ? bcol : 0) * IDX_DIM;
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = bcol >= 0 ? kr[k0 + tig] : 0.f, kx1 = bcol >= 0 ? kr[k0 + tig + 4] : 0.f;
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sq + h * IDX_DIM + k0 + tig;
                const float x0 = mine0 ? qa[0] : 0.f, x1 = mine1 ? qa[0] : 0.f;
                const float x2 = mine0 ? qa[4] : 0.f, x3 = mine1 ? qa[4] : 0.f;
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        if (gid == (row & 7)) {                       // row `row`, columns 2 tig and 2 tig + 1
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int c = 2 * tig + jj;
                if (j >= s_cnt[c]) continue;
                const int64_t b = lst[c * tp::kResCap + j];
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = row >= 8 ? (jj ? acc[h][3] : acc[h][2]) : (jj ? acc[h][1] : acc[h][0]);
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// A flagged 16-query tile scored again in full: block_scores_tc_kernel's exact XOR-swizzled 48 KiB 2-CTA/SM body.
__global__ void __launch_bounds__(128, 2) tp_full_kernel(const float* __restrict__ pooled,
                                                         const float* __restrict__ q_idx,
                                                         const int32_t* __restrict__ steps, int64_t nq,
                                                         int64_t max_blocks, int64_t reach,
                                                         const int* __restrict__ tiles, float* __restrict__ out) {
    if (tiles[blockIdx.y] == 0) return;
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS] (XOR-swizzled by row & 7)
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS] (XOR-swizzled by row & 7)
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + (c ^ (r & 7)) * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    (void) lo_nbid;
    for (int64_t x = blockIdx.x; x * TC_NB * TC_ITER < reach; x += gridDim.x) {
        for (int it = 0; it < TC_ITER; ++it) {
            const int64_t b0 = (x * TC_ITER + it) * TC_NB;
            if (b0 >= reach || b0 >= hi_nbid) break;
            __syncthreads();
            for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
                const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
                *reinterpret_cast<float4*>(sK + r * TC_KS + (c ^ (r & 7)) * 4) = v;
            }
            __syncthreads();
            float acc[IDX_HEADS][4];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
            const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
            for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
                const int off0 = (k0 ^ (gid * 4)) + tig;
                const int off1 = ((k0 + 4) ^ (gid * 4)) + tig;
                const float kx0 = kr[off0], kx1 = kr[off1];
                uint32_t bh[2], bl[2];
                bh[0] = tf32_hi(kx0);
                bh[1] = tf32_hi(kx1);
                bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
                bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float* qa = sQ + h * IDX_DIM;
                    const float x0 = qa[gid * TC_QS + off0], x1 = qa[(gid + 8) * TC_QS + off0];
                    const float x2 = qa[gid * TC_QS + off1], x3 = qa[(gid + 8) * TC_QS + off1];
                    uint32_t ah[4], al[4];
                    ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                    al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                    al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                    al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                    al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                    mma_tf32(acc[h], al, bh);
                    mma_tf32(acc[h], ah, bl);
                    mma_tf32(acc[h], ah, bh);
                }
            }
            const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qr = gid + half * 8;
                const int64_t qi = q0 + qr;
                if (qi >= nq) continue;
                const int nbq = s_nbid[qr];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int64_t b = bc + j;
                    if (b >= nbq || b >= max_blocks) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc[h][half * 2 + j];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi * max_blocks + b] = score;
                }
            }
        }
    }
}

// SLENDER_SELECT_TWO_PASS_CHECK: one query against today's row and ids.  Ids: every entry qsa_block_topk wrote.  Scored-
// again blocks (listed, the tail, or every block of a full query): bitwise today's score.  Kept blocks: |S1 - S3| <= eps.
__global__ void __launch_bounds__(256) tp_check_kernel(const float* __restrict__ scores, const int32_t* __restrict__ ids,
                                                       const float* __restrict__ ref, const int32_t* __restrict__ ref_ids,
                                                       const int32_t* __restrict__ steps, int64_t max_blocks,
                                                       int64_t cap, const float2* __restrict__ kn,
                                                       const float2* __restrict__ qc, const int* __restrict__ mode,
                                                       const int* __restrict__ cnt, const int* __restrict__ lists,
                                                       const int* __restrict__ tiles) {
    extern __shared__ uint32_t tp_mark[];
    __shared__ unsigned long long s_acc[6];
    __shared__ unsigned int s_ratio;
    const int t = threadIdx.x;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t < 6) s_acc[t] = 0ull;
    if (t == 0) s_ratio = 0u;
    const int64_t m = n_kv < width ? n_kv : width;
    unsigned long long dif = 0;
    for (int64_t j = t; j < m; j += 256) dif += ids[qi * cap + j] != ref_ids[qi * cap + j];
    const bool sparse = n_kv > width;
    const int md = !sparse ? 0 : tiles[qi / TC_QT] != 0 ? 2 : mode[qi];   // a flagged tile: every block scored again
    const int64_t nb = n_bid + 1, words = (nb + 31) / 32;
    if (sparse) for (int64_t i = t; i < words; i += 256) tp_mark[i] = 0u;
    __syncthreads();
    atomicAdd(&s_acc[0], dif);
    if (sparse && md == 1) {
        for (int r = 0; r < 8; ++r) {
            const int c = cnt[qi * 8 + r];
            for (int j = t; j < c; j += 256) {
                const int b = lists[(qi * 8 + r) * tp::kResCap + j];
                atomicOr(&tp_mark[b >> 5], 1u << (b & 31));
            }
        }
    }
    __syncthreads();
    if (sparse) {
        const float* s1 = scores + qi * max_blocks;
        const float* s3 = ref + qi * max_blocks;
        const float2 pq = md == 1 ? qc[qi] : make_float2(0.f, 0.f);
        unsigned long long again = 0, again_dif = 0, kept = 0, kept_out = 0;
        float ratio = 0.0f;
        for (int64_t b = t; b < nb; b += 256) {
            const bool exact = md == 2 || b == n_bid || ((tp_mark[b >> 5] >> (b & 31)) & 1u);
            if (exact) {
                ++again;
                again_dif += __float_as_uint(s1[b]) != __float_as_uint(s3[b]);
            } else {
                ++kept;
                const float e = __fmaf_ru(pq.x, kn[b].y, __fmaf_ru(pq.y, kn[b].x, tp::kAbs));
                const double d = fabs((double) s1[b] - (double) s3[b]);
                kept_out += !(d <= (double) e);
                const float r = (float) (d / (double) e);
                ratio = fmaxf(ratio, r == r ? r : tp_inf());
            }
        }
        atomicAdd(&s_acc[1], again);
        atomicAdd(&s_acc[2], again_dif);
        atomicAdd(&s_acc[3], kept);
        atomicAdd(&s_acc[4], kept_out);
        atomicMax(&s_ratio, __float_as_uint(ratio));
    }
    __syncthreads();
    if (t == 0) {
        atomicAdd(&g_tp_stats[tp::kChkQueries], 1ull);
        if (s_acc[0]) atomicAdd(&g_tp_stats[tp::kChkIdQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kChkIdEntries], s_acc[0]);
        atomicAdd(&g_tp_stats[tp::kChkRescored], s_acc[1]);
        atomicAdd(&g_tp_stats[tp::kChkRescoredDiff], s_acc[2]);
        atomicAdd(&g_tp_stats[tp::kChkKept], s_acc[3]);
        atomicAdd(&g_tp_stats[tp::kChkKeptOut], s_acc[4]);
        atomicMax(&g_tp_stats[tp::kChkRatioMax], (unsigned long long) s_ratio);
    }
}

// The card runs qsa_block_scores_tc's tensor-core kernel (the reference of the two-pass scores), and the full/band
// kernels configure max SMEM carveout for 2 CTAs/SM.  Same dispatch rule as qsa_block_scores_tc: sm_80+, !SLENDER_QSA_WARP.
bool tp_device_ok() {
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        const char* w = std::getenv("SLENDER_QSA_WARP");
        const int cc = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 7 : slender::cc_major_of(major);
        const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
        good = good && cc >= 8 &&
               cudaFuncSetAttribute(block_scores_tc_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess &&
               cudaFuncSetAttribute(tp_full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        if (good) {
            (void) cudaFuncSetAttribute(block_scores_tc_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(tp_full_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(tp_band_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(tp_band_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        cudaGetLastError();
        ok[dev] = good ? 1 : 2;
    }
    return ok[dev] == 1;
}

bool tp_f16_p1_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_IDX_FP16_P1");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}
}  // namespace

bool qsa_two_pass_on() {
    static two_pass::RequestStatus status(std::getenv("SLENDER_SELECT_TWO_PASS"));
    if (!status.enabled()) return false;
    if (!tp_device_ok()) return status.on("this CUDA card or with SLENDER_QSA_WARP");
    return true;
}
bool qsa_two_pass_check_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_SELECT_TWO_PASS_CHECK");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
int64_t qsa_two_pass_min_blocks() {
    static const int64_t v = [] {
        const char* e = std::getenv("SLENDER_SELECT_TWO_PASS_MIN");
        const long long x = e ? std::atoll(e) : (long long) two_pass::kMinBlocksDefault;
        return (int64_t) (x < 0 ? 0 : x);
    }();
    return v;
}
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }

bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream) {
    if (!qsa_two_pass_on() || !tp_device_ok() || n_blocks > max_blocks || nq_cap <= 0 || nq_cap > 4096) return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    if (n_blocks <= 0) return true;
    float2* kn = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + L.kn);
    tp_keys_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass keys: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (!qsa_two_pass_on() || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        nq > nq_cap || nq_cap > 4096 || !tp_device_ok())
        return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const float2* kn = reinterpret_cast<const float2*>(base + L.kn);
    float2* qc = reinterpret_cast<float2*>(base + L.qc);
    int* mode = reinterpret_cast<int*>(base + L.mode);
    int* cnt = reinterpret_cast<int*>(base + L.cnt);
    int* ids = reinterpret_cast<int*>(base + L.ids);
    int* tiles = reinterpret_cast<int*>(base + L.tiles);
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    static const bool log_tp = [] {
        const char* v = std::getenv("SLENDER_SELECT_TWO_PASS");
        return (v != nullptr && v[0] == '1' && v[1] == '\0') || qsa_two_pass_check_on();
    }();
    const bool use_f16_p1 = tp_f16_p1_enabled();
    static std::atomic<bool> said{false};
    if (log_tp && !said.exchange(true))
        std::fprintf(stderr, "qsa select: two-pass scores on: calls whose last query has %lld+ "
                             "blocks score every block in %s and again in 3xTF32 where the bound reaches the "
                             "cut-off (the same cells as the 3xTF32 scorer)\n",
                     (long long) qsa_two_pass_min_blocks(),
                     use_f16_p1 ? "power-of-2 scaled FP16 MMA (m16n8k16)" : "single-pass TF32");
    const unsigned qtiles = (unsigned) ((nq + TC_QT - 1) / TC_QT);
    if (use_f16_p1) {
        const unsigned qtiles32 = (unsigned) ((nq + TCF_QT - 1) / TCF_QT);
        const int64_t per = (int64_t) TCF_NB * TCF_ITER;
        tp_score1_f16_kernel<<<dim3(qtiles32, (unsigned) ((reach + per - 1) / per)), 128, 0, st>>>(
            pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
    } else {
        const int64_t per = (int64_t) TC_NB * TP1_ITER;
        tp_score1_kernel<<<dim3(qtiles, (unsigned) ((reach + per - 1) / per)), 128, 0, st>>>(
            pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
    }
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    if (use_f16_p1) {
        tp_band_kernel<true><<<(unsigned) nq, TPB_T, (size_t) two_pass::kCandCap * 8, st>>>(
            scores, q_idx, steps, max_blocks, kn, qc, mode, cnt, ids, tiles);
    } else {
        tp_band_kernel<false><<<(unsigned) nq, TPB_T, (size_t) two_pass::kCandCap * 8, st>>>(
            scores, q_idx, steps, max_blocks, kn, qc, mode, cnt, ids, tiles);
    }
    tp_rescore_kernel<<<(unsigned) nq, 128, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    const int64_t ranges = (reach + (int64_t) TC_NB * TC_ITER - 1) / ((int64_t) TC_NB * TC_ITER);
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    tp_full_kernel<<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(pooled, q_idx, steps, nq,
                                                                                             max_blocks, reach, tiles,
                                                                                             scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream) {
    if (nq <= 0 || scratch == nullptr) return;
    const size_t mark = (size_t) ((max_blocks + 31) / 32) * 4;
    if (mark > 48 * 1024) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "qsa two-pass check: %lld blocks are too many to check\n", (long long) max_blocks);
        return;
    }
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    const uint8_t* base = static_cast<const uint8_t*>(scratch);
    tp_check_kernel<<<(unsigned) nq, 256, mark, (cudaStream_t) stream>>>(
        scores, ids, ref_scores, ref_ids, steps, max_blocks, cap, reinterpret_cast<const float2*>(base + L.kn),
        reinterpret_cast<const float2*>(base + L.qc), reinterpret_cast<const int*>(base + L.mode),
        reinterpret_cast<const int*>(base + L.cnt), reinterpret_cast<const int*>(base + L.ids),
        reinterpret_cast<const int*>(base + L.tiles));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass check: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_tp_stats) != cudaSuccess) { cudaGetLastError(); return false; }
    const size_t bytes = sizeof(unsigned long long) * two_pass::kStatCount;
    if (cudaMemcpyAsync(out, p, bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        (reset && cudaMemsetAsync(p, 0, bytes, st) != cudaSuccess) || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

// ========================================================================================================
// PILLAR 09: Fused L2-Resident 1-Pass QSA Prefill Selection (0-ULP Exact IEEE FP32 sel_ids)
//          + 0-ULP IEEE FP32 Bit-Plane Split Decode Indexer (idx_hi16 BF16 + idx_lo16, Cluster sm_90+)
// ========================================================================================================
namespace {

constexpr int P9_QT = 32;                    // queries per Pass-1 CTA (2 x m16 per warp)
constexpr int P9_NB = 32;                    // key blocks per double-buffered cp.async tile
constexpr int P9_CAND_CAP = 1152;            // max surviving blocks (hi >= T_lo) in SMEM fast path
constexpr uint64_t P9_L2_S1_BYTES = 20ull << 20;  // 20 MiB L2-resident S1 sub-window cap (512 x 8256 x 4 = 16.9 MiB fits 1 window in 32 MiB L2!)
constexpr float P9_G_MMA_F = 0x1p-15f;       // conservative MMA + 4-head sum allowance (>8x margin over 8x m16n8k16)
constexpr float P9_G_FP32_F = 0x1p-20f;      // exact IEEE FP32 warp tree dot + 4-head sum rounding bound
constexpr float P9_SLACK_F = 1.0f + 0x1p-10f;
constexpr float P9_BP_COEFF_F = 0x1.007p-7f; // > (2^-7 + 2^-18) * (1 + 2^-10) rounded up in FP32

struct P9KeyLayout {
    uint64_t k_f16 = 0;     // uint32_t [n_blocks][64] (128 packed halfs, 256 B/block)
    uint64_t k_scale = 0;   // float    [n_blocks]
    uint64_t k_norm = 0;    // float2   [n_blocks] = {||k||_2, ||k - s_k * k_f16||_2}
    uint64_t total = 0;
};

inline P9KeyLayout p9_key_layout(int64_t n_blocks) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    P9KeyLayout l;
    const uint64_t nb = n_blocks > 0 ? (uint64_t) n_blocks : 0ull;
    uint64_t o = 0;
    l.k_f16 = o;   o += up(nb * 256ull);
    l.k_scale = o; o += up(nb * 4ull);
    l.k_norm = o;  o += up(nb * 8ull);
    l.total = o;
    return l;
}

struct P9BatchLayout {
    uint64_t s1 = 0;        // float  [sub_nb * stride] (<= 16 MiB, L2-resident!)
    uint64_t qc = 0;        // float2 [sub_nb] = {P, Q}
    uint64_t qbad = 0;      // int    [sub_nb]
    uint64_t total = 0;
};

inline P9BatchLayout p9_batch_layout_sub(int64_t sub_nb, int64_t stride) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    P9BatchLayout l;
    const uint64_t q = sub_nb > 0 ? (uint64_t) sub_nb : 0ull;
    const uint64_t st = stride > 0 ? (uint64_t) stride : 0ull;
    uint64_t o = 0;
    l.s1 = o;   o += up(q * st * 4ull);
    l.qc = o;   o += up(q * 8ull);
    l.qbad = o; o += up(q * 4ull);
    l.total = o;
    return l;
}

// Exact IEEE FP32 block score matching block_scores_kernel bit-for-bit (0-ULP identical arithmetic & reduction order).
template <bool FP16>
__device__ __forceinline__ float p9_exact_fp32_score_warp(const float* __restrict__ pooled, int64_t b,
                                                          const float* __restrict__ sQ, int lane) {
    const float4 k4 = load_pooled_f4<FP16>(pooled, b, lane);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(sQ + h * IDX_DIM + lane * 4);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

__device__ __forceinline__ float p9_exact_fp32_dead_score_warp(const float* __restrict__ dead,
                                                               const float* __restrict__ sQ, int lane) {
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(sQ + h * IDX_DIM + lane * 4);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

// Once-per-layer pre-packing of pooled keys into power-of-2 scaled FP16 + full-rate FP32 round-up norms {||k||_2, ||r_k||_2}.
template <bool FP16>
__global__ void __launch_bounds__(256) qsa_p9_pack_keys_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                               uint32_t* __restrict__ k_f16,
                                                               float* __restrict__ k_scale,
                                                               float2* __restrict__ k_norm) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = load_pooled_f4<FP16>(pooled, b, lane);
    const bool fin = isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
    const bool all_fin = __all_sync(0xffffffffu, fin);
    if (!all_fin) {
        *reinterpret_cast<uint2*>(k_f16 + b * 64 + lane * 2) = make_uint2(0u, 0u);
        if (lane == 0) {
            k_scale[b] = 1.0f;
            k_norm[b] = make_float2(tp_inf(), tp_inf());
        }
        return;
    }
    float sk = 1.0f, ik = 1.0f;
    if constexpr (!FP16) {
        float mk = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, o));
        tp_pow2_scale(mk, sk, ik);
    }
    const uint32_t p0 = pack_f16x2<false>(v.x * ik, v.y * ik);
    const uint32_t p1 = pack_f16x2<false>(v.z * ik, v.w * ik);
    *reinterpret_cast<uint2*>(k_f16 + b * 64 + lane * 2) = make_uint2(p0, p1);

    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
    const float vx[4] = {v.x, v.y, v.z, v.w};
    const float fx[4] = {sk * f0.x, sk * f0.y, sk * f1.x, sk * f1.y};
    float sk2 = 0.0f, sr2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sk2 = __fadd_ru(sk2, __fmul_ru(vx[j], vx[j]));
        // Exact by Sterbenz's lemma for normal FP16 quantization; subnormal residuals <= 2^-126 covered by kAbs.
        const float r = vx[j] - fx[j];
        sr2 = __fadd_ru(sr2, __fmul_ru(r, r));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sk2 = __fadd_ru(sk2, __shfl_xor_sync(0xffffffffu, sk2, o));
        sr2 = __fadd_ru(sr2, __shfl_xor_sync(0xffffffffu, sr2, o));
    }
    if (lane == 0) {
        float nk = __fsqrt_ru(sk2);
        float nr = __fsqrt_ru(sr2);
        if (!(nk <= FLT_MAX)) nk = tp_inf();
        if (!(nr <= FLT_MAX)) nr = tp_inf();
        k_scale[b] = sk;
        k_norm[b] = make_float2(nk, nr);
    }
}

struct SmemP9Score1 {
    uint32_t sK[2][P9_NB][IDX_DIM / 2];          // 16,384 B: double-buffered pre-packed FP16 keys, XOR-swizzled
    union {
        float sRed[2][P9_QT][P9_NB + 8];         // 10,240 B: 2-stage head ReLU reduction (stride 40, 0-way STS.64)
        float qnorm[IDX_HEADS][P9_QT][3];        //  1,536 B: prologue per-head norms {||q||, ||q_hat||, ||r_q||}
    } u;
    float sScaleK[2][P9_NB];                     //    256 B
    int sNbid[P9_QT];                            //    128 B
    uint8_t sFall[P9_QT];                        //     32 B
};
static_assert(sizeof(SmemP9Score1) <= 28672, "SmemP9Score1 <= 28 KiB for 3 CTAs/SM on sm_120");

// Pass 1 (2D-parallel, 100% SM saturation, double-buffered cp.async.cg on pre-packed K_pack, L2-resident S1):
// Eliminates redundant FP32->FP16 key conversion in the inner loop and computes (P_q, Q_q) once on blockIdx.y == 0.
__global__ void __launch_bounds__(128, 3)
qsa_p9_score1_f16_packed_kernel(const uint32_t* __restrict__ k_f16, const float* __restrict__ k_scale,
                                const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t nq,
                                int64_t stride, int64_t reach, int iter_per_cta, float* __restrict__ s1_out,
                                float2* __restrict__ qc_out, int* __restrict__ qbad_out) {
#if !SLENDER_SEL_SM80
    (void) k_f16; (void) k_scale; (void) q_idx; (void) steps; (void) nq; (void) stride; (void) reach;
    (void) iter_per_cta; (void) s1_out; (void) qc_out; (void) qbad_out;
    __trap();
#else
    __shared__ __align__(16) SmemP9Score1 M;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * P9_QT;
    const int64_t b_first = (int64_t) blockIdx.y * (int64_t) iter_per_cta * P9_NB;
    const bool compute_qc = (blockIdx.y == 0);

    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    const int my_nkv = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNKv] : 0;
    const int my_w = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepWidth] : 0;
    const int sparse_nbid = (my_nkv > my_w) ? my_nbid : 0;
    int hi_nbid = sparse_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (!compute_qc && (b_first >= reach || b_first >= hi_nbid)) return;
    if (t < P9_QT) {
        M.sNbid[t] = sparse_nbid;
        M.sFall[t] = 0;
    }
    __syncthreads();

    const int64_t b_lim = (int64_t) hi_nbid < reach ? (int64_t) hi_nbid : reach;
    if (b_lim <= 0) {
        if (compute_qc && t < P9_QT && q0 + t < nq) {
            qc_out[q0 + t] = make_float2(0.0f, 0.0f);
            qbad_out[q0 + t] = 0;
        }
        return;
    }

    float scale_q[2][2];
    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int r_a = m * 16 + gid;
        const int r_b = m * 16 + gid + 8;
        const int64_t row_a = q0 + r_a, row_b = q0 + r_b;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        float ma = 0.0f, mb = 0.0f;
        int fin_a = 1, fin_b = 1;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (ra) {
                const float2 va0 = qa2[8 * s + tig], va1 = qa2[8 * s + 4 + tig];
                if (compute_qc)
                    fin_a &= (int) (isfinite(va0.x) && isfinite(va0.y) && isfinite(va1.x) && isfinite(va1.y));
                ma = fmaxf(ma, fmaxf(fmaxf(fabsf(va0.x), fabsf(va0.y)), fmaxf(fabsf(va1.x), fabsf(va1.y))));
            }
            if (rb) {
                const float2 vb0 = qb2[8 * s + tig], vb1 = qb2[8 * s + 4 + tig];
                if (compute_qc)
                    fin_b &= (int) (isfinite(vb0.x) && isfinite(vb0.y) && isfinite(vb1.x) && isfinite(vb1.y));
                mb = fmaxf(mb, fmaxf(fmaxf(fabsf(vb0.x), fabsf(vb0.y)), fmaxf(fabsf(vb1.x), fabsf(vb1.y))));
            }
        }
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
        if (compute_qc) {
            fin_a &= __shfl_xor_sync(0xffffffffu, fin_a, 2);
            fin_a &= __shfl_xor_sync(0xffffffffu, fin_a, 1);
            fin_b &= __shfl_xor_sync(0xffffffffu, fin_b, 2);
            fin_b &= __shfl_xor_sync(0xffffffffu, fin_b, 1);
        }
        float ia = 1.0f, ib = 1.0f;
        tp_pow2_scale(fin_a ? ma : 0.0f, scale_q[m][0], ia);
        tp_pow2_scale(fin_b ? mb : 0.0f, scale_q[m][1], ib);
        const float sa = scale_q[m][0], sb = scale_q[m][1];
        float qa_n2 = 0.0f, qa_h2 = 0.0f, qa_r2 = 0.0f;
        float qb_n2 = 0.0f, qb_h2 = 0.0f, qb_r2 = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = (ra && fin_a) ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = (rb && fin_b) ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = (ra && fin_a) ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = (rb && fin_b) ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const uint32_t pa0 = pack_f16x2<false>(va0.x * ia, va0.y * ia);
            const uint32_t pb0 = pack_f16x2<false>(vb0.x * ib, vb0.y * ib);
            const uint32_t pa1 = pack_f16x2<false>(va1.x * ia, va1.y * ia);
            const uint32_t pb1 = pack_f16x2<false>(vb1.x * ib, vb1.y * ib);
            aq[m][s][0] = pa0;
            aq[m][s][1] = pb0;
            aq[m][s][2] = pa1;
            aq[m][s][3] = pb1;
            if (compute_qc) {
                auto acc_f = [](const float2 v, uint32_t pk, float sc, float& n2, float& h2, float& r2) {
                    const float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&pk));
                    const float h0 = sc * fh.x, h1 = sc * fh.y;
                    const float r0 = v.x - h0, r1 = v.y - h1;
                    n2 = __fadd_ru(n2, __fadd_ru(__fmul_ru(v.x, v.x), __fmul_ru(v.y, v.y)));
                    h2 = __fadd_ru(h2, __fadd_ru(__fmul_ru(h0, h0), __fmul_ru(h1, h1)));
                    r2 = __fadd_ru(r2, __fadd_ru(__fmul_ru(r0, r0), __fmul_ru(r1, r1)));
                };
                if (ra && fin_a) {
                    acc_f(va0, pa0, sa, qa_n2, qa_h2, qa_r2);
                    acc_f(va1, pa1, sa, qa_n2, qa_h2, qa_r2);
                }
                if (rb && fin_b) {
                    acc_f(vb0, pb0, sb, qb_n2, qb_h2, qb_r2);
                    acc_f(vb1, pb1, sb, qb_n2, qb_h2, qb_r2);
                }
            }
        }
        if (compute_qc) {
            auto red4 = [](float x) -> float {
                x = __fadd_ru(x, __shfl_xor_sync(0xffffffffu, x, 2));
                x = __fadd_ru(x, __shfl_xor_sync(0xffffffffu, x, 1));
                return x;
            };
            qa_n2 = red4(qa_n2); qa_h2 = red4(qa_h2); qa_r2 = red4(qa_r2);
            qb_n2 = red4(qb_n2); qb_h2 = red4(qb_h2); qb_r2 = red4(qb_r2);
            if (tig == 0) {
                M.u.qnorm[h][r_a][0] = __fsqrt_ru(qa_n2);
                M.u.qnorm[h][r_a][1] = __fsqrt_ru(qa_h2);
                M.u.qnorm[h][r_a][2] = __fsqrt_ru(qa_r2);
                M.u.qnorm[h][r_b][0] = __fsqrt_ru(qb_n2);
                M.u.qnorm[h][r_b][1] = __fsqrt_ru(qb_h2);
                M.u.qnorm[h][r_b][2] = __fsqrt_ru(qb_r2);
                if (ra && !fin_a) M.sFall[r_a] = 1;
                if (rb && !fin_b) M.sFall[r_b] = 1;
            }
        }
    }
    if (compute_qc) {
        __syncthreads();
        if (t < P9_QT && q0 + t < nq) {
            float n_q = 0.0f, a_q = 0.0f, c_q = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                n_q = __fadd_ru(n_q, M.u.qnorm[hh][t][0]);
                a_q = __fadd_ru(a_q, M.u.qnorm[hh][t][1]);
                c_q = __fadd_ru(c_q, M.u.qnorm[hh][t][2]);
            }
            const float Pf = __fmul_ru(__fmul_ru(a_q, 1.0f + P9_G_MMA_F), P9_SLACK_F);
            const float Qf = __fmul_ru(__fadd_ru(__fadd_ru(c_q, __fmul_ru(P9_G_MMA_F, a_q)),
                                                 __fmul_ru(P9_G_FP32_F, n_q)),
                                       P9_SLACK_F);
            const int bad = (M.sFall[t] != 0 || !(Pf <= tp::kMaxEps && Qf <= tp::kMaxEps)) ? 1 : 0;
            qc_out[q0 + t] = make_float2(Pf, Qf);
            qbad_out[q0 + t] = bad;
        }
        __syncthreads();
    }
    if (b_first >= b_lim) return;

    const int64_t b_end = b_first + (int64_t) iter_per_cta * P9_NB;
    const int n_tiles = (int) ((((b_end < b_lim ? b_end : b_lim) - b_first) + P9_NB - 1) / P9_NB);
    if (n_tiles <= 0) return;

    auto issue_tile = [&](int stage, int64_t b0) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 128 + t;
            const int r = idx >> 4;
            const int c16 = idx & 15;
            const int c_swz = (c16 ^ (r & 7)) * 4;
            const uint32_t smem_ptr = (uint32_t) __cvta_generic_to_shared(&M.sK[stage][r][c_swz]);
            const bool valid = (b0 + r < b_lim);
            const void* gptr = k_f16 + (valid ? (b0 + r) : 0) * 64 + c16 * 4;
            const int z = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_ptr), "l"(gptr), "r"(z) : "memory");
        }
        if (t < P9_NB) M.sScaleK[stage][t] = (b0 + t < b_lim) ? k_scale[b0 + t] : 0.0f;
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    issue_tile(0, b_first);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (int it = 0; it < n_tiles; ++it) {
        const int64_t b0 = b_first + (int64_t) it * P9_NB;
        const int cur = it & 1, nxt = cur ^ 1;
        if (it + 1 < n_tiles) issue_tile(nxt, b0 + P9_NB);

        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.0f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int c0 = (((2 * s) ^ gid) << 2) + tig;
            const int c1 = (((2 * s + 1) ^ gid) << 2) + tig;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = &M.sK[cur][n * 8 + gid][0];
                const uint32_t k0 = kr[c0], k1 = kr[c1];
                mma_f16_k16<false>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<false>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }

        if (h < 2) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = n * 8 + 2 * tig;
                const float sk0 = M.sScaleK[cur][c], sk1 = M.sScaleK[cur][c + 1];
                const float d00 = (acc0[n][0] * scale_q[0][0]) * sk0;
                const float d01 = (acc0[n][1] * scale_q[0][0]) * sk1;
                const float d02 = (acc0[n][2] * scale_q[0][1]) * sk0;
                const float d03 = (acc0[n][3] * scale_q[0][1]) * sk1;
                const float d10 = (acc1[n][0] * scale_q[1][0]) * sk0;
                const float d11 = (acc1[n][1] * scale_q[1][0]) * sk1;
                const float d12 = (acc1[n][2] * scale_q[1][1]) * sk0;
                const float d13 = (acc1[n][3] * scale_q[1][1]) * sk1;
                *reinterpret_cast<float2*>(&M.u.sRed[h][gid][c]) =
                    make_float2(d00 > 0.0f ? d00 : 0.0f, d01 > 0.0f ? d01 : 0.0f);
                *reinterpret_cast<float2*>(&M.u.sRed[h][gid + 8][c]) =
                    make_float2(d02 > 0.0f ? d02 : 0.0f, d03 > 0.0f ? d03 : 0.0f);
                *reinterpret_cast<float2*>(&M.u.sRed[h][16 + gid][c]) =
                    make_float2(d10 > 0.0f ? d10 : 0.0f, d11 > 0.0f ? d11 : 0.0f);
                *reinterpret_cast<float2*>(&M.u.sRed[h][16 + gid + 8][c]) =
                    make_float2(d12 > 0.0f ? d12 : 0.0f, d13 > 0.0f ? d13 : 0.0f);
            }
        }
        __syncthreads();
        if (h >= 2) {
            const int hh = h - 2;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = n * 8 + 2 * tig;
                const float sk0 = M.sScaleK[cur][c], sk1 = M.sScaleK[cur][c + 1];
                const float d00 = (acc0[n][0] * scale_q[0][0]) * sk0;
                const float d01 = (acc0[n][1] * scale_q[0][0]) * sk1;
                const float d02 = (acc0[n][2] * scale_q[0][1]) * sk0;
                const float d03 = (acc0[n][3] * scale_q[0][1]) * sk1;
                const float d10 = (acc1[n][0] * scale_q[1][0]) * sk0;
                const float d11 = (acc1[n][1] * scale_q[1][0]) * sk1;
                const float d12 = (acc1[n][2] * scale_q[1][1]) * sk0;
                const float d13 = (acc1[n][3] * scale_q[1][1]) * sk1;
                float2 p0 = *reinterpret_cast<float2*>(&M.u.sRed[hh][gid][c]);
                float2 p1 = *reinterpret_cast<float2*>(&M.u.sRed[hh][gid + 8][c]);
                float2 p2 = *reinterpret_cast<float2*>(&M.u.sRed[hh][16 + gid][c]);
                float2 p3 = *reinterpret_cast<float2*>(&M.u.sRed[hh][16 + gid + 8][c]);
                p0.x += (d00 > 0.0f ? d00 : 0.0f); p0.y += (d01 > 0.0f ? d01 : 0.0f);
                p1.x += (d02 > 0.0f ? d02 : 0.0f); p1.y += (d03 > 0.0f ? d03 : 0.0f);
                p2.x += (d10 > 0.0f ? d10 : 0.0f); p2.y += (d11 > 0.0f ? d11 : 0.0f);
                p3.x += (d12 > 0.0f ? d12 : 0.0f); p3.y += (d13 > 0.0f ? d13 : 0.0f);
                *reinterpret_cast<float2*>(&M.u.sRed[hh][gid][c]) = p0;
                *reinterpret_cast<float2*>(&M.u.sRed[hh][gid + 8][c]) = p1;
                *reinterpret_cast<float2*>(&M.u.sRed[hh][16 + gid][c]) = p2;
                *reinterpret_cast<float2*>(&M.u.sRed[hh][16 + gid + 8][c]) = p3;
            }
        }
        __syncthreads();

        // Coalesced 128-bit (float4) stores into L2-resident S1 buffer on full tiles, scalar on ragged tail.
        for (int e = t; e < (P9_QT * P9_NB) / 4; e += 128) {
            const int r = e >> 3;          // 0..31 (query row)
            const int c4 = (e & 7) << 2;   // 0,4,8,...,28 (4 contiguous blocks)
            const int64_t qi = q0 + r, b = b0 + c4;
            const int nbid_r = M.sNbid[r];
            if (qi >= nq || b >= nbid_r || b >= b_lim) continue;
            const float v0 = M.u.sRed[0][r][c4 + 0] + M.u.sRed[1][r][c4 + 0];
            const float v1 = M.u.sRed[0][r][c4 + 1] + M.u.sRed[1][r][c4 + 1];
            const float v2 = M.u.sRed[0][r][c4 + 2] + M.u.sRed[1][r][c4 + 2];
            const float v3 = M.u.sRed[0][r][c4 + 3] + M.u.sRed[1][r][c4 + 3];
            float* dst = s1_out + qi * stride + b;
            if (b + 4 <= nbid_r && b + 4 <= b_lim) {
                *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
            } else {
                dst[0] = v0;
                if (b + 1 < nbid_r && b + 1 < b_lim) dst[1] = v1;
                if (b + 2 < nbid_r && b + 2 < b_lim) dst[2] = v2;
                if (b + 3 < nbid_r && b + 3 < b_lim) dst[3] = v3;
            }
        }
        if (it + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
#endif
}

struct SmemP9Emit {
    RpartStorage rp;                          // ~4.2 KiB
    uint64_t sel[RPART_KMAX];                 //  4.1 KiB
    int32_t cert_in[RPART_KMAX];              //  2.0 KiB
    union {
        uint64_t cand[RPART_CAND];            //  8.2 KiB (Phase A streaming lo select)
        struct {
            int32_t blk[P9_CAND_CAP];         //  4.6 KiB
            uint32_t lo_k[P9_CAND_CAP];       //  4.6 KiB
            uint32_t hi_k[P9_CAND_CAP];       //  4.6 KiB
        } sc;                                 // 13.8 KiB (Phase B survivors hi >= T_lo)
        struct {
            float sQ[IDX_HEADS * IDX_DIM];    //  2.0 KiB
            int32_t border_blk[P9_CAND_CAP];  //  4.6 KiB
            uint64_t border_key[P9_CAND_CAP]; //  9.2 KiB
        } res;                                // 15.8 KiB (Phase D exact FP32 rescore)
        struct {
            float sQ[IDX_HEADS * IDX_DIM];    //  2.0 KiB
            uint64_t chunk[512];              //  4.1 KiB
        } fb;
        uint32_t bits[RPART_WIN_WORDS];       //  2.0 KiB (Phase F ascending bitmap emit)
    } u;
    uint64_t wmin[8];
    int misc[8];
    float s_tail_score;
};

__device__ void p9_combine_and_emit(SmemP9Emit& m, int n_cert_in, int K_have, int rem_width, int n_bid, int w_tail,
                                    float tail_score, int width, int32_t* __restrict__ out) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    auto min_sel = [&](int K_n, uint64_t skip_key) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += RPART_T) {
            const uint64_t v = m.sel[i];
            if (v != skip_key && v < mn) mn = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    const int K_rem = (rem_width + R - 1) / R;
    const uint64_t min0 = K_have > 0 ? min_sel(K_have, 0ull) : 0ull;
    int cutoff_blk = K_have > 0 ? rpart_id(min0) : -1;
    int cutoff_cells = rem_width - (K_rem - 1) * R;
    int tail_emit = 0;
    uint64_t drop_key = 0ull;
    bool filter_gt_tail = false;
    uint64_t tail_key = 0ull;

    if (w_tail > 0) {
        tail_key = rpart_key(tail_score, n_bid);
        int my_gt = 0;
        for (int i = tid; i < K_have; i += RPART_T) my_gt += (int) (m.sel[i] > tail_key);
        int tail_better = 0;
        (void) rpart_excl_scan(my_gt, m.rp.scan_w, tail_better);
        if (tail_better * R < rem_width) {
            const int rem = rem_width - tail_better * R;
            if (rem <= w_tail) {
                filter_gt_tail = true;
                cutoff_blk = -1;
                cutoff_cells = R;
                tail_emit = rem;
            } else {
                tail_emit = w_tail;
                const int from_c = rem_width - w_tail;
                const int K_c = (from_c + R - 1) / R;
                if (K_c == K_have) {
                    cutoff_blk = K_have > 0 ? rpart_id(min0) : -1;
                    cutoff_cells = from_c - (K_c - 1) * R;
                } else {
                    drop_key = min0;
                    const uint64_t min1 = min_sel(K_have, min0);
                    cutoff_blk = rpart_id(min1);
                    cutoff_cells = from_c - (K_c - 1) * R;
                }
            }
        }
    }

    int run_base = 0;
    for (int wb0 = 0; wb0 < n_bid; wb0 += RPART_WIN_BLOCKS) {
        const int wlim = (n_bid - wb0) < RPART_WIN_BLOCKS ? (n_bid - wb0) : RPART_WIN_BLOCKS;
        const int words = (wlim + 31) / 32;
        for (int i = tid; i < words; i += RPART_T) m.u.bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n_cert_in; i += RPART_T) {
            const int b = m.cert_in[i] - wb0;
            if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
        }
        for (int i = tid; i < K_have; i += RPART_T) {
            const uint64_t k = m.sel[i];
            if (k == drop_key) continue;
            if (filter_gt_tail && !(k > tail_key)) continue;
            const int b = rpart_id(k) - wb0;
            if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        const int per = (words + RPART_T - 1) / RPART_T;
        const int w0 = tid * per;
        const int w1 = (w0 + per < words) ? (w0 + per) : words;
        int c = 0;
        for (int w = w0; w < w1; ++w) c += __popc(m.u.bits[w]);
        int win_total = 0;
        int run = run_base + rpart_excl_scan(c, m.rp.scan_w, win_total);
        for (int w = w0; w < w1; ++w) {
            uint32_t bm = m.u.bits[w];
            while (bm != 0u) {
                const int bit = __ffs((int) bm) - 1;
                bm &= bm - 1u;
                const int b = wb0 + w * 32 + bit;
                int at = run * R;
                if (cutoff_blk >= 0 && b > cutoff_blk) at -= (R - cutoff_cells);
                const int nc = (b == cutoff_blk) ? cutoff_cells : R;
                for (int k = 0; k < nc; ++k) out[at + k] = b * R + k;
                ++run;
            }
        }
        run_base += win_total;
        if (wb0 + RPART_WIN_BLOCKS < n_bid) __syncthreads();
    }
    if (tail_emit > 0) {
        const int head = width - tail_emit;
        for (int k = tid; k < tail_emit; k += RPART_T) out[head + k] = n_bid * R + k;
    }
}

// Pass 2 (Fused single kernel replacing tp_band + tp_rescore + tp_full + tail + 2nd topk):
// Uses 1-pass rpart_select_fast (ZERO 4-pass radix selects!) on hot L2 S1, rescores ONLY ~15-30 borderline blocks
// in exact IEEE FP32, and emits 0-ULP bit-identical sorted cell IDs directly from SMEM.
template <bool FP16>
__global__ void __launch_bounds__(RPART_T, 3)
qsa_p9_fused_select_rescore_emit_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                                        const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                        const float2* __restrict__ k_norm, const float* __restrict__ s1_buf,
                                        const float2* __restrict__ qc, const int* __restrict__ qbad, int64_t stride,
                                        int64_t cap, int32_t* __restrict__ ids) {
    __shared__ SmemP9Emit m;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += RPART_T) out[j] = j;
        return;
    }
    const int w_tail = n_kv - n_bid * R;
    const int K_full = (width + R - 1) / R;
    const int K_min = (width - w_tail + R - 1) / R;
    const float* sc = s1_buf + qi * stride;
    const float2 pq = qc[qi];
    const float P = pq.x, Q = pq.y;

    auto min_sel = [&](int K_n) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += RPART_T) {
            const uint64_t v = m.sel[i];
            if (v < mn) mn = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    if (tid == 0) { m.misc[0] = qbad[qi]; m.misc[1] = 0; }
    __syncthreads();

    bool any_bad = (m.misc[0] != 0);
    // Keep Partition-0 hi_k/lo_k in registers when n_bid <= RPART_PART (eliminates Phase B global/L2 re-read at <= 8K!).
    uint32_t p0_lo[RPART_ITEMS], p0_hi[RPART_ITEMS];
    if (!any_bad) {
        // Phase A: fast 1-pass streaming rpart_select_fast on lo = S1 - eps (same speed as block_topk_radix_part!).
        {
            const int p0 = n_bid < RPART_PART ? n_bid : RPART_PART;
            uint64_t keys[RPART_ITEMS];
#pragma unroll
            for (int j = 0; j < RPART_ITEMS; ++j) {
                const int i = j * RPART_T + tid;
                if (i < p0) {
                    const float s1 = __ldg(sc + i);
                    const float2 kn = __ldg(k_norm + i);
                    const float e = __fmaf_ru(P, kn.y, __fmaf_ru(Q, kn.x, tp::kAbs));
                    if (!(e <= tp::kMaxEps) || !(fabsf(s1) <= FLT_MAX)) {
                        any_bad = true;
                        keys[j] = 0ull;
                        p0_lo[j] = 0u;
                        p0_hi[j] = 0u;
                    } else {
                        const uint32_t lk = order_key(__fsub_rd(s1, e));
                        keys[j] = ((uint64_t) lk << 32) | (uint32_t) (0xffffffffu - (uint32_t) i);
                        if (n_bid <= RPART_PART) {
                            p0_lo[j] = lk;
                            p0_hi[j] = order_key(__fadd_ru(s1, e));
                        }
                    }
                } else {
                    keys[j] = 0ull;
                    p0_lo[j] = 0u;
                    p0_hi[j] = 0u;
                }
            }
            if (__any_sync(0xffffffffu, any_bad) && lane == 0) atomicOr(&m.misc[0], 1);
            __syncthreads();
            if (m.misc[0] == 0) {
                rpart_select_fast(keys, p0, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
                __syncthreads();
            }
        }
        if (m.misc[0] == 0 && n_bid > RPART_PART) {
            uint64_t kth_min = min_sel(K_full);
            int cand_cnt = 0;
            auto flush_cand = [&]() {
                if (cand_cnt == 0) return;
                const int total_m = K_full + cand_cnt;
                uint64_t mkeys[7];
#pragma unroll
                for (int j = 0; j < 7; ++j) {
                    const int idx = j * RPART_T + tid;
                    if (idx < K_full) mkeys[j] = m.sel[idx];
                    else if (idx < total_m) mkeys[j] = m.u.cand[idx - K_full];
                    else mkeys[j] = 0ull;
                }
                __syncthreads();
                rpart_select_fast(mkeys, total_m, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
                __syncthreads();
                kth_min = min_sel(K_full);
                cand_cnt = 0;
            };
            for (int base_b = RPART_PART; base_b < n_bid; base_b += RPART_PART) {
                const int pcnt = (n_bid - base_b) < RPART_PART ? (n_bid - base_b) : RPART_PART;
                uint64_t keys[RPART_ITEMS];
                uint32_t surv_mask = 0u;
#pragma unroll
                for (int j = 0; j < RPART_ITEMS; ++j) {
                    const int i = j * RPART_T + tid;
                    if (i < pcnt) {
                        const int b = base_b + i;
                        const float s1 = __ldg(sc + b);
                        const float2 kn = __ldg(k_norm + b);
                        const float e = __fmaf_ru(P, kn.y, __fmaf_ru(Q, kn.x, tp::kAbs));
                        if (!(e <= tp::kMaxEps) || !(fabsf(s1) <= FLT_MAX)) {
                            any_bad = true;
                            keys[j] = 0ull;
                        } else {
                            const uint64_t k = rpart_key(__fsub_rd(s1, e), b);
                            keys[j] = k;
                            if (k > kth_min) surv_mask |= (1u << j);
                        }
                    } else {
                        keys[j] = 0ull;
                    }
                }
                if (__any_sync(0xffffffffu, any_bad) && lane == 0) atomicOr(&m.misc[0], 1);
                __syncthreads();
                if (m.misc[0] != 0) break;
                int n_surv = 0;
                const int pos = rpart_excl_scan(__popc(surv_mask), m.rp.scan_w, n_surv);
                if (n_surv == 0) continue;
                if (n_surv <= RPART_CAND) {
                    if (cand_cnt + n_surv > RPART_CAND) flush_cand();
                    int wp = cand_cnt + pos;
#pragma unroll
                    for (int j = 0; j < RPART_ITEMS; ++j)
                        if (surv_mask & (1u << j)) m.u.cand[wp++] = keys[j];
                    cand_cnt += n_surv;
                    __syncthreads();
                    if (cand_cnt >= RPART_KMAX) flush_cand();
                } else {
                    flush_cand();
                    rpart_select_fast(keys, pcnt, K_full, m.rp, [&](int r, uint64_t k) { m.u.cand[r] = k; });
                    cand_cnt = K_full;
                    __syncthreads();
                    flush_cand();
                }
            }
            if (m.misc[0] == 0) flush_cand();
        }
    }

    int n_cand = 0;
    uint32_t T_lo_key = 0u;
    if (m.misc[0] == 0) {
        T_lo_key = (uint32_t) (min_sel(K_full) >> 32);
        if (n_bid <= RPART_PART) {
            // Fast path (<= 8K ctx): reuse Partition-0 hi/lo right from registers — ZERO second L2 scan!
            uint32_t kmask = 0u;
#pragma unroll
            for (int j = 0; j < RPART_ITEMS; ++j) {
                const int b = j * RPART_T + tid;
                if (b < n_bid && p0_hi[j] >= T_lo_key) kmask |= (1u << j);
            }
            int add = 0;
            int wp = rpart_excl_scan(__popc(kmask), m.rp.scan_w, add);
            if (add > P9_CAND_CAP) {
                if (tid == 0) m.misc[0] = 1;
            } else {
#pragma unroll
                for (int j = 0; j < RPART_ITEMS; ++j) {
                    if (kmask & (1u << j)) {
                        m.u.sc.blk[wp] = j * RPART_T + tid;
                        m.u.sc.lo_k[wp] = p0_lo[j];
                        m.u.sc.hi_k[wp] = p0_hi[j];
                        ++wp;
                    }
                }
                n_cand = add;
            }
            __syncthreads();
        } else {
            // Vectorized 8-items/thread Phase B (2048 blocks per barrier -> 8x fewer barriers than 256/barrier!).
            for (int b0 = 0; b0 < n_bid; b0 += RPART_PART) {
                const int pcnt = (n_bid - b0) < RPART_PART ? (n_bid - b0) : RPART_PART;
                uint32_t kmask = 0u;
                uint32_t lk_loc[RPART_ITEMS], hk_loc[RPART_ITEMS];
#pragma unroll
                for (int j = 0; j < RPART_ITEMS; ++j) {
                    const int i = j * RPART_T + tid;
                    if (i < pcnt) {
                        const int b = b0 + i;
                        const float s1 = __ldg(sc + b);
                        const float2 kn = __ldg(k_norm + b);
                        const float e = __fmaf_ru(P, kn.y, __fmaf_ru(Q, kn.x, tp::kAbs));
                        const uint32_t hk = order_key(__fadd_ru(s1, e));
                        if (hk >= T_lo_key) {
                            kmask |= (1u << j);
                            lk_loc[j] = order_key(__fsub_rd(s1, e));
                            hk_loc[j] = hk;
                        }
                    }
                }
                int add = 0;
                const int pos = rpart_excl_scan(__popc(kmask), m.rp.scan_w, add);
                if (n_cand + add > P9_CAND_CAP) {
                    if (tid == 0) m.misc[0] = 1;
                    __syncthreads();
                    break;
                }
                if (kmask != 0u) {
                    int wp = n_cand + pos;
#pragma unroll
                    for (int j = 0; j < RPART_ITEMS; ++j) {
                        if (kmask & (1u << j)) {
                            m.u.sc.blk[wp] = b0 + j * RPART_T + tid;
                            m.u.sc.lo_k[wp] = lk_loc[j];
                            m.u.sc.hi_k[wp] = hk_loc[j];
                            ++wp;
                        }
                    }
                }
                n_cand += add;
            }
            __syncthreads();
        }
    }

    if (m.misc[0] != 0) {
        // Rare exact FP32 fallback (non-finite / >1152 survivors e.g. all-equal synthetic scores).
        const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
        for (int i = tid; i < IDX_HEADS * IDX_DIM; i += RPART_T) m.u.fb.sQ[i] = qsrc[i];
        __syncthreads();
        if (w_tail > 0 && warp == 0) {
            const float ts = p9_exact_fp32_dead_score_warp(dead, m.u.fb.sQ, lane) + 1e9f;
            if (lane == 0) m.s_tail_score = ts;
        }
        __syncthreads();
        const float tail_score = w_tail > 0 ? m.s_tail_score : 0.0f;
        int cur_k = 0;
        for (int b0 = 0; b0 < n_bid; b0 += 512) {
            const int cnt = (n_bid - b0) < 512 ? (n_bid - b0) : 512;
            for (int j = warp; j < cnt; j += 8) {
                const float sc_e = p9_exact_fp32_score_warp<FP16>(pooled, (int64_t) (b0 + j), m.u.fb.sQ, lane);
                if (lane == 0) m.u.fb.chunk[j] = rpart_key(sc_e, b0 + j);
            }
            __syncthreads();
            const int total_m = cur_k + cnt;
            uint64_t mkeys[5];
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int idx = j * RPART_T + tid;
                if (idx < cur_k) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = m.u.fb.chunk[idx - cur_k];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            const int take = total_m < K_full ? total_m : K_full;
            rpart_select_fast(mkeys, total_m, take, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            cur_k = take;
            __syncthreads();
        }
        p9_combine_and_emit(m, 0, cur_k, width, n_bid, w_tail, tail_score, width, out);
        return;
    }

    // Phase C: find exact T_hi_key (K_min-th largest hi among ~530 survivors) in 1 single rpart_select_fast!
    uint32_t lo_r[5], hi_r[5];
    int32_t blk_r[5];
    uint64_t hkeys[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int idx = j * RPART_T + tid;
        if (idx < n_cand) {
            blk_r[j] = m.u.sc.blk[idx];
            lo_r[j] = m.u.sc.lo_k[idx];
            hi_r[j] = m.u.sc.hi_k[idx];
            hkeys[j] = ((uint64_t) hi_r[j] << 32) | (uint32_t) (0xffffffffu - (uint32_t) blk_r[j]);
        } else {
            blk_r[j] = -1;
            lo_r[j] = 0u;
            hi_r[j] = 0u;
            hkeys[j] = 0ull;
        }
    }
    __syncthreads();
    rpart_select_fast(hkeys, n_cand, K_min, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
    __syncthreads();
    const uint32_t T_hi_key = (uint32_t) (min_sel(K_min) >> 32);

    // Phase D: split survivors into certified-IN (lo > T_hi) and borderline (lo <= T_hi, ONLY ~15-35 blocks!).
    uint32_t in_mask = 0u, bd_mask = 0u;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (blk_r[j] < 0) continue;
        if (lo_r[j] > T_hi_key) in_mask |= (1u << j);
        else bd_mask |= (1u << j);
    }
    int tot_packed = 0;
    const int rank = rpart_excl_scan((__popc(in_mask) << 16) + __popc(bd_mask), m.rp.scan_w, tot_packed);
    const int n_cert_in = tot_packed >> 16;
    const int n_border = tot_packed & 65535;
    int pi = rank >> 16, pb = rank & 65535;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (in_mask & (1u << j)) m.cert_in[pi++] = blk_r[j];
        if (bd_mask & (1u << j)) m.u.res.border_blk[pb++] = blk_r[j];
    }
    // Load query q into m.u.res.sQ (overlaps dead m.u.sc) and compute tail score.
    const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
    for (int i = tid; i < IDX_HEADS * IDX_DIM; i += RPART_T) m.u.res.sQ[i] = qsrc[i];
    __syncthreads();
    if (w_tail > 0 && warp == 0) {
        const float ts = p9_exact_fp32_dead_score_warp(dead, m.u.res.sQ, lane) + 1e9f;
        if (lane == 0) m.s_tail_score = ts;
    }

    // Phase E: exact IEEE FP32 rescore of ONLY the ~15-35 borderline blocks (8 warps parallel!).
    for (int j = warp; j < n_border; j += 8) {
        const int blk = m.u.res.border_blk[j];
        const float sc_e = p9_exact_fp32_score_warp<FP16>(pooled, (int64_t) blk, m.u.res.sQ, lane);
        if (lane == 0) m.u.res.border_key[j] = rpart_key(sc_e, blk);
    }
    __syncthreads();
    const float tail_score = w_tail > 0 ? m.s_tail_score : 0.0f;

    // Phase F: exact top-K_rem selection over borderline blocks + direct ascending bitmap emit!
    const int rem_width = width - n_cert_in * R;
    const int K_rem = (rem_width + R - 1) / R;
    const int K_have = n_border < K_rem ? n_border : K_rem;
    if (K_have > 0) {
        uint64_t bkeys[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int idx = j * RPART_T + tid;
            bkeys[j] = idx < n_border ? m.u.res.border_key[idx] : 0ull;
        }
        __syncthreads();
        rpart_select_fast(bkeys, n_border, K_have, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }
    p9_combine_and_emit(m, n_cert_in, K_have, rem_width, n_bid, w_tail, tail_score, width, out);
}

// ========================================================================================================
// WAVE-2 PILLAR F02: 0-ULP Certified QT=64, NB=64 4-Heads-In-1-Warp FP16 HMMA + ldmatrix.x4 +
//      Zero-s1_buf Online Register-Pruned Prefill QSA Indexer (`SLENDER_PF_IDX_IMMA=1`, default ON on sm_80+)
//   - Reuses L2-resident packed FP16 keys `P9KeyLayout` (`9.6 MB` @ 150K -> 100% L2-resident on 5060 Ti 32 MiB
//     and 4070 Ti 48 MiB L2!) with tight certified `0.00025` FP16 Cauchy-Schwarz error bound (~5 borderline blocks,
//     ZERO overflows on real Qwen4 50K & 150K prompts!).
//   - Warp `w` (0..3) owns ALL 4 heads of 16 consecutive queries (`P9I_QT = 64` queries/CTA, `P9I_NB = 64` blocks/tile):
//       * ZERO `sRed` SMEM (0 B vs 17.4 KiB), ZERO head-reduction barriers (1 `__syncthreads()` per 64 blocks vs 6!)
//       * `ldmatrix.sync.aligned.m8n8.x4.shared.b16` on XOR-swizzled `sK[2][64][64]` (double-buffered `cp.async.cg`)
//       * Dynamic `target_btiles = 2 * sm_count` (saturates BOTH 36-SM 5060 Ti & 60-SM 4070 Ti!)
//   - For `reach > 8192` (50K / 150K / 262K): 2-wave online register pruning with constant `32 KiB/query` buffer
//     (`sub_nb = 512` -> 4x fewer key reloads vs `s1_buf`!), discarding ~98% of blocks in registers (0 global traffic)
//     so Pass 2 scans only ~700 survivors instead of 37,500 blocks and guarantees 0-ULP `memcmp == 0`!
// ========================================================================================================
constexpr int P9I_QT = 64;                      // queries per Pass-1 CTA (4 warps x 16 queries, all 4 heads/warp!)
constexpr int P9I_NB = 32;                      // key blocks per double-buffered cp.async.cg tile (2 sub-tiles of 16)
constexpr int P9I_W0_LO = 2048;                 // Wave-0 low seed blocks [0, 2048) (sinks + early prefix)
constexpr int P9I_W0_HI = 6144;                 // Wave-0 high seed blocks [b_hi_start, reach) -> 6.25% quantile!
constexpr int P9I_W0_CAP = P9I_W0_LO + P9I_W0_HI;  // 8192 Wave-0 seed slots/query (32 KiB of float)
constexpr int P9I_SURV_CAP = 8192;              // Compact survivor slots/query (8192 * 8 B = 64 KiB overlays W0!)
constexpr uint64_t P9I_BYTES_PER_Q = 65536ull;  // Constant 64 KiB/query regardless of context (50K / 150K / 262K!)
constexpr int P9I_W0_SMEM_CAP = 2048;           // Max Wave-0 survivors compacted in-place via SMEM
constexpr int P9I_CAND_CAP = 1536;              // Max Pass-2 borderline candidates before exact FP32 fallback

struct P9ImmaBatchLayout {
    uint64_t buf = 0;       // float [sub_nb * 4096] (W0) aliased with uint2 [sub_nb * 4096] (W1 survivors)
    uint64_t qc = 0;        // float2  [sub_nb] (certified FP16 error coeffs {Pf, Qf})
    uint64_t qbad = 0;      // int32_t [sub_nb] (non-finite / coeff overflow flag)
    uint64_t thresh = 0;    // float   [sub_nb] (exact lower-bound FP32 seed threshold)
    uint64_t surv_cnt = 0;  // int32_t [sub_nb]
    uint64_t overflow = 0;  // int32_t [sub_nb]
    uint64_t total = 0;
};

inline P9ImmaBatchLayout p9i_batch_layout(int64_t sub_nb) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    P9ImmaBatchLayout l;
    const uint64_t q = sub_nb > 0 ? (uint64_t) sub_nb : 0ull;
    uint64_t o = 0;
    l.buf = o;      o += up(q * P9I_BYTES_PER_Q);
    l.qc = o;       o += up(q * 8ull);
    l.qbad = o;     o += up(q * 4ull);
    l.thresh = o;   o += up(q * 4ull);
    l.surv_cnt = o; o += up(q * 4ull);
    l.overflow = o; o += up(q * 4ull);
    l.total = o;
    return l;
}

inline bool p9_imma_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PF_IDX_IMMA");
        if (v != nullptr && v[0] == '0' && v[1] == '\0') return false;
        return true;
    }();
    return on;
}

inline int64_t p9_imma_min_blocks() {
    static const int64_t mb = [] {
        const char* v = std::getenv("SLENDER_PF_IDX_IMMA_MIN_BLK");
        if (v != nullptr && v[0] != '\0') {
            const int64_t x = std::atoll(v);
            if (x >= 0) return x;
        }
        return (int64_t) 16384;  // 64K ctx crossover: <=64K fits L2 S1 at 3 CTAs/SM; >=64K online register-pruned wins -19%!
    }();
    return mb;
}

inline int p9_sm_count() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 36; }
    if (cached[dev] == 0) {
        int sms = 36;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            cudaGetLastError();
            sms = 36;
        }
        cached[dev] = sms;
    }
    return cached[dev];
}

__device__ __forceinline__ void p9i_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if !SLENDER_SEL_SM80
    (void) r0; (void) r1; (void) r2; (void) r3; (void) addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#endif
}

struct SmemP9ImmaScore {
    uint32_t sK[2][P9I_NB][IDX_DIM / 2];     // 16,384 B: double-buffered FP16 keys (32 blks x 256 B, XOR-swizzled)
    uint4 sQ3[4][8][32];                     // 16,384 B: head-3 Q fragments (frees 32 regs)
    uint4 sQ2hi[4][4][32];                   //  8,192 B: head-2 s=4..7 Q fragments (frees 16 regs -> STACK:0 everywhere!)
    float sScaleK[2][P9I_NB];                //    256 B
    float2 sNormK[2][P9I_NB];                //    512 B: {||k||_2^up, ||k - s_k*k_f16||_2^up} (MODE 2 only)
    float sSq[IDX_HEADS][P9I_QT];            //  1,024 B: per-head query pow2 scales (frees 8 regs across loop)
    int sNbid[P9I_QT];                       //    256 B
    float sThr[P9I_QT];                      //    256 B (MODE 2 only: frees 2 regs across MMA loop)
    float2 sQc[P9I_QT];                      //    512 B (MODE 2 only: frees 4 regs across MMA loop)
    int sMisc[4];                            //     16 B: {n_tiles, b_lim, pad, pad}
};
static_assert(sizeof(SmemP9ImmaScore) <= 45056, "SmemP9ImmaScore <= 44 KiB for 2 CTAs/SM on sm_80/86/89/120");

template <int MODE>
__global__ void __launch_bounds__(128, 2)
qsa_p9_imma_score_kernel(const uint32_t* __restrict__ k_f16, const float* __restrict__ k_scale,
                         const float2* __restrict__ k_norm, const float* __restrict__ q_idx,
                         const int32_t* __restrict__ steps, int64_t nq, int64_t w0_stride,
                         int64_t b_hi_start, int64_t reach, int total_tiles, int iter_per_cta,
                         float* __restrict__ out_buf, float2* __restrict__ qc_buf, int* __restrict__ qbad_buf,
                         const float* __restrict__ d_thresh, int32_t* __restrict__ d_surv_cnt,
                         int32_t* __restrict__ d_overflow) {
#if !SLENDER_SEL_SM80
    (void) k_f16; (void) k_scale; (void) k_norm; (void) q_idx; (void) steps; (void) nq; (void) w0_stride;
    (void) b_hi_start; (void) reach; (void) total_tiles; (void) iter_per_cta; (void) out_buf;
    (void) qc_buf; (void) qbad_buf; (void) d_thresh; (void) d_surv_cnt; (void) d_overflow;
    __trap();
#else
    __shared__ __align__(16) SmemP9ImmaScore M;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * P9I_QT;
    const int tile_first = (int) blockIdx.y * iter_per_cta;
    if (tile_first >= total_tiles) return;
    const int tile_end = (tile_first + iter_per_cta < total_tiles) ? (tile_first + iter_per_cta) : total_tiles;

    int hi_nbid = 0;
    if (t < P9I_QT) {
        int nb = 0;
        if (q0 + t < nq) {
            const int32_t* st = steps + (q0 + t) * kStepCount;
            if (st[kStepNKv] > st[kStepWidth]) nb = st[kStepNBid];
        }
        M.sNbid[t] = nb;
        hi_nbid = nb;
    }
    __syncthreads();
    if (t < P9I_QT) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
        if (lane == 0) M.sScaleK[0][warp] = __int_as_float(hi_nbid);
    }
    __syncthreads();
    hi_nbid = max(__float_as_int(M.sScaleK[0][0]), __float_as_int(M.sScaleK[0][1]));
    const int64_t b_lim = (int64_t) hi_nbid < reach ? (int64_t) hi_nbid : reach;
    const bool compute_qc = (MODE != 2) && (blockIdx.y == 0);

    auto tile_to_block0 = [&](int ti) -> int64_t {
        if constexpr (MODE == 0) return (int64_t) ti * P9I_NB;
        else if constexpr (MODE == 1) {
            constexpr int LO_T = P9I_W0_LO / P9I_NB;
            return (ti < LO_T) ? ((int64_t) ti * P9I_NB) : (b_hi_start + (int64_t) (ti - LO_T) * P9I_NB);
        } else {
            return (int64_t) P9I_W0_LO + (int64_t) ti * P9I_NB;
        }
    };

    if (!compute_qc) {
        if (hi_nbid <= 0) return;
        const int64_t b_first = tile_to_block0(tile_first);
        if constexpr (MODE == 0) {
            if (b_first >= b_lim) return;
        } else if constexpr (MODE == 2) {
            if (b_first >= b_lim || b_first >= b_hi_start) return;
        } else {
            if (b_first >= b_lim && tile_first >= (P9I_W0_LO / P9I_NB)) return;
        }
    }

    const int r_a = warp * 16 + gid;
    const int r_b = r_a + 8;
    const bool ra = (q0 + r_a) < nq, rb = (q0 + r_b) < nq;

    uint32_t aq01[2][8][4];
    uint32_t aq2lo[4][4];
    float na_sum = 0.0f, ha_sum = 0.0f, ca_sum = 0.0f;
    float nb_sum = 0.0f, hb_sum = 0.0f, cb_sum = 0.0f;
    int fall_a = 0, fall_b = 0;

#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? (q0 + r_a) : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? (q0 + r_b) : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        float ma = 0.0f, mb = 0.0f;
        int fin_a = 1, fin_b = 1;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (ra) {
                const float2 va0 = qa2[8 * s + tig], va1 = qa2[8 * s + 4 + tig];
                if (compute_qc)
                    fin_a &= (int) (isfinite(va0.x) && isfinite(va0.y) && isfinite(va1.x) && isfinite(va1.y));
                ma = fmaxf(ma, fmaxf(fmaxf(fabsf(va0.x), fabsf(va0.y)), fmaxf(fabsf(va1.x), fabsf(va1.y))));
            }
            if (rb) {
                const float2 vb0 = qb2[8 * s + tig], vb1 = qb2[8 * s + 4 + tig];
                if (compute_qc)
                    fin_b &= (int) (isfinite(vb0.x) && isfinite(vb0.y) && isfinite(vb1.x) && isfinite(vb1.y));
                mb = fmaxf(mb, fmaxf(fmaxf(fabsf(vb0.x), fabsf(vb0.y)), fmaxf(fabsf(vb1.x), fabsf(vb1.y))));
            }
        }
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 2));
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 2));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
        if (compute_qc) {
            fin_a &= __shfl_xor_sync(0xffffffffu, fin_a, 2);
            fin_a &= __shfl_xor_sync(0xffffffffu, fin_a, 1);
            fin_b &= __shfl_xor_sync(0xffffffffu, fin_b, 2);
            fin_b &= __shfl_xor_sync(0xffffffffu, fin_b, 1);
            if (ra && !fin_a) fall_a = 1;
            if (rb && !fin_b) fall_b = 1;
        }
        float sa = 1.0f, sb = 1.0f, ia = 1.0f, ib = 1.0f;
        tp_pow2_scale(fin_a ? ma : 0.0f, sa, ia);
        tp_pow2_scale(fin_b ? mb : 0.0f, sb, ib);
        if (tig == 0) { M.sSq[h][r_a] = sa; M.sSq[h][r_b] = sb; }
        float qa_n2 = 0.0f, qa_h2 = 0.0f, qa_r2 = 0.0f;
        float qb_n2 = 0.0f, qb_h2 = 0.0f, qb_r2 = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = (ra && fin_a) ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = (rb && fin_b) ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = (ra && fin_a) ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = (rb && fin_b) ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const uint32_t pa0 = pack_f16x2<false>(va0.x * ia, va0.y * ia);
            const uint32_t pb0 = pack_f16x2<false>(vb0.x * ib, vb0.y * ib);
            const uint32_t pa1 = pack_f16x2<false>(va1.x * ia, va1.y * ia);
            const uint32_t pb1 = pack_f16x2<false>(vb1.x * ib, vb1.y * ib);
            if (h < 2) {
                aq01[h][s][0] = pa0;
                aq01[h][s][1] = pb0;
                aq01[h][s][2] = pa1;
                aq01[h][s][3] = pb1;
            } else if (h == 2) {
                if (s < 4) {
                    aq2lo[s][0] = pa0;
                    aq2lo[s][1] = pb0;
                    aq2lo[s][2] = pa1;
                    aq2lo[s][3] = pb1;
                } else {
                    M.sQ2hi[warp][s - 4][lane] = make_uint4(pa0, pb0, pa1, pb1);
                }
            } else {
                M.sQ3[warp][s][lane] = make_uint4(pa0, pb0, pa1, pb1);
            }
            if (compute_qc) {
                auto acc_f = [](const float2 v, uint32_t pk, float sc, float& n2, float& h2, float& r2) {
                    const float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&pk));
                    const float h0 = sc * fh.x, h1 = sc * fh.y;
                    const float r0 = v.x - h0, r1 = v.y - h1;
                    n2 = __fadd_ru(n2, __fadd_ru(__fmul_ru(v.x, v.x), __fmul_ru(v.y, v.y)));
                    h2 = __fadd_ru(h2, __fadd_ru(__fmul_ru(h0, h0), __fmul_ru(h1, h1)));
                    r2 = __fadd_ru(r2, __fadd_ru(__fmul_ru(r0, r0), __fmul_ru(r1, r1)));
                };
                if (ra && fin_a) { acc_f(va0, pa0, sa, qa_n2, qa_h2, qa_r2); acc_f(va1, pa1, sa, qa_n2, qa_h2, qa_r2); }
                if (rb && fin_b) { acc_f(vb0, pb0, sb, qb_n2, qb_h2, qb_r2); acc_f(vb1, pb1, sb, qb_n2, qb_h2, qb_r2); }
            }
        }
        if (compute_qc) {
            auto red4 = [](float x) -> float {
                x = __fadd_ru(x, __shfl_xor_sync(0xffffffffu, x, 2));
                x = __fadd_ru(x, __shfl_xor_sync(0xffffffffu, x, 1));
                return x;
            };
            na_sum = __fadd_ru(na_sum, __fsqrt_ru(red4(qa_n2)));
            ha_sum = __fadd_ru(ha_sum, __fsqrt_ru(red4(qa_h2)));
            ca_sum = __fadd_ru(ca_sum, __fsqrt_ru(red4(qa_r2)));
            nb_sum = __fadd_ru(nb_sum, __fsqrt_ru(red4(qb_n2)));
            hb_sum = __fadd_ru(hb_sum, __fsqrt_ru(red4(qb_h2)));
            cb_sum = __fadd_ru(cb_sum, __fsqrt_ru(red4(qb_r2)));
        }
    }
    if (compute_qc && tig == 0) {
        const int64_t row_a = q0 + r_a, row_b = q0 + r_b;
        if (ra) {
            const float Pf = __fmul_ru(__fmul_ru(ha_sum, 1.0f + P9_G_MMA_F), P9_SLACK_F);
            const float Qf = __fmul_ru(__fadd_ru(__fadd_ru(ca_sum, __fmul_ru(P9_G_MMA_F, ha_sum)),
                                                 __fmul_ru(P9_G_FP32_F, na_sum)), P9_SLACK_F);
            qc_buf[row_a] = make_float2(Pf, Qf);
            qbad_buf[row_a] = (fall_a != 0 || !(Pf <= tp::kMaxEps && Qf <= tp::kMaxEps)) ? 1 : 0;
        }
        if (rb) {
            const float Pf = __fmul_ru(__fmul_ru(hb_sum, 1.0f + P9_G_MMA_F), P9_SLACK_F);
            const float Qf = __fmul_ru(__fadd_ru(__fadd_ru(cb_sum, __fmul_ru(P9_G_MMA_F, hb_sum)),
                                                 __fmul_ru(P9_G_FP32_F, nb_sum)), P9_SLACK_F);
            qc_buf[row_b] = make_float2(Pf, Qf);
            qbad_buf[row_b] = (fall_b != 0 || !(Pf <= tp::kMaxEps && Qf <= tp::kMaxEps)) ? 1 : 0;
        }
    }
    if (hi_nbid <= 0) return;

    if constexpr (MODE == 2) {
        if (tig == 0) {
            const int64_t row_a = q0 + r_a, row_b = q0 + r_b;
            if (ra && M.sNbid[r_a] > 0) {
                if ((__ldg(qbad_buf + row_a) | __ldg(d_overflow + row_a)) != 0) M.sNbid[r_a] = 0;
                else { M.sThr[r_a] = __ldg(d_thresh + row_a); M.sQc[r_a] = __ldg(qc_buf + row_a); }
            }
            if (rb && M.sNbid[r_b] > 0) {
                if ((__ldg(qbad_buf + row_b) | __ldg(d_overflow + row_b)) != 0) M.sNbid[r_b] = 0;
                else { M.sThr[r_b] = __ldg(d_thresh + row_b); M.sQc[r_b] = __ldg(qc_buf + row_b); }
            }
        }
    }

    auto issue_tile = [&](int stage, int ti) {
        const int64_t b0 = tile_to_block0(ti);
        const int64_t b_cap = (MODE == 1 && ti < (P9I_W0_LO / P9I_NB))
                                  ? ((b_lim < P9I_W0_LO) ? b_lim : (int64_t) P9I_W0_LO)
                                  : ((MODE == 2) ? ((b_lim < b_hi_start) ? b_lim : b_hi_start) : b_lim);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 128 + t;   // 0..511 (32 blocks x 16 16-byte chunks)
            const int r = idx >> 4;        // 0..31
            const int c16 = idx & 15;      // 0..15
            const int c_swz = (c16 ^ (r & 7)) * 4;
            const uint32_t smem_ptr = (uint32_t) __cvta_generic_to_shared(&M.sK[stage][r][c_swz]);
            const bool valid = (b0 + r < b_cap);
            const void* gptr = k_f16 + (valid ? (b0 + r) : 0) * 64 + c16 * 4;
            const int z = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_ptr), "l"(gptr), "r"(z) : "memory");
        }
        if (t < P9I_NB) {
            const bool valid = (b0 + t < b_cap);
            M.sScaleK[stage][t] = valid ? __ldg(k_scale + b0 + t) : 0.0f;
            if constexpr (MODE == 2) {
                M.sNormK[stage][t] = valid ? __ldg(k_norm + b0 + t) : make_float2(0.0f, 0.0f);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (t == 0) {
        M.sMisc[0] = tile_end - tile_first;
        M.sMisc[1] = (int) b_lim;
    }
    issue_tile(0, tile_first);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    uint2* surv_out = reinterpret_cast<uint2*>(out_buf);
    const uint32_t k_row_off = (uint32_t) (((lane >> 4) * 8) + (lane & 7));

    for (int it = 0; it < M.sMisc[0]; ++it) {
        const int ti = tile_first + it;
        const int64_t b0 = tile_to_block0(ti);
        const int cur = it & 1, nxt = cur ^ 1;
        if (it + 1 < M.sMisc[0]) issue_tile(nxt, ti + 1);
        const int64_t blim_l = (int64_t) M.sMisc[1];
        const int64_t b_cap = (MODE == 1 && ti < (P9I_W0_LO / P9I_NB))
                                  ? ((blim_l < P9I_W0_LO) ? blim_l : (int64_t) P9I_W0_LO)
                                  : ((MODE == 2) ? ((blim_l < b_hi_start) ? blim_l : b_hi_start) : blim_l);
        if (b0 >= b_cap) {
            if (it + 1 < M.sMisc[0]) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
            }
            continue;
        }

#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int64_t b_sub = b0 + sub * 16;
            if (b_sub >= b_cap) break;

            float sum[2][4];
#pragma unroll
            for (int n = 0; n < 2; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0f;

#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                float acc[2][4];
#pragma unroll
                for (int n = 0; n < 2; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int c16 = (2 * s) + ((lane >> 3) & 1);
                    const int r0 = sub * 16 + (int) k_row_off;
                    uint32_t kb0[4];
                    p9i_ldmatrix_x4(kb0[0], kb0[1], kb0[2], kb0[3],
                                    (uint32_t) __cvta_generic_to_shared(&M.sK[cur][r0][(c16 ^ (r0 & 7)) * 4]));
                    if (h < 2) {
                        mma_f16_k16<false>(acc[0], aq01[h][s][0], aq01[h][s][1], aq01[h][s][2], aq01[h][s][3], kb0[0], kb0[1]);
                        mma_f16_k16<false>(acc[1], aq01[h][s][0], aq01[h][s][1], aq01[h][s][2], aq01[h][s][3], kb0[2], kb0[3]);
                    } else if (h == 2) {
                        if (s < 4) {
                            mma_f16_k16<false>(acc[0], aq2lo[s][0], aq2lo[s][1], aq2lo[s][2], aq2lo[s][3], kb0[0], kb0[1]);
                            mma_f16_k16<false>(acc[1], aq2lo[s][0], aq2lo[s][1], aq2lo[s][2], aq2lo[s][3], kb0[2], kb0[3]);
                        } else {
                            const uint4 q2 = M.sQ2hi[warp][s - 4][lane];
                            mma_f16_k16<false>(acc[0], q2.x, q2.y, q2.z, q2.w, kb0[0], kb0[1]);
                            mma_f16_k16<false>(acc[1], q2.x, q2.y, q2.z, q2.w, kb0[2], kb0[3]);
                        }
                    } else {
                        const uint4 q3 = M.sQ3[warp][s][lane];
                        mma_f16_k16<false>(acc[0], q3.x, q3.y, q3.z, q3.w, kb0[0], kb0[1]);
                        mma_f16_k16<false>(acc[1], q3.x, q3.y, q3.z, q3.w, kb0[2], kb0[3]);
                    }
                }
                const float sqa = M.sSq[h][r_a], sqb = M.sSq[h][r_b];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c = sub * 16 + n * 8 + 2 * tig;
                    const float sk0 = M.sScaleK[cur][c], sk1 = M.sScaleK[cur][c + 1];
                    const float d00 = (acc[n][0] * sqa) * sk0;
                    const float d01 = (acc[n][1] * sqa) * sk1;
                    const float d02 = (acc[n][2] * sqb) * sk0;
                    const float d03 = (acc[n][3] * sqb) * sk1;
                    sum[n][0] += (d00 > 0.0f ? d00 : 0.0f);
                    sum[n][1] += (d01 > 0.0f ? d01 : 0.0f);
                    sum[n][2] += (d02 > 0.0f ? d02 : 0.0f);
                    sum[n][3] += (d03 > 0.0f ? d03 : 0.0f);
                }
                asm volatile("" ::: "memory");
            }
            asm volatile("" ::: "memory");

            const int nbid_a = M.sNbid[r_a], nbid_b = M.sNbid[r_b];
            const int64_t row_a = q0 + r_a, row_b = q0 + r_b;
            const bool act_a = (row_a < nq) && (nbid_a > 0);
            const bool act_b = (row_b < nq) && (nbid_b > 0);
            if constexpr (MODE == 0 || MODE == 1) {
                const int64_t slot0 = (MODE == 0) ? b_sub : ((int64_t) ti * P9I_NB + sub * 16);
                auto emit_direct = [&](bool act, int64_t qi, int nbid_q, int rh) {
                    if (!act || b_sub >= nbid_q) return;
                    float* dst = out_buf + qi * w0_stride + slot0;
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int c = n * 8 + 2 * tig;
                        const int64_t blk = b_sub + c;
                        const float v0 = sum[n][rh * 2 + 0];
                        const float v1 = sum[n][rh * 2 + 1];
                        if (blk + 2 <= nbid_q && blk + 2 <= b_cap) {
                            *reinterpret_cast<float2*>(dst + c) = make_float2(v0, v1);
                        } else {
                            if (blk < nbid_q && blk < b_cap) dst[c] = v0;
                            if (blk + 1 < nbid_q && blk + 1 < b_cap) dst[c + 1] = v1;
                        }
                    }
                };
                emit_direct(act_a, row_a, nbid_a, 0);
                emit_direct(act_b, row_b, nbid_b, 1);
            } else {
                const float thr_a = M.sThr[r_a], thr_b = M.sThr[r_b];
                const float2 qca = M.sQc[r_a], qcb = M.sQc[r_b];
                uint32_t mask_a = 0u, mask_b = 0u;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c = n * 8 + 2 * tig;
                    const int64_t blk = b_sub + c;
                    const float2 kn0 = M.sNormK[cur][sub * 16 + c];
                    const float2 kn1 = M.sNormK[cur][sub * 16 + c + 1];
                    if (act_a) {
                        if (blk < nbid_a && blk < b_cap) {
                            const float e0 = __fmaf_ru(qca.x, kn0.y, __fmaf_ru(qca.y, kn0.x, tp::kAbs));
                            const float hi0 = __fadd_ru(sum[n][0], e0);
                            if (hi0 >= thr_a || !isfinite(hi0)) mask_a |= (1u << (2 * n));
                        }
                        if (blk + 1 < nbid_a && blk + 1 < b_cap) {
                            const float e1 = __fmaf_ru(qca.x, kn1.y, __fmaf_ru(qca.y, kn1.x, tp::kAbs));
                            const float hi1 = __fadd_ru(sum[n][1], e1);
                            if (hi1 >= thr_a || !isfinite(hi1)) mask_a |= (1u << (2 * n + 1));
                        }
                    }
                    if (act_b) {
                        if (blk < nbid_b && blk < b_cap) {
                            const float e0 = __fmaf_ru(qcb.x, kn0.y, __fmaf_ru(qcb.y, kn0.x, tp::kAbs));
                            const float hi0 = __fadd_ru(sum[n][2], e0);
                            if (hi0 >= thr_b || !isfinite(hi0)) mask_b |= (1u << (2 * n));
                        }
                        if (blk + 1 < nbid_b && blk + 1 < b_cap) {
                            const float e1 = __fmaf_ru(qcb.x, kn1.y, __fmaf_ru(qcb.y, kn1.x, tp::kAbs));
                            const float hi1 = __fadd_ru(sum[n][3], e1);
                            if (hi1 >= thr_b || !isfinite(hi1)) mask_b |= (1u << (2 * n + 1));
                        }
                    }
                }
                if (__any_sync(0xffffffffu, (mask_a | mask_b) != 0u)) {
                    auto flush_q = [&](int64_t qi, uint32_t msk, int rh) {
                        const int my_c = __popc(msk);
                        int p = my_c;
                        int y1 = __shfl_up_sync(0xffffffffu, p, 1, 4);
                        if (tig >= 1) p += y1;
                        int y2 = __shfl_up_sync(0xffffffffu, p, 2, 4);
                        if (tig >= 2) p += y2;
                        const int tot = __shfl_sync(0xffffffffu, p, 3, 4);
                        int base = 0;
                        if (tot > 0 && tig == 0) base = atomicAdd(&d_surv_cnt[qi], tot);
                        base = __shfl_sync(0xffffffffu, base, 0, 4);
                        if (tot == 0) return;
                        if (base + tot > P9I_SURV_CAP) {
                            if (tig == 0) atomicExch(&d_overflow[qi], 1);
                            return;
                        }
                        int wp = base + (p - my_c);
                        uint2* dst = surv_out + qi * P9I_SURV_CAP;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            const int c = n * 8 + 2 * tig;
                            if (msk & (1u << (2 * n)))
                                dst[wp++] = make_uint2((uint32_t) (b_sub + c), __float_as_uint(sum[n][rh * 2 + 0]));
                            if (msk & (1u << (2 * n + 1)))
                                dst[wp++] = make_uint2((uint32_t) (b_sub + c + 1), __float_as_uint(sum[n][rh * 2 + 1]));
                        }
                    };
                    flush_q(row_a, mask_a, 0);
                    flush_q(row_b, mask_b, 1);
                }
            }
        }

        if (it + 1 < M.sMisc[0]) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
#endif
}

struct SmemP9ImmaSeed {
    RpartStorage rp;
    uint64_t sel[RPART_KMAX];
    uint64_t wmin[8];
    uint2 tmp[P9I_W0_SMEM_CAP];
    int misc[4];
};
static_assert(sizeof(SmemP9ImmaSeed) <= 32768, "SmemP9ImmaSeed <= 32 KiB");

__global__ void __launch_bounds__(RPART_T, 2)
qsa_p9_imma_seed_compact_kernel(const int32_t* __restrict__ steps, const float2* __restrict__ k_norm,
                                const float2* __restrict__ qc_buf, const int* __restrict__ qbad_buf,
                                int64_t b_hi_start, int64_t reach, int64_t w0_count,
                                float* __restrict__ buf, float* __restrict__ d_thresh,
                                int32_t* __restrict__ d_surv_cnt, int32_t* __restrict__ d_overflow) {
    (void) reach;
    __shared__ SmemP9ImmaSeed m;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (n_kv <= width || __ldg(qbad_buf + qi) != 0) {
        if (tid == 0) {
            d_thresh[qi] = 0.0f;
            d_surv_cnt[qi] = 0;
            d_overflow[qi] = (n_kv <= width) ? 0 : 1;
        }
        return;
    }
    const int K_full = (width + R - 1) / R;
    const int lo_cnt = n_bid < P9I_W0_LO ? n_bid : P9I_W0_LO;
    const int hi_cnt = n_bid > b_hi_start ? (int) (n_bid - b_hi_start) : 0;
    const int avail = lo_cnt + hi_cnt;
    if (avail < K_full || w0_count > P9I_W0_CAP) {
        if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
        return;
    }

    // Notice buf is allocated as P9I_BYTES_PER_Q = 64 KiB/query (P9I_SURV_CAP * 8 B).
    // Wave-0 writes w0_count <= 8192 floats at stride P9I_W0_CAP = 8192 (first 32 KiB of each query's 64 KiB slot).
    const float* w0_row = buf + qi * (P9I_SURV_CAP * 2);
    const float2 qcv = __ldg(qc_buf + qi);
    const float Pf = qcv.x, Qf = qcv.y;

    auto slot_to_blk = [&](int i) -> int {
        return (i < lo_cnt) ? i : (int) (b_hi_start + (i - lo_cnt));
    };
    auto slot_of = [&](int i) -> int {
        return (i < lo_cnt) ? i : (P9I_W0_LO + (i - lo_cnt));
    };
    auto min_sel = [&]() -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_full; i += RPART_T) if (m.sel[i] < mn) mn = m.sel[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    // Phase 1: first <= RPART_PART (3072) Wave-0 blocks -> initial K_full lower-bound selection
    {
        uint64_t keys[RPART_ITEMS];
        const int p0 = avail < RPART_PART ? avail : RPART_PART;
        int bad_loc = 0;
#pragma unroll
        for (int j = 0; j < RPART_ITEMS; ++j) {
            const int i = j * RPART_T + tid;
            if (i < p0) {
                const int blk = slot_to_blk(i);
                const float s1 = __ldg(w0_row + slot_of(i));
                const float2 kn = __ldg(k_norm + blk);
                const float eps = __fmaf_ru(Pf, kn.y, __fmaf_ru(Qf, kn.x, tp::kAbs));
                if (!isfinite(s1) || !(eps <= tp::kMaxEps)) {
                    bad_loc = 1;
                    keys[j] = 0ull;
                } else {
                    const float lv = __fsub_rd(s1, eps);
                    keys[j] = rpart_key(lv > 0.0f ? lv : 0.0f, blk);
                }
            } else {
                keys[j] = 0ull;
            }
        }
        if (__syncthreads_or(bad_loc)) {
            if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
            return;
        }
        rpart_select_fast(keys, p0, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }

    // Phase 2: stream remaining Wave-0 blocks (at most 2 chunks for W0_CAP=8192) to find exact K_full-th lo
    if (avail > RPART_PART) {
        uint64_t kth_min = min_sel();
        uint64_t* cand64 = reinterpret_cast<uint64_t*>(m.tmp);
        int cand_cnt = 0;
        auto flush_cand = [&]() {
            if (cand_cnt == 0) return;
            const int total_m = K_full + cand_cnt;
            uint64_t mkeys[7];
#pragma unroll
            for (int j = 0; j < 7; ++j) {
                const int idx = j * RPART_T + tid;
                if (idx < K_full) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = cand64[idx - K_full];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            rpart_select_fast(mkeys, total_m, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            __syncthreads();
            kth_min = min_sel();
            cand_cnt = 0;
        };
        for (int base_i = RPART_PART; base_i < avail; base_i += 1024) {
            const int cnt = (avail - base_i) < 1024 ? (avail - base_i) : 1024;
            uint64_t loc[4];
            uint32_t cmask = 0u;
            int bloc = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = j * RPART_T + tid;
                if (i < cnt) {
                    const int gi = base_i + i;
                    const int blk = slot_to_blk(gi);
                    const float s1 = __ldg(w0_row + slot_of(gi));
                    const float2 kn = __ldg(k_norm + blk);
                    const float eps = __fmaf_ru(Pf, kn.y, __fmaf_ru(Qf, kn.x, tp::kAbs));
                    if (!isfinite(s1) || !(eps <= tp::kMaxEps)) { bloc = 1; }
                    else {
                        const float lv = __fsub_rd(s1, eps);
                        const uint64_t kv = rpart_key(lv > 0.0f ? lv : 0.0f, blk);
                        if (kv > kth_min) { cmask |= (1u << j); loc[j] = kv; }
                    }
                }
            }
            if (__syncthreads_or(bloc)) {
                if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
                return;
            }
            int add = 0;
            const int pos = rpart_excl_scan(__popc(cmask), m.rp.scan_w, add);
            if (add == 0) continue;
            if (cand_cnt + add > 1024) flush_cand();
            if (cmask != 0u) {
                int wp = cand_cnt + pos;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (cmask & (1u << j)) cand64[wp++] = loc[j];
            }
            cand_cnt += add;
            __syncthreads();
        }
        flush_cand();
    }

    const uint64_t gmn = min_sel();
    const uint32_t k_ord = (uint32_t) (gmn >> 32);
    const float T_seed = __uint_as_float(k_ord ^ ((k_ord & 0x80000000u) ? 0x80000000u : 0xffffffffu));

    // Phase 3: compact Wave-0 survivors (hi >= T_seed, typically ~530 <= 2048) into SMEM m.tmp, then overwrite surv_dst!
    int n_surv = 0;
    for (int base_i = 0; base_i < avail; base_i += RPART_PART) {
        const int cnt = (avail - base_i) < RPART_PART ? (avail - base_i) : RPART_PART;
        uint32_t kmask = 0u;
        int32_t blk_l[RPART_ITEMS];
        float s1_l[RPART_ITEMS];
#pragma unroll
        for (int j = 0; j < RPART_ITEMS; ++j) {
            const int i = j * RPART_T + tid;
            if (i < cnt) {
                const int gi = base_i + i;
                const int blk = slot_to_blk(gi);
                const float s1 = __ldg(w0_row + slot_of(gi));
                const float2 kn = __ldg(k_norm + blk);
                const float eps = __fmaf_ru(Pf, kn.y, __fmaf_ru(Qf, kn.x, tp::kAbs));
                if (__fadd_ru(s1, eps) >= T_seed) {
                    kmask |= (1u << j);
                    blk_l[j] = blk;
                    s1_l[j] = s1;
                }
            }
        }
        int add = 0;
        const int pos = rpart_excl_scan(__popc(kmask), m.rp.scan_w, add);
        if (n_surv + add > P9I_W0_SMEM_CAP) {
            if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
            return;
        }
        if (kmask != 0u) {
            int wp = n_surv + pos;
#pragma unroll
            for (int j = 0; j < RPART_ITEMS; ++j)
                if (kmask & (1u << j)) m.tmp[wp++] = make_uint2((uint32_t) blk_l[j], __float_as_uint(s1_l[j]));
        }
        n_surv += add;
    }
    __syncthreads();
    if (n_surv < K_full) {
        if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
        return;
    }
    uint2* surv_dst = reinterpret_cast<uint2*>(buf) + qi * P9I_SURV_CAP;
    for (int i = tid; i < n_surv; i += RPART_T) surv_dst[i] = m.tmp[i];
    if (tid == 0) {
        d_thresh[qi] = T_seed;
        d_surv_cnt[qi] = n_surv;
        d_overflow[qi] = 0;
    }
}

struct SmemP9ImmaEmit {
    RpartStorage rp;
    uint64_t sel[RPART_KMAX];
    uint64_t wmin[8];
    int32_t cert_in[RPART_KMAX];
    union {
        struct {
            int32_t blk[P9I_CAND_CAP];
            float s1[P9I_CAND_CAP];
            float eps[P9I_CAND_CAP];
        } sc;
        struct {
            float sQ[IDX_HEADS * IDX_DIM];
            int32_t border_blk[P9I_CAND_CAP];
            uint64_t border_key[P9I_CAND_CAP];
        } res;
        struct {
            float sQ[IDX_HEADS * IDX_DIM];
            uint64_t chunk[512];
        } fb;
        uint64_t cand[1024];
        uint32_t bits[RPART_WIN_WORDS];
    } u;
    float s_tail_score;
    int misc[4];
};
static_assert(sizeof(SmemP9ImmaEmit) <= 32768, "SmemP9ImmaEmit <= 32 KiB for 3 CTAs/SM");

__device__ void p9i_combine_and_emit(SmemP9ImmaEmit& m, int n_cert_in, int K_have, int rem_width, int n_bid, int w_tail,
                                     float tail_score, int width, int32_t* __restrict__ out) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    auto min_sel = [&](int K_n, uint64_t skip_key) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += RPART_T) {
            const uint64_t v = m.sel[i];
            if (v != skip_key && v < mn) mn = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    const int K_rem = (rem_width + R - 1) / R;
    const uint64_t min0 = K_have > 0 ? min_sel(K_have, 0ull) : 0ull;
    int cutoff_blk = K_have > 0 ? rpart_id(min0) : -1;
    int cutoff_cells = rem_width - (K_rem - 1) * R;
    int tail_emit = 0;
    uint64_t drop_key = 0ull;
    bool filter_gt_tail = false;
    uint64_t tail_key = 0ull;

    if (w_tail > 0) {
        tail_key = rpart_key(tail_score, n_bid);
        int my_gt = 0;
        for (int i = tid; i < K_have; i += RPART_T) my_gt += (int) (m.sel[i] > tail_key);
        int tail_better = 0;
        (void) rpart_excl_scan(my_gt, m.rp.scan_w, tail_better);
        if (tail_better * R < rem_width) {
            const int rem = rem_width - tail_better * R;
            if (rem <= w_tail) {
                filter_gt_tail = true;
                cutoff_blk = -1;
                cutoff_cells = R;
                tail_emit = rem;
            } else {
                tail_emit = w_tail;
                const int from_c = rem_width - w_tail;
                const int K_c = (from_c + R - 1) / R;
                if (K_c == K_have) {
                    cutoff_blk = K_have > 0 ? rpart_id(min0) : -1;
                    cutoff_cells = from_c - (K_c - 1) * R;
                } else {
                    drop_key = min0;
                    const uint64_t min1 = min_sel(K_have, min0);
                    cutoff_blk = rpart_id(min1);
                    cutoff_cells = from_c - (K_c - 1) * R;
                }
            }
        }
    }

    int run_base = 0;
    for (int wb0 = 0; wb0 < n_bid; wb0 += RPART_WIN_BLOCKS) {
        const int wlim = (n_bid - wb0) < RPART_WIN_BLOCKS ? (n_bid - wb0) : RPART_WIN_BLOCKS;
        const int words = (wlim + 31) / 32;
        for (int i = tid; i < words; i += RPART_T) m.u.bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n_cert_in; i += RPART_T) {
            const int b = m.cert_in[i] - wb0;
            if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
        }
        for (int i = tid; i < K_have; i += RPART_T) {
            const uint64_t k = m.sel[i];
            if (k == drop_key) continue;
            if (filter_gt_tail && !(k > tail_key)) continue;
            const int b = rpart_id(k) - wb0;
            if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        const int per = (words + RPART_T - 1) / RPART_T;
        const int w0 = tid * per;
        const int w1 = (w0 + per < words) ? (w0 + per) : words;
        int c = 0;
        for (int w = w0; w < w1; ++w) c += __popc(m.u.bits[w]);
        int win_total = 0;
        int run = run_base + rpart_excl_scan(c, m.rp.scan_w, win_total);
        for (int w = w0; w < w1; ++w) {
            uint32_t bm = m.u.bits[w];
            while (bm != 0u) {
                const int bit = __ffs((int) bm) - 1;
                bm &= bm - 1u;
                const int b = wb0 + w * 32 + bit;
                int at = run * R;
                if (cutoff_blk >= 0 && b > cutoff_blk) at -= (R - cutoff_cells);
                const int nc = (b == cutoff_blk) ? cutoff_cells : R;
                for (int k = 0; k < nc; ++k) out[at + k] = b * R + k;
                ++run;
            }
        }
        run_base += win_total;
        if (wb0 + RPART_WIN_BLOCKS < n_bid) __syncthreads();
    }
    if (tail_emit > 0) {
        const int head = width - tail_emit;
        for (int k = tid; k < tail_emit; k += RPART_T) out[head + k] = n_bid * R + k;
    }
}

template <bool FP16>
__global__ void __launch_bounds__(RPART_T, 2)
qsa_p9_imma_pass2_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                         const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                         const float2* __restrict__ k_norm, const float2* __restrict__ qc_buf,
                         const int* __restrict__ qbad_buf, const uint2* __restrict__ surv_buf,
                         const int32_t* __restrict__ d_surv_cnt, const int32_t* __restrict__ d_overflow,
                         int64_t cap, int32_t* __restrict__ ids) {
    __shared__ SmemP9ImmaEmit m;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += RPART_T) out[j] = j;
        return;
    }
    const int w_tail = n_kv - n_bid * R;
    const int K_full = (width + R - 1) / R;
    const int K_min = (width - w_tail + R - 1) / R;

    const uint2* surv_row = surv_buf + qi * P9I_SURV_CAP;
    const int n_items = __ldg(d_surv_cnt + qi);
    const int ovf = __ldg(d_overflow + qi) | __ldg(qbad_buf + qi);
    const float2 qcv = __ldg(qc_buf + qi);
    const float Pf = qcv.x, Qf = qcv.y;

    if (tid == 0) { m.misc[0] = (ovf != 0 || n_items < K_full || n_items > P9I_SURV_CAP) ? 1 : 0; }
    __syncthreads();

    auto min_sel = [&](int K_n) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += RPART_T) {
            const uint64_t v = m.sel[i];
            if (v < mn) mn = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    float p0_s1[RPART_ITEMS], p0_eps[RPART_ITEMS];
    int32_t p0_blk[RPART_ITEMS];
    if (m.misc[0] == 0) {
        const int p0 = n_items < RPART_PART ? n_items : RPART_PART;
        int bad_loc = 0;
        {
            uint64_t keys[RPART_ITEMS];
#pragma unroll
            for (int j = 0; j < RPART_ITEMS; ++j) {
                const int i = j * RPART_T + tid;
                if (i < p0) {
                    const uint2 e = __ldg(surv_row + i);
                    const int blk = (int) e.x;
                    const float s1 = __uint_as_float(e.y);
                    const float2 kn = __ldg(k_norm + blk);
                    const float eps = __fmaf_ru(Pf, kn.y, __fmaf_ru(Qf, kn.x, tp::kAbs));
                    if (!isfinite(s1) || !(eps <= tp::kMaxEps)) {
                        bad_loc = 1;
                        keys[j] = 0ull; p0_blk[j] = -1; p0_s1[j] = 0.0f; p0_eps[j] = 0.0f;
                    } else {
                        const float lv = __fsub_rd(s1, eps);
                        keys[j] = rpart_key(lv > 0.0f ? lv : 0.0f, blk);
                        if (n_items <= RPART_PART) {
                            p0_blk[j] = blk; p0_s1[j] = s1; p0_eps[j] = eps;
                        }
                    }
                } else {
                    keys[j] = 0ull; p0_blk[j] = -1; p0_s1[j] = 0.0f; p0_eps[j] = 0.0f;
                }
            }
            if (__syncthreads_or(bad_loc)) {
                if (tid == 0) m.misc[0] = 1;
                __syncthreads();
            } else {
                rpart_select_fast(keys, p0, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
                __syncthreads();
            }
        }
        if (m.misc[0] == 0 && n_items > RPART_PART) {
            uint64_t kth_min = min_sel(K_full);
            int cand_cnt = 0;
            auto flush_cand = [&]() {
                if (cand_cnt == 0) return;
                const int total_m = K_full + cand_cnt;
                uint64_t mkeys[7];
#pragma unroll
                for (int j = 0; j < 7; ++j) {
                    const int idx = j * RPART_T + tid;
                    if (idx < K_full) mkeys[j] = m.sel[idx];
                    else if (idx < total_m) mkeys[j] = m.u.cand[idx - K_full];
                    else mkeys[j] = 0ull;
                }
                __syncthreads();
                rpart_select_fast(mkeys, total_m, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
                __syncthreads();
                kth_min = min_sel(K_full);
                cand_cnt = 0;
            };
            for (int base_i = RPART_PART; base_i < n_items; base_i += 1024) {
                const int cnt = (n_items - base_i) < 1024 ? (n_items - base_i) : 1024;
                uint64_t loc[4];
                uint32_t cmask = 0u;
                int bloc = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = j * RPART_T + tid;
                    if (i < cnt) {
                        const uint2 e = __ldg(surv_row + base_i + i);
                        const int blk = (int) e.x;
                        const float s1 = __uint_as_float(e.y);
                        const float2 kn = __ldg(k_norm + blk);
                        const float eps = __fmaf_ru(Pf, kn.y, __fmaf_ru(Qf, kn.x, tp::kAbs));
                        if (!isfinite(s1) || !(eps <= tp::kMaxEps)) { bloc = 1; }
                        else {
                            const float lv = __fsub_rd(s1, eps);
                            const uint64_t kv = rpart_key(lv > 0.0f ? lv : 0.0f, blk);
                            if (kv > kth_min) { cmask |= (1u << j); loc[j] = kv; }
                        }
                    }
                }
                if (__syncthreads_or(bloc)) {
                    if (tid == 0) m.misc[0] = 1;
                    __syncthreads();
                    break;
                }
                int add = 0;
                const int pos = rpart_excl_scan(__popc(cmask), m.rp.scan_w, add);
                if (add == 0) continue;
                if (cand_cnt + add > 1024) flush_cand();
                if (cmask != 0u) {
                    int wp = cand_cnt + pos;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (cmask & (1u << j)) m.u.cand[wp++] = loc[j];
                }
                cand_cnt += add;
                __syncthreads();
            }
            if (m.misc[0] == 0) flush_cand();
        }
    }

    int n_cand = 0;
    if (m.misc[0] == 0) {
        const uint64_t gmn = min_sel(K_full);
        const uint32_t k_ord = (uint32_t) (gmn >> 32);
        const float T_lo = __uint_as_float(k_ord ^ ((k_ord & 0x80000000u) ? 0x80000000u : 0xffffffffu));

        if (n_items <= RPART_PART) {
            uint32_t kmask = 0u;
#pragma unroll
            for (int j = 0; j < RPART_ITEMS; ++j) {
                if (p0_blk[j] >= 0 && __fadd_ru(p0_s1[j], p0_eps[j]) >= T_lo) kmask |= (1u << j);
            }
            int tot = 0;
            const int pos = rpart_excl_scan(__popc(kmask), m.rp.scan_w, tot);
            if (tot > P9I_CAND_CAP) {
                if (tid == 0) m.misc[0] = 1;
                __syncthreads();
            } else {
                if (kmask != 0u) {
                    int wp = pos;
#pragma unroll
                    for (int j = 0; j < RPART_ITEMS; ++j) {
                        if (kmask & (1u << j)) {
                            m.u.sc.blk[wp] = p0_blk[j];
                            m.u.sc.s1[wp] = p0_s1[j];
                            m.u.sc.eps[wp] = p0_eps[j];
                            ++wp;
                        }
                    }
                }
                n_cand = tot;
                __syncthreads();
            }
        } else {
            for (int base_i = 0; base_i < n_items; base_i += RPART_PART) {
                const int cnt = (n_items - base_i) < RPART_PART ? (n_items - base_i) : RPART_PART;
                uint32_t kmask = 0u;
                int32_t blk_l[RPART_ITEMS];
                float s1_l[RPART_ITEMS], eps_l[RPART_ITEMS];
#pragma unroll
                for (int j = 0; j < RPART_ITEMS; ++j) {
                    const int i = j * RPART_T + tid;
                    if (i < cnt) {
                        const uint2 e = __ldg(surv_row + base_i + i);
                        const int blk = (int) e.x;
                        const float s1 = __uint_as_float(e.y);
                        const float2 kn = __ldg(k_norm + blk);
                        const float eps = __fmaf_ru(Pf, kn.y, __fmaf_ru(Qf, kn.x, tp::kAbs));
                        if (__fadd_ru(s1, eps) >= T_lo) {
                            kmask |= (1u << j);
                            blk_l[j] = blk; s1_l[j] = s1; eps_l[j] = eps;
                        }
                    }
                }
                int add = 0;
                const int pos = rpart_excl_scan(__popc(kmask), m.rp.scan_w, add);
                if (n_cand + add > P9I_CAND_CAP) {
                    if (tid == 0) m.misc[0] = 1;
                    __syncthreads();
                    break;
                }
                if (kmask != 0u) {
                    int wp = n_cand + pos;
#pragma unroll
                    for (int j = 0; j < RPART_ITEMS; ++j) {
                        if (kmask & (1u << j)) {
                            m.u.sc.blk[wp] = blk_l[j];
                            m.u.sc.s1[wp] = s1_l[j];
                            m.u.sc.eps[wp] = eps_l[j];
                            ++wp;
                        }
                    }
                }
                n_cand += add;
            }
            __syncthreads();
        }
    }

    if (m.misc[0] != 0) {
        const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
        for (int i = tid; i < IDX_HEADS * IDX_DIM; i += RPART_T) m.u.fb.sQ[i] = qsrc[i];
        __syncthreads();
        if (w_tail > 0 && warp == 0) {
            const float ts = p9_exact_fp32_dead_score_warp(dead, m.u.fb.sQ, lane) + 1e9f;
            if (lane == 0) m.s_tail_score = ts;
        }
        __syncthreads();
        const float tail_score = w_tail > 0 ? m.s_tail_score : 0.0f;
        int cur_k = 0;
        for (int b0 = 0; b0 < n_bid; b0 += 512) {
            const int cnt = (n_bid - b0) < 512 ? (n_bid - b0) : 512;
            for (int j = warp; j < cnt; j += 8) {
                const float sc_e = p9_exact_fp32_score_warp<FP16>(pooled, (int64_t) (b0 + j), m.u.fb.sQ, lane);
                if (lane == 0) m.u.fb.chunk[j] = rpart_key(sc_e, b0 + j);
            }
            __syncthreads();
            const int total_m = cur_k + cnt;
            uint64_t mkeys[5];
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int idx = j * RPART_T + tid;
                if (idx < cur_k) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = m.u.fb.chunk[idx - cur_k];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            const int take = total_m < K_full ? total_m : K_full;
            rpart_select_fast(mkeys, total_m, take, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            cur_k = take;
            __syncthreads();
        }
        p9i_combine_and_emit(m, 0, cur_k, width, n_bid, w_tail, tail_score, width, out);
        return;
    }

    constexpr int P2_ITEMS = (P9I_CAND_CAP + RPART_T - 1) / RPART_T;  // 6
    float lo_r[P2_ITEMS];
    int32_t blk_r[P2_ITEMS];
    uint64_t hkeys[P2_ITEMS];
#pragma unroll
    for (int j = 0; j < P2_ITEMS; ++j) {
        const int idx = j * RPART_T + tid;
        if (idx < n_cand) {
            blk_r[j] = m.u.sc.blk[idx];
            const float s1 = m.u.sc.s1[idx], eps = m.u.sc.eps[idx];
            const float lv = __fsub_rd(s1, eps);
            lo_r[j] = lv > 0.0f ? lv : 0.0f;
            hkeys[j] = rpart_key(__fadd_ru(s1, eps), blk_r[j]);
        } else {
            blk_r[j] = -1; lo_r[j] = 0.0f; hkeys[j] = 0ull;
        }
    }
    __syncthreads();
    rpart_select_fast(hkeys, n_cand, K_min, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
    __syncthreads();
    const uint64_t hmn = min_sel(K_min);
    const uint32_t h_ord = (uint32_t) (hmn >> 32);
    const float T_hi = __uint_as_float(h_ord ^ ((h_ord & 0x80000000u) ? 0x80000000u : 0xffffffffu));

    uint32_t in_mask = 0u, bd_mask = 0u;
#pragma unroll
    for (int j = 0; j < P2_ITEMS; ++j) {
        if (blk_r[j] < 0) continue;
        if (lo_r[j] > T_hi) in_mask |= (1u << j);
        else bd_mask |= (1u << j);
    }
    int tot_packed = 0;
    const int rank = rpart_excl_scan((__popc(in_mask) << 16) + __popc(bd_mask), m.rp.scan_w, tot_packed);
    const int n_cert_in = tot_packed >> 16;
    const int n_border = tot_packed & 65535;
    int pi = rank >> 16, pb = rank & 65535;
#pragma unroll
    for (int j = 0; j < P2_ITEMS; ++j) {
        if (in_mask & (1u << j)) m.cert_in[pi++] = blk_r[j];
        if (bd_mask & (1u << j)) m.u.res.border_blk[pb++] = blk_r[j];
    }
    const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
    for (int i = tid; i < IDX_HEADS * IDX_DIM; i += RPART_T) m.u.res.sQ[i] = qsrc[i];
    __syncthreads();
    if (w_tail > 0 && warp == 0) {
        const float ts = p9_exact_fp32_dead_score_warp(dead, m.u.res.sQ, lane) + 1e9f;
        if (lane == 0) m.s_tail_score = ts;
    }

    for (int j = warp; j < n_border; j += 8) {
        const int blk = m.u.res.border_blk[j];
        const float sc_e = p9_exact_fp32_score_warp<FP16>(pooled, (int64_t) blk, m.u.res.sQ, lane);
        if (lane == 0) m.u.res.border_key[j] = rpart_key(sc_e, blk);
    }
    __syncthreads();
    const float tail_score = w_tail > 0 ? m.s_tail_score : 0.0f;

    const int rem_width = width - n_cert_in * R;
    const int K_rem = (rem_width + R - 1) / R;
    const int K_have = n_border < K_rem ? n_border : K_rem;
    if (K_have > 0) {
        uint64_t bkeys[P2_ITEMS];
#pragma unroll
        for (int j = 0; j < P2_ITEMS; ++j) {
            const int idx = j * RPART_T + tid;
            bkeys[j] = idx < n_border ? m.u.res.border_key[idx] : 0ull;
        }
        __syncthreads();
        rpart_select_fast(bkeys, n_border, K_have, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }
    p9i_combine_and_emit(m, n_cert_in, K_have, rem_width, n_bid, w_tail, tail_score, width, out);
}

// ---- Pillar 09 Item 4: 0-ULP IEEE FP32 Bit-Plane Split Decode Indexer ([hi16[128], lo16[128]]) ----
__global__ void __launch_bounds__(256) qsa_pooled_pack_bitplane_kernel(const float* __restrict__ pooled_fp32,
                                                                        uint16_t* __restrict__ pooled_split,
                                                                        int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(pooled_fp32 + b * IDX_DIM)[lane];
    const uint32_t u0 = __float_as_uint(v.x), u1 = __float_as_uint(v.y);
    const uint32_t u2 = __float_as_uint(v.z), u3 = __float_as_uint(v.w);
    const uint32_t hi01 = (u0 >> 16) | (u1 & 0xffff0000u);
    const uint32_t hi23 = (u2 >> 16) | (u3 & 0xffff0000u);
    const uint32_t lo01 = (u0 & 0xffffu) | ((u1 & 0xffffu) << 16);
    const uint32_t lo23 = (u2 & 0xffffu) | ((u3 & 0xffffu) << 16);
    uint16_t* dst = pooled_split + b * (2 * IDX_DIM);
    reinterpret_cast<uint2*>(dst)[lane] = make_uint2(hi01, hi23);
    reinterpret_cast<uint2*>(dst + IDX_DIM)[lane] = make_uint2(lo01, lo23);
}

__device__ __forceinline__ float p9_exact_fp32_from_bitplane_warp(const uint16_t* __restrict__ pooled_split,
                                                                  int64_t b, const float* __restrict__ sQ, int lane) {
    const uint16_t* base = pooled_split + b * (2 * IDX_DIM);
    const uint2 h2 = reinterpret_cast<const uint2*>(base)[lane];
    const uint2 l2 = reinterpret_cast<const uint2*>(base + IDX_DIM)[lane];
    const float4 k4 = make_float4(
        __uint_as_float(((h2.x & 0xffffu) << 16) | (l2.x & 0xffffu)),
        __uint_as_float((h2.x & 0xffff0000u) | (l2.x >> 16)),
        __uint_as_float(((h2.y & 0xffffu) << 16) | (l2.y & 0xffffu)),
        __uint_as_float((h2.y & 0xffff0000u) | (l2.y >> 16)));
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(sQ + h * IDX_DIM + lane * 4);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

// Fast register-cached, reduce-scatter, ZERO-FP64 hi16 scanner for NQ <= 4 decode queries (2x less DRAM BW!).
template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
decode_bitplane_hi16_rows_kernel(const uint16_t* __restrict__ pooled_split, const float* __restrict__ dead,
                                 const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq,
                                 int64_t max_blocks, float* __restrict__ scores_out, float* __restrict__ eps_out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 qr[NQ][IDX_HEADS];
    float qcoeff[NQ];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        float sum_n = 0.0f;
        bool q_fin = true;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = qi < nq
                                  ? *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
            qr[qi][h] = q4;
            q_fin = q_fin && isfinite(q4.x) && isfinite(q4.y) && isfinite(q4.z) && isfinite(q4.w);
            float sq = __fadd_ru(__fadd_ru(__fmul_ru(q4.x, q4.x), __fmul_ru(q4.y, q4.y)),
                                 __fadd_ru(__fmul_ru(q4.z, q4.z), __fmul_ru(q4.w, q4.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq = __fadd_ru(sq, __shfl_xor_sync(0xffffffffu, sq, o));
            sum_n = __fadd_ru(sum_n, __fsqrt_ru(sq));
        }
        const bool all_qfin = __all_sync(0xffffffffu, q_fin);
        float qc = all_qfin ? __fmul_ru(sum_n, P9_BP_COEFF_F) : tp_inf();
        if (!(qc <= FLT_MAX)) qc = tp_inf();
        qcoeff[qi] = qc;
    }

    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= top && b < max_blocks; b += wstride) {
        // Read ONLY hi16 (256 B = 2 cache lines; lo16 untouched!).
        const uint2 h2 = reinterpret_cast<const uint2*>(pooled_split + b * (2 * IDX_DIM))[lane];
        const uint32_t h0 = h2.x & 0xffffu, h1 = h2.x >> 16;
        const uint32_t h2w = h2.y & 0xffffu, h3 = h2.y >> 16;
        const bool h_fin = ((h0 & 0x7f80u) != 0x7f80u) && ((h1 & 0x7f80u) != 0x7f80u) &&
                           ((h2w & 0x7f80u) != 0x7f80u) && ((h3 & 0x7f80u) != 0x7f80u);
        const bool all_hfin = __all_sync(0xffffffffu, h_fin);
        const float4 khi = make_float4(__uint_as_float(h0 << 16), __uint_as_float(h1 << 16),
                                       __uint_as_float(h2w << 16), __uint_as_float(h3 << 16));
        // Full-rate FP32 round-up ||k_hi||_2 in registers (zero FP64!).
        float ksq = __fadd_ru(__fadd_ru(__fmul_ru(khi.x, khi.x), __fmul_ru(khi.y, khi.y)),
                              __fadd_ru(__fmul_ru(khi.z, khi.z), __fmul_ru(khi.w, khi.w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ksq = __fadd_ru(ksq, __shfl_xor_sync(0xffffffffu, ksq, o));
        const float kn_hi = all_hfin ? __fsqrt_ru(ksq) : tp_inf();

#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const bool is_tail = (b == n_bid);
            const float4 k4 = is_tail ? kd : khi;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + qsa_dpp_xor_f32<16>(hi16 ? d[i] : d[i + 2]);
            float r = (hi8 ? r2[1] : r2[0]) + qsa_dpp_xor_f32<8>(hi8 ? r2[0] : r2[1]);
            r += qsa_dpp_xor_f32<4>(r);
            r += qsa_dpp_xor_f32<2>(r);
            r += qsa_dpp_xor_f32<1>(r);
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (is_tail && s_nkv[qi] % R != 0) score += 1e9f;
                scores_out[qi * max_blocks + b] = score;
                eps_out[qi * max_blocks + b] = is_tail ? 0.0f : __fmaf_ru(qcoeff[qi], kn_hi, tp::kAbs);
            }
        }
    }
}

// Generic hi16 scanner for nq = 5..8 decode queries (full-rate FP32 round-up, zero FP64).
__global__ void __launch_bounds__(SCORE_WARPS * 32)
decode_bitplane_hi16_multi_kernel(const uint16_t* __restrict__ pooled_split, const float* __restrict__ dead,
                                  const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq,
                                  int64_t max_blocks, float* __restrict__ scores_out, float* __restrict__ eps_out) {
    __shared__ float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    __shared__ float s_qcoeff[MQ];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t < nq) {
        s_nkv[t] = steps[t * kStepCount + kStepNKv];
        s_nbid[t] = steps[t * kStepCount + kStepNBid];
    }
    for (int i = t; i < nq * IDX_HEADS * IDX_DIM; i += SCORE_WARPS * 32) qs[i] = q_idx[i];
    __syncthreads();
    if (warp < nq) {
        float sum_n = 0.0f;
        bool q_fin = true;
        const float* qp = qs + warp * IDX_HEADS * IDX_DIM + lane * 4;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qp + h * IDX_DIM);
            q_fin = q_fin && isfinite(q4.x) && isfinite(q4.y) && isfinite(q4.z) && isfinite(q4.w);
            float sq = __fadd_ru(__fadd_ru(__fmul_ru(q4.x, q4.x), __fmul_ru(q4.y, q4.y)),
                                 __fadd_ru(__fmul_ru(q4.z, q4.z), __fmul_ru(q4.w, q4.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq = __fadd_ru(sq, __shfl_xor_sync(0xffffffffu, sq, o));
            sum_n = __fadd_ru(sum_n, __fsqrt_ru(sq));
        }
        const bool all_qfin = __all_sync(0xffffffffu, q_fin);
        if (lane == 0) {
            float qc = all_qfin ? __fmul_ru(sum_n, P9_BP_COEFF_F) : tp_inf();
            if (!(qc <= FLT_MAX)) qc = tp_inf();
            s_qcoeff[warp] = qc;
        }
    }
    __syncthreads();
    int64_t top = 0;
    for (int qi = 0; qi < nq; ++qi) top = s_nbid[qi] > top ? s_nbid[qi] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= top && b < max_blocks; b += wstride) {
        const uint2 h2 = reinterpret_cast<const uint2*>(pooled_split + b * (2 * IDX_DIM))[lane];
        const uint32_t h0 = h2.x & 0xffffu, h1 = h2.x >> 16;
        const uint32_t h2w = h2.y & 0xffffu, h3 = h2.y >> 16;
        const bool h_fin = ((h0 & 0x7f80u) != 0x7f80u) && ((h1 & 0x7f80u) != 0x7f80u) &&
                           ((h2w & 0x7f80u) != 0x7f80u) && ((h3 & 0x7f80u) != 0x7f80u);
        const bool all_hfin = __all_sync(0xffffffffu, h_fin);
        const float4 khi = make_float4(__uint_as_float(h0 << 16), __uint_as_float(h1 << 16),
                                       __uint_as_float(h2w << 16), __uint_as_float(h3 << 16));
        float ksq = __fadd_ru(__fadd_ru(__fmul_ru(khi.x, khi.x), __fmul_ru(khi.y, khi.y)),
                              __fadd_ru(__fmul_ru(khi.z, khi.z), __fmul_ru(khi.w, khi.w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ksq = __fadd_ru(ksq, __shfl_xor_sync(0xffffffffu, ksq, o));
        const float kn_hi = all_hfin ? __fsqrt_ru(ksq) : tp_inf();
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const bool is_tail = (b == n_bid);
            const float4 k4 = is_tail ? kd : khi;
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                d = qsa_warp_sum32(d);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (is_tail && s_nkv[qi] % R != 0) score += 1e9f;
                scores_out[qi * max_blocks + b] = score;
                eps_out[qi * max_blocks + b] = is_tail ? 0.0f : __fmaf_ru(s_qcoeff[qi], kn_hi, tp::kAbs);
            }
        }
    }
}

// Pass 2 of bit-plane decode on sm_90+/sm_120: 8-CTA Thread Block Cluster (256 warps/query!).
// Finds [T_lo, T_hi] in SMEM+DSMEM, reconstructs exact FP32 (hi16<<16)|lo16 ONLY for <2% local borderline blocks
// across 256 warps in parallel, and emits 0-ULP bit-identical sorted IDs directly!
__global__ void __launch_bounds__(CL_T)
decode_bitplane_cluster_kernel(const uint16_t* __restrict__ pooled_split, const float* __restrict__ q_idx,
                               const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap,
                               const float* __restrict__ scores_hi, const float* __restrict__ eps_buf,
                               int32_t* __restrict__ ids) {
#if SLENDER_SEL_CLUSTER
    extern __shared__ uint32_t dsm[];                    // [0..per-1]: lo_keys (reused as final keys), [per..2*per-1]: hi_keys (reused as border idx)
    __shared__ __align__(16) int hin[2][CL_N][256];      // 16,384 B
    __shared__ __align__(16) int hloc[2][256];           //  2,048 B
    __shared__ float sQ[IDX_HEADS * IDX_DIM];            //  2,048 B
    __shared__ unsigned long long cnt[CL_N];
    __shared__ unsigned long long s_warp[33];
    __shared__ uint32_t s_prefix;
    __shared__ int s_above, s_nbord, s_bad, s_bad_all[CL_N];
    const unsigned rank = cl_rank();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    cl_arrive_relaxed();
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {
        for (int64_t j = (int64_t) rank * CL_T + t; j < n_kv; j += (int64_t) CL_N * CL_T) out[j] = (int32_t) j;
        return;
    }
    const int wtail = (int) (n_kv - n_bid * R);
    const int64_t nbe = n_bid + (wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + CL_N - 1) / CL_N;
    const int64_t lo = (int64_t) rank * per < nbe ? (int64_t) rank * per : nbe;
    const int64_t hi = lo + per < nbe ? lo + per : nbe;
    const int n = (int) (hi - lo);
    const int tail_i = (wtail > 0 && n_bid >= lo && n_bid < hi) ? (int) (n_bid - lo) : -1;
    uint32_t* lo_keys = dsm;
    uint32_t* hi_keys = dsm + per;

    const float* sc = scores_hi + qi * max_blocks + lo;
    const float* ep = eps_buf + qi * max_blocks + lo;
    if (t == 0) { s_bad = 0; s_nbord = 0; }
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += CL_T) sQ[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    for (int i = t; i < 2 * 256; i += CL_T) (&hloc[0][0])[i] = 0;
    __syncthreads();

    bool my_bad = false;
    for (int i = t; i < n; i += CL_T) {
        const float s = sc[i];
        if (i == tail_i) {
            const uint32_t tk = order_key(s);
            lo_keys[i] = tk;
            hi_keys[i] = tk;
        } else {
            const float e = ep[i];
            if (!(e <= tp::kMaxEps) || !(fabsf(s) <= FLT_MAX)) my_bad = true;
            lo_keys[i] = order_key(__fsub_rd(s, e));
            hi_keys[i] = order_key(__fadd_ru(s, e));
        }
    }
    if (__any_sync(0xffffffffu, my_bad) && lane == 0) atomicOr(&s_bad, 1);
    __syncthreads();
    cl_wait();
    if (t < CL_N) *cl_map(&s_bad_all[rank], (unsigned) t) = s_bad;
    cl_arrive();
    cl_wait();
    int any_bad = 0;
#pragma unroll
    for (int r = 0; r < CL_N; ++r) any_bad |= s_bad_all[r];

    auto cluster_radix_thr = [&](const uint32_t* kbuf, int n_passes, int& out_above) -> uint32_t {
        uint32_t prefix = 0;
        int above = 0;
        for (int pass = 0; pass < n_passes; ++pass) {
            const int shift = 24 - 8 * pass;
            const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
            int* hl = hloc[pass & 1];
            for (int i0 = 0; i0 < n; i0 += CL_T) {
                const int i = i0 + t;
                int bin = -1;
                if (i < n) {
                    const uint32_t k = kbuf[i];
                    if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255);
                }
                const unsigned same = __match_any_sync(0xffffffffu, bin);
                if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same) * R);
                if (bin >= 0 && i == tail_i) atomicAdd(&hl[bin], wtail - R);
            }
            __syncthreads();
            for (int i = t; i < CL_N * 64; i += CL_T) {
                const int dst = i >> 6, c = i & 63;
                *cl_map(reinterpret_cast<int4*>(&hin[pass & 1][rank][0]) + c, (unsigned) dst) =
                    reinterpret_cast<const int4*>(hl)[c];
            }
            for (int i = t; i < 256; i += CL_T) hloc[(pass + 1) & 1][i] = 0;
            cl_arrive();
            cl_wait();
            if (warp == 0) {
                const int need = (int) width - above;
                int tot[8], part = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = 255 - 8 * lane - k;
                    int v = 0;
#pragma unroll
                    for (int r = 0; r < CL_N; ++r) v += hin[pass & 1][r][d];
                    tot[k] = v;
                    part += v;
                }
                int incl = part;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += y;
                }
                const int excl = incl - part;
                const unsigned hit = __ballot_sync(0xffffffffu, excl < need && incl >= need);
                const int who = hit ? __ffs(hit) - 1 : 31;
                if (lane == who) {
                    int acc = excl, k = 0;
                    for (; k < 7; ++k) {
                        if (acc + tot[k] >= need) break;
                        acc += tot[k];
                    }
                    s_prefix = prefix | ((uint32_t) (255 - 8 * lane - k) << shift);
                    s_above = above + acc;
                }
            }
            __syncthreads();
            prefix = s_prefix;
            above = s_above;
        }
        out_above = above;
        return prefix;
    };

    if (!any_bad) {
        int dummy_a = 0;
        // 2-pass (top 16-bit = BF16/2^-7 granularity) certified [T_lo, T_hi] cuts 12 -> 8 cluster passes (0-ULP exact!).
        const uint32_t T_lo = cluster_radix_thr(lo_keys, 2, dummy_a);            // low 16 bits = 0x0000 -> rounded DOWN <= T_true
        const uint32_t T_hi = cluster_radix_thr(hi_keys, 2, dummy_a) | 0xffffu;  // low 16 bits = 0xffff -> rounded UP   >= T_true
        // Classify local blocks: certified-IN -> 0xffffffffu, certified-OUT -> 0u, borderline -> list in hi_keys[]!
        // Store classification first into registers/in-place safely: read both lo_k & hi_k before mutating hi_keys.
        for (int i = t; i < n; i += CL_T) {
            if (i == tail_i) continue;
            const uint32_t lk = lo_keys[i], hk = hi_keys[i];
            if (lk > T_hi) lo_keys[i] = 0xffffffffu;
            else if (hk < T_lo) lo_keys[i] = 0u;
            else lo_keys[i] = 0xfffffffeu;   // sentinel: borderline!
        }
        __syncthreads();
        for (int i = t; i < n; i += CL_T) {
            if (i != tail_i && lo_keys[i] == 0xfffffffeu) {
                const int pos = atomicAdd(&s_nbord, 1);
                hi_keys[pos] = (uint32_t) i;
            }
        }
        __syncthreads();
        const int nbord = s_nbord;
        // 32 warps/CTA x 8 CTAs = 256 warps reconstruct exact FP32 ONLY for borderline blocks!
        for (int j = warp; j < nbord; j += CL_T / 32) {
            const int idx = (int) hi_keys[j];
            const float s_ex = p9_exact_fp32_from_bitplane_warp(pooled_split, lo + idx, sQ, lane);
            if (lane == 0) lo_keys[idx] = order_key(s_ex);
        }
    } else {
        // Non-finite fallback: reconstruct all local blocks exact FP32 across 256 warps.
        for (int idx = warp; idx < n; idx += CL_T / 32) {
            if (idx == tail_i) continue;
            const float s_ex = p9_exact_fp32_from_bitplane_warp(pooled_split, lo + idx, sQ, lane);
            if (lane == 0) lo_keys[idx] = order_key(s_ex);
        }
    }
    __syncthreads();

    // Final exact 4-pass cluster radix select + ascending emit on lo_keys[] (0-ULP identical to block_topk_cluster_kernel!).
    int above = 0;
    const uint32_t thr = cluster_radix_thr(lo_keys, 4, above);
    const int64_t eq_budget = width - above;
    int seg = (n + CL_T - 1) / CL_T;
    if ((seg & 1) == 0 && seg > 0) ++seg;
    const int s0 = t * seg < n ? t * seg : n, s1 = s0 + seg < n ? s0 + seg : n;
    uint32_t gt = 0, eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = lo_keys[i], w = i == tail_i ? (uint32_t) wtail : (uint32_t) R;
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), s_warp, cta);
    if (t < CL_N) *cl_map(&cnt[rank], (unsigned) t) = cta;
    cl_arrive();
    cl_wait();
    int64_t gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int64_t) (cnt[r] & 0xffffffffu);
        eq_off += (int64_t) (cnt[r] >> 32);
    }
    const int64_t eq_before = eq_off + (int64_t) (before >> 32);
    int64_t wpos = gt_off + (int64_t) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int64_t eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = lo_keys[i];
        const int w = i == tail_i ? wtail : R;
        const int64_t b = lo + i;
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
#else
    (void) pooled_split; (void) q_idx; (void) steps; (void) max_blocks; (void) cap;
    (void) scores_hi; (void) eps_buf; (void) ids;
    __trap();
#endif
}

// Non-cluster fallback for sm_80/sm_86/sm_89 (uses fast 1-pass rpart_select_fast, zero 4-pass radix selects!).
__global__ void __launch_bounds__(RPART_T, 3)
decode_bitplane_rescore_emit_kernel(const uint16_t* __restrict__ pooled_split, const float* __restrict__ q_idx,
                                    const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap,
                                    const float* __restrict__ scores_hi, const float* __restrict__ eps_buf,
                                    int32_t* __restrict__ ids) {
    __shared__ SmemP9Emit m;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += RPART_T) out[j] = j;
        return;
    }
    const int w_tail = n_kv - n_bid * R;
    const int K_full = (width + R - 1) / R;
    const int K_min = (width - w_tail + R - 1) / R;
    const float* sc = scores_hi + qi * max_blocks;
    const float* ep = eps_buf + qi * max_blocks;
    const float tail_score = w_tail > 0 ? sc[n_bid] : 0.0f;

    auto min_sel = [&](int K_n) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += RPART_T) {
            const uint64_t v = m.sel[i];
            if (v < mn) mn = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    if (tid == 0) m.misc[0] = 0;
    __syncthreads();
    bool any_bad = false;
    {
        const int p0 = n_bid < RPART_PART ? n_bid : RPART_PART;
        uint64_t keys[RPART_ITEMS];
#pragma unroll
        for (int j = 0; j < RPART_ITEMS; ++j) {
            const int i = j * RPART_T + tid;
            if (i < p0) {
                const float s = __ldg(sc + i), e = __ldg(ep + i);
                if (!(e <= tp::kMaxEps) || !(fabsf(s) <= FLT_MAX)) { any_bad = true; keys[j] = 0ull; }
                else keys[j] = rpart_key(__fsub_rd(s, e), i);
            } else keys[j] = 0ull;
        }
        if (__any_sync(0xffffffffu, any_bad) && lane == 0) atomicOr(&m.misc[0], 1);
        __syncthreads();
        if (m.misc[0] == 0) {
            rpart_select_fast(keys, p0, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            __syncthreads();
        }
    }
    if (m.misc[0] == 0 && n_bid > RPART_PART) {
        uint64_t kth_min = min_sel(K_full);
        int cand_cnt = 0;
        auto flush_cand = [&]() {
            if (cand_cnt == 0) return;
            const int total_m = K_full + cand_cnt;
            uint64_t mkeys[7];
#pragma unroll
            for (int j = 0; j < 7; ++j) {
                const int idx = j * RPART_T + tid;
                if (idx < K_full) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = m.u.cand[idx - K_full];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            rpart_select_fast(mkeys, total_m, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            __syncthreads();
            kth_min = min_sel(K_full);
            cand_cnt = 0;
        };
        for (int base_b = RPART_PART; base_b < n_bid; base_b += RPART_PART) {
            const int pcnt = (n_bid - base_b) < RPART_PART ? (n_bid - base_b) : RPART_PART;
            uint64_t keys[RPART_ITEMS];
            uint32_t surv_mask = 0u;
#pragma unroll
            for (int j = 0; j < RPART_ITEMS; ++j) {
                const int i = j * RPART_T + tid;
                if (i < pcnt) {
                    const int b = base_b + i;
                    const float s = __ldg(sc + b), e = __ldg(ep + b);
                    if (!(e <= tp::kMaxEps) || !(fabsf(s) <= FLT_MAX)) { any_bad = true; keys[j] = 0ull; }
                    else {
                        const uint64_t k = rpart_key(__fsub_rd(s, e), b);
                        keys[j] = k;
                        if (k > kth_min) surv_mask |= (1u << j);
                    }
                } else keys[j] = 0ull;
            }
            if (__any_sync(0xffffffffu, any_bad) && lane == 0) atomicOr(&m.misc[0], 1);
            __syncthreads();
            if (m.misc[0] != 0) break;
            int n_surv = 0;
            const int pos = rpart_excl_scan(__popc(surv_mask), m.rp.scan_w, n_surv);
            if (n_surv == 0) continue;
            if (n_surv <= RPART_CAND) {
                if (cand_cnt + n_surv > RPART_CAND) flush_cand();
                int wp = cand_cnt + pos;
#pragma unroll
                for (int j = 0; j < RPART_ITEMS; ++j)
                    if (surv_mask & (1u << j)) m.u.cand[wp++] = keys[j];
                cand_cnt += n_surv;
                __syncthreads();
                if (cand_cnt >= RPART_KMAX) flush_cand();
            } else {
                flush_cand();
                rpart_select_fast(keys, pcnt, K_full, m.rp, [&](int r, uint64_t k) { m.u.cand[r] = k; });
                cand_cnt = K_full;
                __syncthreads();
                flush_cand();
            }
        }
        if (m.misc[0] == 0) flush_cand();
    }

    int n_cand = 0;
    if (m.misc[0] == 0) {
        const uint32_t T_lo_key = (uint32_t) (min_sel(K_full) >> 32);
        for (int b0 = 0; b0 < n_bid; b0 += RPART_T) {
            const int b = b0 + tid;
            bool keep = false;
            uint32_t lk = 0u, hk = 0u;
            if (b < n_bid) {
                const float s = __ldg(sc + b), e = __ldg(ep + b);
                hk = order_key(__fadd_ru(s, e));
                if (hk >= T_lo_key) { lk = order_key(__fsub_rd(s, e)); keep = true; }
            }
            int add = 0;
            const int pos = rpart_excl_scan(keep ? 1 : 0, m.rp.scan_w, add);
            if (n_cand + add > P9_CAND_CAP) { if (tid == 0) m.misc[0] = 1; __syncthreads(); break; }
            if (keep) { m.u.sc.blk[n_cand + pos] = b; m.u.sc.lo_k[n_cand + pos] = lk; m.u.sc.hi_k[n_cand + pos] = hk; }
            n_cand += add;
        }
        __syncthreads();
    }

    if (m.misc[0] != 0) {
        const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
        for (int i = tid; i < IDX_HEADS * IDX_DIM; i += RPART_T) m.u.fb.sQ[i] = qsrc[i];
        __syncthreads();
        int cur_k = 0;
        for (int b0 = 0; b0 < n_bid; b0 += 512) {
            const int cnt = (n_bid - b0) < 512 ? (n_bid - b0) : 512;
            for (int j = warp; j < cnt; j += 8) {
                const float sc_e = p9_exact_fp32_from_bitplane_warp(pooled_split, (int64_t) (b0 + j), m.u.fb.sQ, lane);
                if (lane == 0) m.u.fb.chunk[j] = rpart_key(sc_e, b0 + j);
            }
            __syncthreads();
            const int total_m = cur_k + cnt;
            uint64_t mkeys[5];
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int idx = j * RPART_T + tid;
                if (idx < cur_k) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = m.u.fb.chunk[idx - cur_k];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            const int take = total_m < K_full ? total_m : K_full;
            rpart_select_fast(mkeys, total_m, take, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            cur_k = take;
            __syncthreads();
        }
        p9_combine_and_emit(m, 0, cur_k, width, n_bid, w_tail, tail_score, width, out);
        return;
    }

    uint32_t lo_r[5], hi_r[5];
    int32_t blk_r[5];
    uint64_t hkeys[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int idx = j * RPART_T + tid;
        if (idx < n_cand) {
            blk_r[j] = m.u.sc.blk[idx]; lo_r[j] = m.u.sc.lo_k[idx]; hi_r[j] = m.u.sc.hi_k[idx];
            hkeys[j] = ((uint64_t) hi_r[j] << 32) | (uint32_t) (0xffffffffu - (uint32_t) blk_r[j]);
        } else { blk_r[j] = -1; lo_r[j] = 0u; hi_r[j] = 0u; hkeys[j] = 0ull; }
    }
    __syncthreads();
    rpart_select_fast(hkeys, n_cand, K_min, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
    __syncthreads();
    const uint32_t T_hi_key = (uint32_t) (min_sel(K_min) >> 32);

    uint32_t in_mask = 0u, bd_mask = 0u;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (blk_r[j] < 0) continue;
        if (lo_r[j] > T_hi_key) in_mask |= (1u << j);
        else bd_mask |= (1u << j);
    }
    int tot_packed = 0;
    const int rank = rpart_excl_scan((__popc(in_mask) << 16) + __popc(bd_mask), m.rp.scan_w, tot_packed);
    const int n_cert_in = tot_packed >> 16;
    const int n_border = tot_packed & 65535;
    int pi = rank >> 16, pb = rank & 65535;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (in_mask & (1u << j)) m.cert_in[pi++] = blk_r[j];
        if (bd_mask & (1u << j)) m.u.res.border_blk[pb++] = blk_r[j];
    }
    const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
    for (int i = tid; i < IDX_HEADS * IDX_DIM; i += RPART_T) m.u.res.sQ[i] = qsrc[i];
    __syncthreads();
    for (int j = warp; j < n_border; j += 8) {
        const int blk = m.u.res.border_blk[j];
        const float sc_e = p9_exact_fp32_from_bitplane_warp(pooled_split, (int64_t) blk, m.u.res.sQ, lane);
        if (lane == 0) m.u.res.border_key[j] = rpart_key(sc_e, blk);
    }
    __syncthreads();
    const int rem_width = width - n_cert_in * R;
    const int K_rem = (rem_width + R - 1) / R;
    const int K_have = n_border < K_rem ? n_border : K_rem;
    if (K_have > 0) {
        uint64_t bkeys[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int idx = j * RPART_T + tid;
            bkeys[j] = idx < n_border ? m.u.res.border_key[idx] : 0ull;
        }
        __syncthreads();
        rpart_select_fast(bkeys, n_border, K_have, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }
    p9_combine_and_emit(m, n_cert_in, K_have, rem_width, n_bid, w_tail, tail_score, width, out);
}

bool p9_1pass_device_ok() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        const char* w = std::getenv("SLENDER_QSA_WARP");
        const int cc = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 7 : slender::cc_major_of(major);
        cudaFuncAttributes fa{};
        good = good && cc >= 8 &&
               cudaFuncGetAttributes(&fa, qsa_p9_score1_f16_packed_kernel) == cudaSuccess && fa.binaryVersion >= 80;
        if (good) {
            (void) cudaFuncSetAttribute(qsa_p9_score1_f16_packed_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(qsa_p9_fused_select_rescore_emit_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(qsa_p9_fused_select_rescore_emit_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(qsa_p9_imma_score_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(qsa_p9_imma_score_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(qsa_p9_imma_score_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(qsa_p9_imma_seed_compact_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(qsa_p9_imma_pass2_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(qsa_p9_imma_pass2_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        cudaGetLastError();
        ok[dev] = good ? 1 : 2;
    }
    return ok[dev] == 1;
}

// Pillar L02: Universal sm_80+ 2-Launch Bitplane Decode (Multi-CTA Launch 1 + 1024-thread Launch 2).
template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
decode_bitplane_hi16_hist_rows_kernel(const uint16_t* pooled_split_, const float* dead_, const float* q_idx_,
                                      const int32_t* steps_, int nq, int64_t max_blocks,
                                      float* scores_out_, float* eps_out_, int32_t* d_hist_) {
    pdl_wait();
    const uint16_t* SLENDER_PDL_RESTRICT pooled_split = pooled_split_;
    const float* SLENDER_PDL_RESTRICT dead = dead_;
    const float* SLENDER_PDL_RESTRICT q_idx = q_idx_;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;
    float* SLENDER_PDL_RESTRICT scores_out = scores_out_;
    float* SLENDER_PDL_RESTRICT eps_out = eps_out_;
    int32_t* SLENDER_PDL_RESTRICT d_hist = d_hist_;

    __shared__ int64_t s_nkv[NQ], s_nbid[NQ], s_width[NQ];
    __shared__ int s_hlo[NQ][L02_HIST_BINS];
    __shared__ int s_hhi[NQ][L02_HIST_BINS];
    __shared__ int s_bad[NQ];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
        s_width[tid] = steps[tid * kStepCount + kStepWidth];
        s_bad[tid] = 0;
    }
    __syncthreads();
    int64_t top = -1;
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (qi < nq && s_nkv[qi] > s_width[qi] && s_nbid[qi] > top) top = s_nbid[qi];
    }
    if (top < 0 || (int64_t) blockIdx.x * SCORE_WARPS > top) {
        pdl_trigger();
        return;
    }
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (qi < nq && s_nkv[qi] > s_width[qi]) {
            for (int i = tid; i < L02_HIST_BINS; i += SCORE_WARPS * 32) {
                s_hlo[qi][i] = 0;
                s_hhi[qi][i] = 0;
            }
        }
    }
    __syncthreads();

    float4 qr[NQ][IDX_HEADS];
    float qcoeff[NQ];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        float sum_n = 0.0f;
        bool q_fin = true;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = (qi < nq && s_nkv[qi] > s_width[qi])
                                  ? *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
            qr[qi][h] = q4;
            q_fin = q_fin && isfinite(q4.x) && isfinite(q4.y) && isfinite(q4.z) && isfinite(q4.w);
            float sq = __fadd_ru(__fadd_ru(__fmul_ru(q4.x, q4.x), __fmul_ru(q4.y, q4.y)),
                                 __fadd_ru(__fmul_ru(q4.z, q4.z), __fmul_ru(q4.w, q4.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq = __fadd_ru(sq, __shfl_xor_sync(0xffffffffu, sq, o));
            sum_n = __fadd_ru(sum_n, __fsqrt_ru(sq));
        }
        const bool all_qfin = __all_sync(0xffffffffu, q_fin);
        float qc = all_qfin ? __fmul_ru(sum_n, P9_BP_COEFF_F) : tp_inf();
        if (!(qc <= FLT_MAX)) qc = tp_inf();
        qcoeff[qi] = qc;
    }

    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= top && b < max_blocks; b += wstride) {
        const uint2* hp = reinterpret_cast<const uint2*>(pooled_split + b * (2 * IDX_DIM)) + lane;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint2 h2 = __ldcs(hp);
#else
        const uint2 h2 = *hp;
#endif
        const uint32_t h0 = h2.x & 0xffffu, h1 = h2.x >> 16;
        const uint32_t h2w = h2.y & 0xffffu, h3 = h2.y >> 16;
        const bool h_fin = ((h0 & 0x7f80u) != 0x7f80u) && ((h1 & 0x7f80u) != 0x7f80u) &&
                           ((h2w & 0x7f80u) != 0x7f80u) && ((h3 & 0x7f80u) != 0x7f80u);
        const bool all_hfin = __all_sync(0xffffffffu, h_fin);
        const float4 khi = make_float4(__uint_as_float(h0 << 16), __uint_as_float(h1 << 16),
                                       __uint_as_float(h2w << 16), __uint_as_float(h3 << 16));
        float ksq = __fadd_ru(__fadd_ru(__fmul_ru(khi.x, khi.x), __fmul_ru(khi.y, khi.y)),
                              __fadd_ru(__fmul_ru(khi.z, khi.z), __fmul_ru(khi.w, khi.w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ksq = __fadd_ru(ksq, __shfl_xor_sync(0xffffffffu, ksq, o));
        const float kn_hi = all_hfin ? __fsqrt_ru(ksq) : tp_inf();

#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            if (s_nkv[qi] <= s_width[qi]) continue;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const bool is_tail = (b == n_bid);
            const float4 k4 = is_tail ? kd : khi;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + qsa_dpp_xor_f32<16>(hi16 ? d[i] : d[i + 2]);
            float r = (hi8 ? r2[1] : r2[0]) + qsa_dpp_xor_f32<8>(hi8 ? r2[0] : r2[1]);
            r += qsa_dpp_xor_f32<4>(r);
            r += qsa_dpp_xor_f32<2>(r);
            r += qsa_dpp_xor_f32<1>(r);
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (is_tail && s_nkv[qi] % R != 0) score += 1e9f;
                const float eps = is_tail ? 0.0f : __fmaf_ru(qcoeff[qi], kn_hi, tp::kAbs);
                scores_out[qi * max_blocks + b] = score;
                eps_out[qi * max_blocks + b] = eps;
                if (!is_tail) {
                    if (!(eps <= tp::kMaxEps) || !(fabsf(score) <= FLT_MAX)) {
                        atomicOr(&s_bad[qi], 1);
                    } else {
                        const uint32_t lk = order_key(__fsub_rd(score, eps));
                        const uint32_t hk = order_key(__fadd_ru(score, eps));
                        atomicAdd(&s_hlo[qi][l02_hist_bin(lk)], 1);
                        atomicAdd(&s_hhi[qi][l02_hist_bin(hk)], 1);
                    }
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        if (qi < nq && s_nkv[qi] > s_width[qi]) {
            int32_t* gh = d_hist + qi * L02_HIST_STRIDE;
            for (int i = tid; i < L02_HIST_BINS; i += SCORE_WARPS * 32) {
                const int vlo = s_hlo[qi][i];
                const int vhi = s_hhi[qi][i];
                if (vlo != 0) atomicAdd(&gh[i], vlo);
                if (vhi != 0) atomicAdd(&gh[L02_HIST_BINS + i], vhi);
            }
            if (tid == 0 && s_bad[qi] != 0) atomicOr(&gh[2 * L02_HIST_BINS], 1);
        }
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(SCORE_WARPS * 32)
decode_bitplane_hi16_hist_multi_kernel(const uint16_t* pooled_split_, const float* dead_, const float* q_idx_,
                                       const int32_t* steps_, int64_t max_blocks,
                                       float* scores_out_, float* eps_out_, int32_t* d_hist_) {
    pdl_wait();
    const uint16_t* SLENDER_PDL_RESTRICT pooled_split = pooled_split_;
    const float* SLENDER_PDL_RESTRICT dead = dead_;
    const float* SLENDER_PDL_RESTRICT q_idx = q_idx_;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;
    float* SLENDER_PDL_RESTRICT scores_out = scores_out_;
    float* SLENDER_PDL_RESTRICT eps_out = eps_out_;
    int32_t* SLENDER_PDL_RESTRICT d_hist = d_hist_;

    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width || (int64_t) blockIdx.x * SCORE_WARPS > n_bid) {
        pdl_trigger();
        return;
    }
    __shared__ int s_hlo[L02_HIST_BINS];
    __shared__ int s_hhi[L02_HIST_BINS];
    __shared__ int s_bad;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < L02_HIST_BINS; i += SCORE_WARPS * 32) {
        s_hlo[i] = 0;
        s_hhi[i] = 0;
    }
    if (tid == 0) s_bad = 0;
    __syncthreads();

    float4 qr[IDX_HEADS];
    float sum_n = 0.0f;
    bool q_fin = true;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4);
        qr[h] = q4;
        q_fin = q_fin && isfinite(q4.x) && isfinite(q4.y) && isfinite(q4.z) && isfinite(q4.w);
        float sq = __fadd_ru(__fadd_ru(__fmul_ru(q4.x, q4.x), __fmul_ru(q4.y, q4.y)),
                             __fadd_ru(__fmul_ru(q4.z, q4.z), __fmul_ru(q4.w, q4.w)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq = __fadd_ru(sq, __shfl_xor_sync(0xffffffffu, sq, o));
        sum_n = __fadd_ru(sum_n, __fsqrt_ru(sq));
    }
    const bool all_qfin = __all_sync(0xffffffffu, q_fin);
    float qcoeff = all_qfin ? __fmul_ru(sum_n, P9_BP_COEFF_F) : tp_inf();
    if (!(qcoeff <= FLT_MAX)) qcoeff = tp_inf();

    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    float* out_s = scores_out + qi * max_blocks;
    float* out_e = eps_out + qi * max_blocks;

    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= n_bid && b < max_blocks; b += wstride) {
        const bool is_tail = (b == n_bid);
        float4 k4 = kd;
        float kn_hi = 0.0f;
        if (!is_tail) {
            const uint2* hp = reinterpret_cast<const uint2*>(pooled_split + b * (2 * IDX_DIM)) + lane;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint2 h2 = __ldcs(hp);
#else
            const uint2 h2 = *hp;
#endif
            const uint32_t h0 = h2.x & 0xffffu, h1 = h2.x >> 16;
            const uint32_t h2w = h2.y & 0xffffu, h3 = h2.y >> 16;
            const bool h_fin = ((h0 & 0x7f80u) != 0x7f80u) && ((h1 & 0x7f80u) != 0x7f80u) &&
                               ((h2w & 0x7f80u) != 0x7f80u) && ((h3 & 0x7f80u) != 0x7f80u);
            const bool all_hfin = __all_sync(0xffffffffu, h_fin);
            k4 = make_float4(__uint_as_float(h0 << 16), __uint_as_float(h1 << 16),
                             __uint_as_float(h2w << 16), __uint_as_float(h3 << 16));
            float ksq = __fadd_ru(__fadd_ru(__fmul_ru(k4.x, k4.x), __fmul_ru(k4.y, k4.y)),
                                  __fadd_ru(__fmul_ru(k4.z, k4.z), __fmul_ru(k4.w, k4.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ksq = __fadd_ru(ksq, __shfl_xor_sync(0xffffffffu, ksq, o));
            kn_hi = all_hfin ? __fsqrt_ru(ksq) : tp_inf();
        }
        float d[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = qr[h];
            d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        }
        float r2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            r2[i] = (hi16 ? d[i + 2] : d[i]) + qsa_dpp_xor_f32<16>(hi16 ? d[i] : d[i + 2]);
        float r = (hi8 ? r2[1] : r2[0]) + qsa_dpp_xor_f32<8>(hi8 ? r2[0] : r2[1]);
        r += qsa_dpp_xor_f32<4>(r);
        r += qsa_dpp_xor_f32<2>(r);
        r += qsa_dpp_xor_f32<1>(r);
        const float s1 = __shfl_sync(0xffffffffu, r, 8);
        const float s2 = __shfl_sync(0xffffffffu, r, 16);
        const float s3 = __shfl_sync(0xffffffffu, r, 24);
        if (lane == 0) {
            float score = 0.0f;
            score += r > 0.0f ? r : 0.0f;
            score += s1 > 0.0f ? s1 : 0.0f;
            score += s2 > 0.0f ? s2 : 0.0f;
            score += s3 > 0.0f ? s3 : 0.0f;
            if (is_tail && n_kv % R != 0) score += 1e9f;
            const float eps = is_tail ? 0.0f : __fmaf_ru(qcoeff, kn_hi, tp::kAbs);
            out_s[b] = score;
            out_e[b] = eps;
            if (!is_tail) {
                if (!(eps <= tp::kMaxEps) || !(fabsf(score) <= FLT_MAX)) {
                    atomicOr(&s_bad, 1);
                } else {
                    const uint32_t lk = order_key(__fsub_rd(score, eps));
                    const uint32_t hk = order_key(__fadd_ru(score, eps));
                    atomicAdd(&s_hlo[l02_hist_bin(lk)], 1);
                    atomicAdd(&s_hhi[l02_hist_bin(hk)], 1);
                }
            }
        }
    }
    __syncthreads();
    int32_t* gh = d_hist + qi * L02_HIST_STRIDE;
    for (int i = tid; i < L02_HIST_BINS; i += SCORE_WARPS * 32) {
        const int vlo = s_hlo[i], vhi = s_hhi[i];
        if (vlo != 0) atomicAdd(&gh[i], vlo);
        if (vhi != 0) atomicAdd(&gh[L02_HIST_BINS + i], vhi);
    }
    if (tid == 0 && s_bad != 0) atomicOr(&gh[2 * L02_HIST_BINS], 1);
    pdl_trigger();
}

struct __align__(16) SmemBpDecode2L {
    uint64_t sel[RPART_KMAX];      // 4,104 B
    int32_t cert_in[RPART_KMAX];   // 2,052 B
    int wsum[33];                  //   132 B
    uint64_t wmin[32];             //   256 B
    int meta[12];                  //    48 B
    uint64_t r64[4];               //    32 B (keeps union 16-byte aligned for float4 sQ loads!)
    union {
        int hist[L02_HIST_BINS];   // 4,096 B
        struct {
            __align__(16) float sQ[IDX_HEADS * IDX_DIM];  //  2,048 B (16-byte aligned for float4 LDS.128!)
            uint64_t border_key[L02_BORDER_CAP];          // 16,384 B
            int32_t border_blk[L02_BORDER_CAP];           //  8,192 B
            int rhist[256];                               //  1,024 B
            uint64_t ties[256];                           //  2,048 B
            uint32_t diff[64];                            //    256 B
        } bp;
        uint32_t bits[L02_WIN_WORDS];                     // 16,384 B
    } u;
};

__global__ void __launch_bounds__(1024)
decode_bitplane_l2_resolve_emit_kernel(const uint16_t* pooled_split_, const float* q_idx_,
                                       const int32_t* steps_, int64_t max_blocks, int64_t cap,
                                       const float* scores_hi_, const float* eps_buf_, int32_t* d_hist_,
                                       int32_t* ids_) {
    pdl_wait();
    const uint16_t* SLENDER_PDL_RESTRICT pooled_split = pooled_split_;
    const float* SLENDER_PDL_RESTRICT q_idx = q_idx_;
    const int32_t* SLENDER_PDL_RESTRICT steps = steps_;
    const float* SLENDER_PDL_RESTRICT scores_hi = scores_hi_;
    const float* SLENDER_PDL_RESTRICT eps_buf = eps_buf_;
    int32_t* SLENDER_PDL_RESTRICT d_hist = d_hist_;
    int32_t* SLENDER_PDL_RESTRICT ids = ids_;

    __shared__ SmemBpDecode2L m;
    const int64_t qi = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int32_t* gh = d_hist + qi * L02_HIST_STRIDE;
    const int my_hlo = gh[tid];
    const int my_hhi = gh[L02_HIST_BINS + tid];
    if (my_hlo != 0) gh[tid] = 0;
    if (my_hhi != 0) gh[L02_HIST_BINS + tid] = 0;
    if (tid == 0) {
        const int bf = gh[2 * L02_HIST_BINS];
        if (bf != 0) gh[2 * L02_HIST_BINS] = 0;
        m.meta[8] = bf;   // any_bad
    }

    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += 1024) out[j] = j;
        pdl_trigger();
        return;
    }

    const int w_tail = n_kv - n_bid * R;
    const int K_full = (width + R - 1) / R;
    const int K_have = n_bid < K_full ? n_bid : K_full;
    const int K_min_raw = (width - w_tail + R - 1) / R;
    const int K_min = n_bid < K_min_raw ? n_bid : K_min_raw;
    const float* sc = scores_hi + qi * max_blocks;
    const float* ep = eps_buf + qi * max_blocks;
    const float tail_score = w_tail > 0 ? __ldg(sc + n_bid) : 0.0f;

    if (tid < 8) m.meta[tid] = 0;
    __syncthreads();

    int any_bad = m.meta[8];
    uint32_t T_lo_key = 0u, T_hi_key = 0xffffffffu;
    if (any_bad == 0) {
        // Find 10-bit bin_T_lo from hist_lo (rank K_have).
        m.u.hist[1023 - tid] = my_hlo;
        __syncthreads();
        const int rev_lo = m.u.hist[tid];
        int tot_lo = 0;
        const int excl_lo = l02_excl_scan1024(rev_lo, m.wsum, tot_lo);
        if (excl_lo < K_have && excl_lo + rev_lo >= K_have) m.meta[0] = 1023 - tid;
        __syncthreads();
        // Find 10-bit bin_T_hi from hist_hi (rank K_min).
        if (K_min > 0) {
            m.u.hist[1023 - tid] = my_hhi;
            __syncthreads();
            const int rev_hi = m.u.hist[tid];
            int tot_hi = 0;
            const int excl_hi = l02_excl_scan1024(rev_hi, m.wsum, tot_hi);
            if (excl_hi < K_min && excl_hi + rev_hi >= K_min) m.meta[1] = 1023 - tid;
            __syncthreads();
            T_hi_key = l02_hist_bin_hi(m.meta[1]);
        }
        T_lo_key = l02_hist_bin_lo(m.meta[0]);

        // ONE coalesced scan over L2 (scores_hi, eps) across 1024 threads to collect cert_in & border_blk.
        const uintptr_t addr_s = reinterpret_cast<uintptr_t>(sc);
        const uintptr_t addr_e = reinterpret_cast<uintptr_t>(ep);
        const bool aligned_both = ((addr_s & 15u) == (addr_e & 15u));
        auto push_bp = [&](bool valid, float s, float e, int b) {
            bool is_in = false, is_bd = false;
            if (valid) {
                const uint32_t hk = order_key(__fadd_ru(s, e));
                if (hk >= T_lo_key) {
                    const uint32_t lk = order_key(__fsub_rd(s, e));
                    if (lk > T_hi_key) is_in = true;
                    else is_bd = true;
                }
            }
            const unsigned m_in = __ballot_sync(0xffffffffu, is_in);
            if (m_in != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&m.meta[3], __popc(m_in));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_in) {
                    const int pos = base + __popc(m_in & ((1u << lane) - 1u));
                    if (pos < RPART_KMAX) m.cert_in[pos] = b;
                    else atomicOr(&m.meta[8], 1);
                }
            }
            const unsigned m_bd = __ballot_sync(0xffffffffu, is_bd);
            if (m_bd != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&m.meta[4], __popc(m_bd));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_bd) {
                    const int pos = base + __popc(m_bd & ((1u << lane) - 1u));
                    if (pos < L02_BORDER_CAP) m.u.bp.border_blk[pos] = b;
                    else atomicOr(&m.meta[8], 1);
                }
            }
        };

        if (aligned_both) {
            const int head_req = (int) (((16u - (addr_s & 15u)) & 15u) >> 2);
            const int head = head_req < n_bid ? head_req : n_bid;
            const int rem_el = n_bid - head;
            const int n_vec = rem_el >> 2;
            const int tail_rem = rem_el & 3;
            const float4* sc4 = reinterpret_cast<const float4*>(sc + head);
            const float4* ep4 = reinterpret_cast<const float4*>(ep + head);
            if (head > 0) push_bp(tid < head, tid < head ? __ldg(sc + tid) : 0.f, tid < head ? __ldg(ep + tid) : 0.f, tid);
            for (int base_v = 0; base_v < n_vec; base_v += 1024) {
                const int vi = base_v + tid;
                const bool valid = vi < n_vec;
                const float4 sv = valid ? __ldg(sc4 + vi) : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 ev = valid ? __ldg(ep4 + vi) : make_float4(0.f, 0.f, 0.f, 0.f);
                const int b0 = head + (vi << 2);
                push_bp(valid, sv.x, ev.x, b0 + 0);
                push_bp(valid, sv.y, ev.y, b0 + 1);
                push_bp(valid, sv.z, ev.z, b0 + 2);
                push_bp(valid, sv.w, ev.w, b0 + 3);
            }
            if (tail_rem > 0) {
                const int b = head + (n_vec << 2) + tid;
                push_bp(tid < tail_rem, tid < tail_rem ? __ldg(sc + b) : 0.f, tid < tail_rem ? __ldg(ep + b) : 0.f, b);
            }
        } else {
            for (int b0 = 0; b0 < n_bid; b0 += 1024) {
                const int b = b0 + tid;
                const bool valid = b < n_bid;
                push_bp(valid, valid ? __ldg(sc + b) : 0.f, valid ? __ldg(ep + b) : 0.f, b);
            }
        }
        __syncthreads();
        any_bad = m.meta[8];
    }

    const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
    if (tid < IDX_HEADS * IDX_DIM) m.u.bp.sQ[tid] = qsrc[tid];
    __syncthreads();

    if (any_bad != 0) {
        // Exact 32-warp streaming FP32 fallback (for non-finite inputs or > 2048 borderline blocks).
        int cur_k = 0;
        for (int b0 = 0; b0 < n_bid; b0 += 1024) {
            const int cnt = (n_bid - b0) < 1024 ? (n_bid - b0) : 1024;
            for (int j = warp; j < cnt; j += 32) {
                const float s_ex = p9_exact_fp32_from_bitplane_warp(pooled_split, (int64_t) (b0 + j), m.u.bp.sQ, lane);
                if (lane == 0) m.u.bp.border_key[j] = rpart_key(s_ex, b0 + j);
            }
            __syncthreads();
            const int total_m = cur_k + cnt;   // <= 513 + 1024 = 1537 <= 2048!
            uint64_t keys[2];
            keys[0] = tid < cur_k ? m.sel[tid] : (tid < total_m ? m.u.bp.border_key[tid - cur_k] : 0ull);
            const int idx1 = tid + 1024;
            keys[1] = idx1 < cur_k ? m.sel[idx1] : (idx1 < total_m ? m.u.bp.border_key[idx1 - cur_k] : 0ull);
            __syncthreads();
            const int take = total_m < K_have ? total_m : K_have;
            l02_rpart1024_select_fast<false>(keys, total_m, take, m.u.bp.rhist, m.u.bp.ties, m.u.bp.diff,
                                             m.wsum, m.wmin, m.r64, m.meta, m.sel);
            cur_k = take;
        }
        l02_combine_and_emit1024(m.sel, nullptr, 0, cur_k, width, n_bid, w_tail, tail_score, width,
                                 m.wsum, m.wmin, m.u.bits, out);
        pdl_trigger();
        return;
    }

    const int n_cert_in = m.meta[3];
    const int n_border = m.meta[4];
    // 32 warps reconstruct exact FP32 (hi16<<16)|lo16 ONLY for borderline blocks in parallel!
    for (int j = warp; j < n_border; j += 32) {
        const int blk = m.u.bp.border_blk[j];
        const float s_ex = p9_exact_fp32_from_bitplane_warp(pooled_split, (int64_t) blk, m.u.bp.sQ, lane);
        if (lane == 0) m.u.bp.border_key[j] = rpart_key(s_ex, blk);
    }
    __syncthreads();

    const int rem_width = width - n_cert_in * R;
    const int K_rem = (rem_width + R - 1) / R;
    const int K_bd_have = n_border < K_rem ? n_border : K_rem;
    if (K_bd_have > 0) {
        uint64_t keys[2];
        keys[0] = tid < n_border ? m.u.bp.border_key[tid] : 0ull;
        keys[1] = (tid + 1024) < n_border ? m.u.bp.border_key[tid + 1024] : 0ull;
        __syncthreads();
        l02_rpart1024_select_fast<false>(keys, n_border, K_bd_have, m.u.bp.rhist, m.u.bp.ties, m.u.bp.diff,
                                         m.wsum, m.wmin, m.r64, m.meta, m.sel);
    }
    l02_combine_and_emit1024(m.sel, m.cert_in, n_cert_in, K_bd_have, rem_width, n_bid, w_tail, tail_score, width,
                             m.wsum, m.wmin, m.u.bits, out);
    pdl_trigger();
}

bool p9_bp_cluster_launch(const uint16_t* pooled_split, const float* q_idx, const int32_t* steps, int64_t nq,
                          int64_t max_blocks, int64_t cap, const float* scores_hi, const float* eps_buf,
                          int32_t* ids, cudaStream_t st) {
    const size_t per = (size_t) ((max_blocks + CL_N - 1) / CL_N);
    const size_t smem = per * 2u * sizeof(uint32_t);
    static int ok[64] = {};
    static size_t opt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool code = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          slender::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, decode_bitplane_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
        cudaGetLastError();
        ok[dev] = code ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    if (smem > opt[dev]) {
        int clusters = 0;
        cudaLaunchConfig_t q{};
        cudaLaunchAttribute qa[1];
        qa[0].id = cudaLaunchAttributeClusterDimension;
        qa[0].val.clusterDim.x = CL_N;
        qa[0].val.clusterDim.y = 1;
        qa[0].val.clusterDim.z = 1;
        q.gridDim = dim3(CL_N, 1, 1);
        q.blockDim = dim3(CL_T, 1, 1);
        q.dynamicSmemBytes = smem;
        q.attrs = qa;
        q.numAttrs = 1;
        if (cudaFuncSetAttribute(decode_bitplane_cluster_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) !=
                cudaSuccess ||
            cudaOccupancyMaxActiveClusters(&clusters, decode_bitplane_cluster_kernel, &q) != cudaSuccess || clusters < 1) {
            cudaGetLastError();
            return false;
        }
        opt[dev] = smem;
    }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, decode_bitplane_cluster_kernel, pooled_split, q_idx, steps, max_blocks, cap,
                           scores_hi, eps_buf, ids) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace

bool qsa_select_1pass_on() {
    static const bool env_ok = [] {
        const char* v = std::getenv("SLENDER_SELECT_1PASS");
        if (v != nullptr && v[0] == '0' && v[1] == '\0') return false;
        const char* tp = std::getenv("SLENDER_SELECT_TWO_PASS");
        if (tp != nullptr && tp[0] == '0' && tp[1] == '\0') return false;
        return true;
    }();
    return env_ok && p9_1pass_device_ok();
}

uint64_t qsa_select_1pass_key_bytes(int64_t n_blocks) { return p9_key_layout(n_blocks).total; }
uint64_t qsa_select_1pass_batch_bytes(int64_t nq_batch) {
    (void) nq_batch;
    // Fixed <= 16.25 MiB L2-resident scratch (qsa_select_1pass internally sub-windows so S1 stays 100% L2-resident).
    return P9_L2_S1_BYTES + 262144ull;
}

int64_t qsa_select_1pass_batch_size(int64_t nq_total, int64_t n_blocks, uint64_t scratch_bytes) {
    if (p9_imma_on() && n_blocks >= p9_imma_min_blocks()) {
        const uint64_t kb = p9_key_layout(n_blocks).total;
        if (scratch_bytes <= kb) return 0;
        const uint64_t avail = scratch_bytes - kb;
        if (avail < p9i_batch_layout(P9I_QT).total) return 0;
        const uint64_t budget = avail > 65536ull
                                    ? ((avail - 65536ull) < P9_L2_S1_BYTES ? (avail - 65536ull) : P9_L2_S1_BYTES)
                                    : 0ull;
        int64_t batch = (int64_t) (budget / P9I_BYTES_PER_Q);
        if (batch >= 1024) batch = 1024;
        else if (batch >= 512) batch = 512;
        else if (batch >= 256) batch = 256;
        else if (batch >= P9I_QT) batch = (batch / P9I_QT) * P9I_QT;
        else return 0;
        if (nq_total > 0 && batch > nq_total) batch = nq_total;
        return batch;
    }
    const uint64_t kb = p9_key_layout(n_blocks).total;
    if (scratch_bytes <= kb) return 0;
    const uint64_t avail = scratch_bytes - kb;
    const int64_t stride = ((n_blocks + 63) / 64) * 64;
    if (stride <= 0 || avail < p9_batch_layout_sub(P9_QT, stride).total) return 0;
    // Choose a tight causal window (<= 20 MiB L2-resident S1, power-of-2 <= 1024) so prefill passes tight
    // per-window `active` bounds and skips dense prefix windows cleanly.
    const uint64_t s1_budget = avail > 262144ull
                                   ? ((avail - 262144ull) < P9_L2_S1_BYTES ? (avail - 262144ull) : P9_L2_S1_BYTES)
                                   : 0ull;
    int64_t batch = (int64_t) (s1_budget / ((uint64_t) stride * 4ull));
    if (batch >= 1024) batch = 1024;
    else if (batch >= 512) batch = 512;
    else if (batch >= 256) batch = 256;
    else if (batch >= P9_QT) batch = (batch / P9_QT) * P9_QT;
    else return 0;
    if (nq_total > 0 && batch > nq_total) batch = nq_total;
    return batch;
}

bool qsa_select_1pass_pack_keys(const float* pooled, int64_t n_blocks, void* key_scratch, uint64_t key_bytes,
                                void* stream, bool pooled_fp16) {
    if (!qsa_select_1pass_on() || n_blocks < 0) return false;
    const P9KeyLayout L = p9_key_layout(n_blocks);
    if (key_scratch == nullptr || key_bytes < L.total || (reinterpret_cast<uintptr_t>(key_scratch) & 15u) != 0)
        return false;
    if (n_blocks == 0) return true;
    uint8_t* base = static_cast<uint8_t*>(key_scratch);
    uint32_t* k_f16 = reinterpret_cast<uint32_t*>(base + L.k_f16);
    float* k_scale = reinterpret_cast<float*>(base + L.k_scale);
    float2* k_norm = reinterpret_cast<float2*>(base + L.k_norm);
    const unsigned grid = (unsigned) ((n_blocks + 7) / 8);
    if (pooled_fp16)
        qsa_p9_pack_keys_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, k_f16, k_scale, k_norm);
    else
        qsa_p9_pack_keys_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, k_f16, k_scale, k_norm);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_1pass_pack_keys: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_select_1pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, const void* key_scratch,
                      uint64_t key_bytes, void* batch_scratch, uint64_t batch_bytes, void* stream,
                      int64_t active_blocks, bool pooled_fp16) {
    if (nq <= 0) return true;
    if (!qsa_select_1pass_on() || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        qsa_selection_width(kTopkMaxCells, s) > RPART_KMAX * R || cap < qsa_selection_width(kTopkMaxCells, s))
        return false;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const cudaStream_t st = (cudaStream_t) stream;
    if (p9_imma_on() && reach >= p9_imma_min_blocks()) {
        const P9KeyLayout KL = p9_key_layout(max_blocks);
        if (key_scratch == nullptr || key_bytes < KL.total || batch_scratch == nullptr ||
            (reinterpret_cast<uintptr_t>(key_scratch) & 15u) != 0 ||
            (reinterpret_cast<uintptr_t>(batch_scratch) & 15u) != 0)
            return false;

        const bool use_pruned = (reach > 9216);
        const int64_t stride = use_pruned ? (int64_t) (P9I_SURV_CAP * 2) : (((reach + 63) / 64) * 64);
        const uint64_t bytes_per_q = use_pruned ? P9I_BYTES_PER_Q : ((uint64_t) stride * 4ull);
        const uint64_t budget = batch_bytes > 65536ull
                                    ? ((batch_bytes - 65536ull) < P9_L2_S1_BYTES ? (batch_bytes - 65536ull) : P9_L2_S1_BYTES)
                                    : 0ull;
        int64_t sub_nb = (int64_t) (budget / bytes_per_q);
        if (sub_nb >= P9I_QT) sub_nb = (sub_nb / P9I_QT) * P9I_QT;
        if (sub_nb > 512) sub_nb = 512;
        if (sub_nb > nq) sub_nb = nq;
        if (sub_nb <= 0) return false;

        const uint8_t* kbase = static_cast<const uint8_t*>(key_scratch);
        const uint32_t* k_f16 = reinterpret_cast<const uint32_t*>(kbase + KL.k_f16);
        const float* k_scale = reinterpret_cast<const float*>(kbase + KL.k_scale);
        const float2* k_norm = reinterpret_cast<const float2*>(kbase + KL.k_norm);

        const int sm_slots = 2 * p9_sm_count();
        auto pick_iter = [&](int total_t, unsigned qtiles) -> int {
            const int target_btiles = (sm_slots + (int) qtiles - 1) / (int) qtiles;
            int iter = total_t / (target_btiles > 0 ? target_btiles : 1);
            if (iter < 1) iter = 1;
            if (iter > 32) iter = 32;
            return iter;
        };

        if (!use_pruned) {
            const P9BatchLayout BL = p9_batch_layout_sub(sub_nb, stride);
            if (batch_bytes < BL.total) return false;
            uint8_t* bbase = static_cast<uint8_t*>(batch_scratch);
            float* s1_buf = reinterpret_cast<float*>(bbase + BL.s1);
            float2* qc_buf = reinterpret_cast<float2*>(bbase + BL.qc);
            int* qbad_buf = reinterpret_cast<int*>(bbase + BL.qbad);
            const int total_t = (int) ((reach + P9I_NB - 1) / P9I_NB);
            for (int64_t qoff = 0; qoff < nq; qoff += sub_nb) {
                const int64_t cur_nq = (nq - qoff) < sub_nb ? (nq - qoff) : sub_nb;
                const unsigned qtiles = (unsigned) ((cur_nq + P9I_QT - 1) / P9I_QT);
                const int iter0 = pick_iter(total_t, qtiles);
                const unsigned bt0 = (unsigned) ((total_t + iter0 - 1) / iter0);
                const float* q_sub = q_idx + qoff * IDX_HEADS * IDX_DIM;
                const int32_t* st_sub = steps + qoff * kStepCount;
                int32_t* ids_sub = ids + qoff * cap;
                qsa_p9_imma_score_kernel<0><<<dim3(qtiles, bt0), 128, 0, st>>>(
                    k_f16, k_scale, k_norm, q_sub, st_sub, cur_nq, stride, reach, reach, total_t, iter0,
                    s1_buf, qc_buf, qbad_buf, nullptr, nullptr, nullptr);
                if (pooled_fp16)
                    qsa_p9_fused_select_rescore_emit_kernel<true><<<(unsigned) cur_nq, RPART_T, 0, st>>>(
                        pooled, dead, q_sub, st_sub, k_norm, s1_buf, qc_buf, qbad_buf, stride, cap, ids_sub);
                else
                    qsa_p9_fused_select_rescore_emit_kernel<false><<<(unsigned) cur_nq, RPART_T, 0, st>>>(
                        pooled, dead, q_sub, st_sub, k_norm, s1_buf, qc_buf, qbad_buf, stride, cap, ids_sub);
            }
        } else {
            const P9ImmaBatchLayout BL = p9i_batch_layout(sub_nb);
            if (batch_bytes < BL.total) return false;
            uint8_t* bbase = static_cast<uint8_t*>(batch_scratch);
            float* buf = reinterpret_cast<float*>(bbase + BL.buf);
            float2* qc_buf = reinterpret_cast<float2*>(bbase + BL.qc);
            int* qbad_buf = reinterpret_cast<int*>(bbase + BL.qbad);
            float* d_thresh = reinterpret_cast<float*>(bbase + BL.thresh);
            int32_t* d_surv_cnt = reinterpret_cast<int32_t*>(bbase + BL.surv_cnt);
            int32_t* d_overflow = reinterpret_cast<int32_t*>(bbase + BL.overflow);

            const int64_t b_hi_start = ((reach - P9I_W0_HI + P9I_NB - 1) / P9I_NB) * P9I_NB;
            const int64_t w0_count = (int64_t) P9I_W0_LO + (reach - b_hi_start);
            const int w0_tiles = (int) ((w0_count + P9I_NB - 1) / P9I_NB);
            const int w1_tiles = (int) ((b_hi_start - P9I_W0_LO + P9I_NB - 1) / P9I_NB);

            for (int64_t qoff = 0; qoff < nq; qoff += sub_nb) {
                const int64_t cur_nq = (nq - qoff) < sub_nb ? (nq - qoff) : sub_nb;
                const unsigned qtiles = (unsigned) ((cur_nq + P9I_QT - 1) / P9I_QT);
                const float* q_sub = q_idx + qoff * IDX_HEADS * IDX_DIM;
                const int32_t* st_sub = steps + qoff * kStepCount;
                int32_t* ids_sub = ids + qoff * cap;

                const int iter0 = pick_iter(w0_tiles, qtiles);
                const unsigned bt0 = (unsigned) ((w0_tiles + iter0 - 1) / iter0);
                qsa_p9_imma_score_kernel<1><<<dim3(qtiles, bt0), 128, 0, st>>>(
                    k_f16, k_scale, k_norm, q_sub, st_sub, cur_nq, P9I_SURV_CAP * 2, b_hi_start, reach, w0_tiles, iter0,
                    buf, qc_buf, qbad_buf, nullptr, nullptr, nullptr);
                qsa_p9_imma_seed_compact_kernel<<<(unsigned) cur_nq, RPART_T, 0, st>>>(
                    st_sub, k_norm, qc_buf, qbad_buf, b_hi_start, reach, w0_count, buf, d_thresh, d_surv_cnt, d_overflow);
                if (w1_tiles > 0) {
                    const int iter1 = pick_iter(w1_tiles, qtiles);
                    const unsigned bt1 = (unsigned) ((w1_tiles + iter1 - 1) / iter1);
                    qsa_p9_imma_score_kernel<2><<<dim3(qtiles, bt1), 128, 0, st>>>(
                        k_f16, k_scale, k_norm, q_sub, st_sub, cur_nq, P9I_SURV_CAP * 2, b_hi_start, reach, w1_tiles, iter1,
                        buf, qc_buf, qbad_buf, d_thresh, d_surv_cnt, d_overflow);
                }
                if (pooled_fp16)
                    qsa_p9_imma_pass2_kernel<true><<<(unsigned) cur_nq, RPART_T, 0, st>>>(
                        pooled, dead, q_sub, st_sub, k_norm, qc_buf, qbad_buf, reinterpret_cast<const uint2*>(buf),
                        d_surv_cnt, d_overflow, cap, ids_sub);
                else
                    qsa_p9_imma_pass2_kernel<false><<<(unsigned) cur_nq, RPART_T, 0, st>>>(
                        pooled, dead, q_sub, st_sub, k_norm, qc_buf, qbad_buf, reinterpret_cast<const uint2*>(buf),
                        d_surv_cnt, d_overflow, cap, ids_sub);
            }
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_1pass(f02): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
    const int64_t stride = ((reach + 63) / 64) * 64;
    const P9KeyLayout KL = p9_key_layout(max_blocks);
    if (key_scratch == nullptr || key_bytes < KL.total || batch_scratch == nullptr ||
        (reinterpret_cast<uintptr_t>(key_scratch) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(batch_scratch) & 15u) != 0)
        return false;

    // Choose L2-resident sub-window size (<= 16 MiB S1 buffer, fits inside batch_bytes, multiple of P9_QT=32).
    const uint64_t s1_budget = batch_bytes > 262144ull
                                   ? ((batch_bytes - 262144ull) < P9_L2_S1_BYTES ? (batch_bytes - 262144ull) : P9_L2_S1_BYTES)
                                   : 0ull;
    if (stride <= 0 || s1_budget < (uint64_t) stride * 4ull) return false;
    int64_t sub_nb = (int64_t) (s1_budget / ((uint64_t) stride * 4ull));
    if (sub_nb >= P9_QT) sub_nb = (sub_nb / P9_QT) * P9_QT;
    if (sub_nb > 2048) sub_nb = 2048;
    if (sub_nb > nq) sub_nb = nq;
    if (sub_nb <= 0) return false;
    const P9BatchLayout BL = p9_batch_layout_sub(sub_nb, stride);
    if (batch_bytes < BL.total) return false;

    const uint8_t* kbase = static_cast<const uint8_t*>(key_scratch);
    const uint32_t* k_f16 = reinterpret_cast<const uint32_t*>(kbase + KL.k_f16);
    const float* k_scale = reinterpret_cast<const float*>(kbase + KL.k_scale);
    const float2* k_norm = reinterpret_cast<const float2*>(kbase + KL.k_norm);

    uint8_t* bbase = static_cast<uint8_t*>(batch_scratch);
    float* s1_buf = reinterpret_cast<float*>(bbase + BL.s1);
    float2* qc = reinterpret_cast<float2*>(bbase + BL.qc);
    int* qbad = reinterpret_cast<int*>(bbase + BL.qbad);

    for (int64_t qoff = 0; qoff < nq; qoff += sub_nb) {
        const int64_t cur_nq = (nq - qoff) < sub_nb ? (nq - qoff) : sub_nb;
        const unsigned qtiles = (unsigned) ((cur_nq + P9_QT - 1) / P9_QT);
        // Dynamically size tiles/CTA so qtiles * btiles saturates 3 * sm_count (108 on 5060 Ti, 180 on 4070 Ti!).
        const int target_btiles = (3 * p9_sm_count() + (int) qtiles - 1) / (int) qtiles;
        const int total_nb_tiles = (int) ((reach + P9_NB - 1) / P9_NB);
        int iter = total_nb_tiles / (target_btiles > 0 ? target_btiles : 1);
        if (iter < 2) iter = 2;
        if (iter > 16) iter = 16;
        const int64_t per = (int64_t) iter * P9_NB;
        const unsigned btiles = (unsigned) ((reach + per - 1) / per);
        const float* q_sub = q_idx + qoff * IDX_HEADS * IDX_DIM;
        const int32_t* st_sub = steps + qoff * kStepCount;
        int32_t* ids_sub = ids + qoff * cap;

        qsa_p9_score1_f16_packed_kernel<<<dim3(qtiles, btiles), 128, 0, st>>>(
            k_f16, k_scale, q_sub, st_sub, cur_nq, stride, reach, iter, s1_buf, qc, qbad);
        if (pooled_fp16)
            qsa_p9_fused_select_rescore_emit_kernel<true><<<(unsigned) cur_nq, RPART_T, 0, st>>>(
                pooled, dead, q_sub, st_sub, k_norm, s1_buf, qc, qbad, stride, cap, ids_sub);
        else
            qsa_p9_fused_select_rescore_emit_kernel<false><<<(unsigned) cur_nq, RPART_T, 0, st>>>(
                pooled, dead, q_sub, st_sub, k_norm, s1_buf, qc, qbad, stride, cap, ids_sub);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_1pass: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_pooled_pack_bitplane(const float* pooled_fp32, uint16_t* pooled_split, int64_t n_blocks, const QsaShapes& s,
                              void* stream) {
    if (n_blocks <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_block != R) {
        std::fprintf(stderr, "qsa_pooled_pack_bitplane: unsupported indexer geometry\n");
        std::exit(1);
    }
    qsa_pooled_pack_bitplane_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        pooled_fp32, pooled_split, n_blocks);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_pooled_pack_bitplane: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_select_decode_bitplane(const uint16_t* pooled_split, const float* dead, const float* q_idx,
                                const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s,
                                float* scores_scratch, float* eps_scratch, int32_t* ids, void* stream) {
    if (nq <= 0) return true;
    if (nq > L02_MAXQ || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        scores_scratch == nullptr || eps_scratch == nullptr ||
        qsa_selection_width(kTopkMaxCells, s) > RPART_KMAX * R || cap < qsa_selection_width(kTopkMaxCells, s))
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    if (qsa_topk_2launch_on()) {
        int32_t* d_hist = l02_hist_workspace(st);
        if (d_hist != nullptr) {
            const unsigned gx = (unsigned) l02_sm_grid_x();
            if (nq == 1)
                launch_pdl(decode_bitplane_hi16_hist_rows_kernel<1>, dim3(gx), dim3(SCORE_WARPS * 32), 0, st,
                           pooled_split, dead, q_idx, steps, 1, max_blocks, scores_scratch, eps_scratch, d_hist);
            else if (nq == 2)
                launch_pdl(decode_bitplane_hi16_hist_rows_kernel<2>, dim3(gx), dim3(SCORE_WARPS * 32), 0, st,
                           pooled_split, dead, q_idx, steps, 2, max_blocks, scores_scratch, eps_scratch, d_hist);
            else if (nq == 3)
                launch_pdl(decode_bitplane_hi16_hist_rows_kernel<3>, dim3(gx), dim3(SCORE_WARPS * 32), 0, st,
                           pooled_split, dead, q_idx, steps, 3, max_blocks, scores_scratch, eps_scratch, d_hist);
            else if (nq == 4)
                launch_pdl(decode_bitplane_hi16_hist_rows_kernel<4>, dim3(gx), dim3(SCORE_WARPS * 32), 0, st,
                           pooled_split, dead, q_idx, steps, 4, max_blocks, scores_scratch, eps_scratch, d_hist);
            else
                launch_pdl(decode_bitplane_hi16_hist_multi_kernel, dim3(gx, (unsigned) nq), dim3(SCORE_WARPS * 32), 0, st,
                           pooled_split, dead, q_idx, steps, max_blocks, scores_scratch, eps_scratch, d_hist);
            launch_pdl(decode_bitplane_l2_resolve_emit_kernel, dim3((unsigned) nq), dim3(1024), 0, st,
                       pooled_split, q_idx, steps, max_blocks, cap, scores_scratch, eps_scratch, d_hist, ids);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_decode_bitplane (2launch): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
    if (nq > MQ) return false;
    if (nq == 1)
        decode_bitplane_hi16_rows_kernel<1><<<256, SCORE_WARPS * 32, 0, st>>>(
            pooled_split, dead, q_idx, steps, 1, max_blocks, scores_scratch, eps_scratch);
    else if (nq == 2)
        decode_bitplane_hi16_rows_kernel<2><<<256, SCORE_WARPS * 32, 0, st>>>(
            pooled_split, dead, q_idx, steps, 2, max_blocks, scores_scratch, eps_scratch);
    else if (nq == 3)
        decode_bitplane_hi16_rows_kernel<3><<<256, SCORE_WARPS * 32, 0, st>>>(
            pooled_split, dead, q_idx, steps, 3, max_blocks, scores_scratch, eps_scratch);
    else if (nq == 4)
        decode_bitplane_hi16_rows_kernel<4><<<256, SCORE_WARPS * 32, 0, st>>>(
            pooled_split, dead, q_idx, steps, 4, max_blocks, scores_scratch, eps_scratch);
    else
        decode_bitplane_hi16_multi_kernel<<<256, SCORE_WARPS * 32, 0, st>>>(
            pooled_split, dead, q_idx, steps, (int) nq, max_blocks, scores_scratch, eps_scratch);

    static const bool bp_cluster = [] {
        const char* v = std::getenv("SLENDER_QSA_CLUSTER");
        return !v || std::atoi(v) != 0;
    }();
    if (!bp_cluster || !p9_bp_cluster_launch(pooled_split, q_idx, steps, nq, max_blocks, cap, scores_scratch, eps_scratch, ids, st)) {
        decode_bitplane_rescore_emit_kernel<<<(unsigned) nq, RPART_T, 0, st>>>(
            pooled_split, q_idx, steps, max_blocks, cap, scores_scratch, eps_scratch, ids);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_decode_bitplane: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#else   // HIP: RDNA2 (gfx103x) two-pass fdot2 Pass-1 + exact FP32 Pass-2 rescore (gfx906 / non-RDNA2 remain stubs)
#if !defined(SLENDER_HIP_GFX906)
__device__ unsigned long long g_tp_hip_stats[two_pass::kStatCount];

namespace {
namespace tp = slender::kernels::two_pass;

typedef _Float16 tp_hip_f16x2_t __attribute__((ext_vector_type(2)));

constexpr int TPH_QT = 16;     // matches TC_QT=16 and Layout::tiles granularity
constexpr int TPH_NB = 64;     // 64 key blocks per tile (25.3 KiB LDS -> 2 CTAs/CU on RDNA2)
constexpr int TPH_ITER = 4;    // 256 blocks per CTA (sQ loaded once)
constexpr int TPH_B_T = 512;   // 1 thread per query element (4 heads x 128 dims)
static_assert(TPH_B_T == IDX_HEADS * IDX_DIM, "HIP band kernel expects 512 threads");

__device__ __forceinline__ float tp_hip_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float tp_hip_key_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ float tp_hip_fdot2(tp_hip_f16x2_t a, tp_hip_f16x2_t b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]),
                fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), c));
#endif
}

__device__ __forceinline__ void tp_hip_pow2_scale(float amax, float& scale, float& inv) {
    if (!(amax > 0.0f) || !(amax <= FLT_MAX)) {
        scale = 1.0f;
        inv = 1.0f;
        return;
    }
    uint32_t eb = __float_as_uint(amax) & 0x7f800000u;
    if (eb < 0x06800000u) eb = 0x06800000u;
    else if (eb > 0x79000000u) eb = 0x79000000u;
    scale = __uint_as_float(eb);
    inv = __uint_as_float((254u << 23) - eb);
}

// Certified HIP FP16 fdot2 error enclosure: |f16(q).f16(k) - q.k| <= (2^-10 + 2^-15) ||q|| ||k|| < 0.00110 ||q|| ||k||.
// Multiply by conservative 1.002f factor in FP32 to absorb non-directed rounding on HIP.
__device__ __forceinline__ bool tp_hip_interval(float s, float kn_x, float Q, float& lo, float& hi, float& e) {
    e = fmaf(Q, kn_x, tp::kAbs) * 1.002f;
    if (!(e <= tp::kMaxEps) || !(fabsf(s) <= FLT_MAX)) return false;
    lo = s - e;
    hi = s + e;
    return true;
}

__global__ void __launch_bounds__(256) tp_hip_keys_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                          float2* __restrict__ kn) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(pooled + b * IDX_DIM)[lane];
    float s = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    s = qsa_warp_sum32(s);
    if (lane == 0) {
        float kh = sqrtf(s) * 1.001f;
        if (!(kh <= FLT_MAX)) kh = tp_hip_inf();
        kn[b] = make_float2(kh, 0.0f);
    }
}

// Pass 1 on RDNA2: power-of-2 scaled FP16 fdot2 (2x FLOPs/cycle vs FP32 FMA), 25.3 KiB LDS (2 CTAs/CU).
__global__ void __launch_bounds__(256, 2) tp_hip_score1_fdot2_kernel(const float* __restrict__ pooled,
                                                                     const float* __restrict__ q_idx,
                                                                     const int32_t* __restrict__ steps, int64_t nq,
                                                                     int64_t max_blocks, int64_t reach,
                                                                     float* __restrict__ out, int* __restrict__ tiles) {
    __shared__ __align__(16) tp_hip_f16x2_t sQ[TPH_QT * IDX_HEADS][IDX_DIM / 2 + 1];  // 16,640 B (stride 65: 0-conflict)
    __shared__ __align__(16) tp_hip_f16x2_t sK[IDX_DIM / 4][TPH_NB + 4];              //  8,704 B (stride 68: 0-conflict uint4)
    __shared__ float sScaleQ[TPH_QT * IDX_HEADS];                                     //    256 B
    __shared__ float sScaleK[TPH_NB];                                                 //    256 B
    __shared__ int s_nbid[TPH_QT];                                                    //     64 B
    const int t = threadIdx.x;
    const int64_t q0 = (int64_t) blockIdx.x * TPH_QT;
    if (blockIdx.y == 0 && t == 0) tiles[blockIdx.x] = 0;
    if (t < TPH_QT) s_nbid[t] = (q0 + t < nq) ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    __syncthreads();
    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < TPH_QT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    const int64_t b_first = (int64_t) blockIdx.y * TPH_ITER * TPH_NB;
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    // Stage all 64 (query, head) rows once: 4 threads per row (r = t >> 2, g = t & 3).
    {
        const int r = t >> 2, g = t & 3;
        const int qr = r >> 2, hh = r & 3;
        const bool q_valid = (q0 + qr < nq);
        const float4* qptr = reinterpret_cast<const float4*>(q_idx + (q_valid ? (q0 + qr) : 0) * (IDX_HEADS * IDX_DIM) + hh * IDX_DIM);
        float4 qv[8];
        float mq = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = u * 4 + g;
            qv[u] = q_valid ? qptr[c] : make_float4(0.f, 0.f, 0.f, 0.f);
            mq = fmaxf(mq, fmaxf(fmaxf(fabsf(qv[u].x), fabsf(qv[u].y)), fmaxf(fabsf(qv[u].z), fabsf(qv[u].w))));
        }
        mq = fmaxf(mq, qsa_dpp_xor_f32<2>(mq));
        mq = fmaxf(mq, qsa_dpp_xor_f32<1>(mq));
        float sq = 1.0f, iq = 1.0f;
        tp_hip_pow2_scale(mq, sq, iq);
        if (g == 0) sScaleQ[r] = sq;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = u * 4 + g;
            sQ[r][2 * c]     = tp_hip_f16x2_t{static_cast<_Float16>(qv[u].x * iq), static_cast<_Float16>(qv[u].y * iq)};
            sQ[r][2 * c + 1] = tp_hip_f16x2_t{static_cast<_Float16>(qv[u].z * iq), static_cast<_Float16>(qv[u].w * iq)};
        }
    }

    const int rq = t >> 4, cb = t & 15;       // 16 queries x 16 groups of 4 key blocks = 256 threads
    const int kr = t >> 2, kg = t & 3;        // 64 key blocks x 4 threads each for K staging
    for (int it = 0; it < TPH_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TPH_ITER + it) * TPH_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        // Single global read of 64 key blocks into registers (32 floats/thread), compute pow2 scale via 1-cycle DPP.
        float4 kv[8];
        float mk = 0.0f;
        const bool k_valid = (b0 + kr < b_lim);
        const float4* kptr = reinterpret_cast<const float4*>(pooled + (k_valid ? (b0 + kr) : 0) * IDX_DIM);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = u * 4 + kg;
            kv[u] = k_valid ? kptr[c] : make_float4(0.f, 0.f, 0.f, 0.f);
            mk = fmaxf(mk, fmaxf(fmaxf(fabsf(kv[u].x), fabsf(kv[u].y)), fmaxf(fabsf(kv[u].z), fabsf(kv[u].w))));
        }
        mk = fmaxf(mk, qsa_dpp_xor_f32<2>(mk));
        mk = fmaxf(mk, qsa_dpp_xor_f32<1>(mk));
        float sk = 1.0f, ik = 1.0f;
        tp_hip_pow2_scale(mk, sk, ik);
        if (kg == 0) sScaleK[kr] = sk;

        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;

        // Two K-halves (64 floats = 32 f16x2 pairs each) to keep LDS at 25.3 KiB (2 CTAs/CU).
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            __syncthreads();
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int c = u * 4 + kg;
                const float4 v = kv[half * 4 + u];
                sK[2 * c][kr]     = tp_hip_f16x2_t{static_cast<_Float16>(v.x * ik), static_cast<_Float16>(v.y * ik)};
                sK[2 * c + 1][kr] = tp_hip_f16x2_t{static_cast<_Float16>(v.z * ik), static_cast<_Float16>(v.w * ik)};
            }
            __syncthreads();
            const int kbase = half * 32;
#pragma unroll 4
            for (int k = 0; k < 32; ++k) {
                const uint4 kp = *reinterpret_cast<const uint4*>(&sK[k][cb * 4]);
                tp_hip_f16x2_t kk[4];
                __builtin_memcpy(kk, &kp, sizeof(kk));
                const tp_hip_f16x2_t q0h = sQ[rq * 4 + 0][kbase + k];
                const tp_hip_f16x2_t q1h = sQ[rq * 4 + 1][kbase + k];
                const tp_hip_f16x2_t q2h = sQ[rq * 4 + 2][kbase + k];
                const tp_hip_f16x2_t q3h = sQ[rq * 4 + 3][kbase + k];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[0][j] = tp_hip_fdot2(q0h, kk[j], acc[0][j]);
                    acc[1][j] = tp_hip_fdot2(q1h, kk[j], acc[1][j]);
                    acc[2][j] = tp_hip_fdot2(q2h, kk[j], acc[2][j]);
                    acc[3][j] = tp_hip_fdot2(q3h, kk[j], acc[3][j]);
                }
            }
        }

        const int64_t qi = q0 + rq;
        if (qi < nq) {
            const int nbq = s_nbid[rq];
            const float sq0 = sScaleQ[rq * 4 + 0], sq1 = sScaleQ[rq * 4 + 1];
            const float sq2 = sScaleQ[rq * 4 + 2], sq3 = sScaleQ[rq * 4 + 3];
            float out4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float skj = sScaleK[cb * 4 + j];
                const float d0 = (acc[0][j] * sq0) * skj;
                const float d1 = (acc[1][j] * sq1) * skj;
                const float d2 = (acc[2][j] * sq2) * skj;
                const float d3 = (acc[3][j] * sq3) * skj;
                out4[j] = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                          (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            }
            const int64_t bc = b0 + cb * 4;
            if (bc + 3 < nbq && bc + 3 < max_blocks && (max_blocks & 3) == 0 &&
                ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
                *reinterpret_cast<float4*>(out + qi * max_blocks + bc) = make_float4(out4[0], out4[1], out4[2], out4[3]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (bc + j < nbq && bc + j < max_blocks) out[qi * max_blocks + bc + j] = out4[j];
                }
            }
        }
    }
}

__device__ uint32_t tp_hip_select(const uint32_t* __restrict__ key, const int32_t* __restrict__ blk, int n, int width,
                                  bool unit, int64_t n_bid, int w_tail, int* hist, int* s_misc) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TPH_B_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n; i += TPH_B_T) {
            const uint32_t k = key[i];
            if ((k & hi_mask) != (prefix & hi_mask)) continue;
            const int d = (int) ((k >> shift) & 255u);
            const int w = unit ? 1 : (blk[i] == n_bid ? w_tail : R);
            if (w > 0) atomicAdd(&hist[d], w);
        }
        __syncthreads();
        if (warp == 0) {
            int v[8], local = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = hist[lane * 8 + j]; local += v[j]; }
            int suf = local;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down(suf, o, 32);
                if (lane + o < 32) suf += y;
            }
            int cum = above + suf - local, best = -1, best_cum = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                const int dd = lane * 8 + j;
                if (best < 0 && dd >= 1 && cum + v[j] >= width) { best = dd; best_cum = cum; }
                cum += v[j];
            }
            const unsigned m = static_cast<unsigned>(__ballot(best >= 0));
            const int top = m ? 31 - __clz((int) m) : 0;
            const int dsel = __shfl(best, top, 32), csel = __shfl(best_cum, top, 32);
            const int all = __shfl(suf, 0, 32), h0 = __shfl(v[0], 0, 32);
            if (lane == 0) {
                s_misc[0] = m ? dsel : 0;
                s_misc[1] = m ? csel : above + all - h0;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_misc[0] << shift;
        above = s_misc[1];
        __syncthreads();
    }
    return prefix;
}

__global__ void __launch_bounds__(TPH_B_T) tp_hip_band_kernel(const float* __restrict__ scores,
                                                              const float* __restrict__ q_idx,
                                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                                              const float2* __restrict__ kn, float2* __restrict__ qc,
                                                              int* __restrict__ mode, int* __restrict__ cnt,
                                                              int* __restrict__ ids, int* __restrict__ tiles) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_key = tp_sm;
    int32_t* c_blk = reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap);
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_n, s_bad, s_wf[TPH_B_T / 32], s_cnt[8];
    __shared__ float s_e[TPH_B_T / 32], s_Q, s_E, s_hn[TPH_B_T / 32];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (qi == 0 && t == 0) atomicAdd(&g_tp_hip_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {
        if (t == 0) { mode[qi] = 0; atomicAdd(&g_tp_hip_stats[tp::kStIdentity], 1ull); }
        return;
    }
    {
        const float x = q_idx[qi * IDX_HEADS * IDX_DIM + t];
        float sh = qsa_warp_sum32(x * x);
        if (lane == 0) s_hn[warp] = sh;
        if (t == 0) { s_n = 0; s_bad = 0; }
        if (t < 8) s_cnt[t] = 0;
        __syncthreads();
        if (t == 0) {
            float a = 0.0f;
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                const float eh = s_hn[4 * hh + 0] + s_hn[4 * hh + 1] + s_hn[4 * hh + 2] + s_hn[4 * hh + 3];
                a += sqrtf(eh);
            }
            // Certified FP16 fdot2 vs FP32 relative bound: (2^-10 + 2^-15) < 0.00110, rounded up with 1.002f.
            s_Q = a * 0.00115f;
        }
        __syncthreads();
    }
    const float Q = s_Q;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const float* sc = scores + qi * max_blocks;
    bool full = !(Q <= tp::kMaxEps);
    float F = -tp_hip_inf();
    if (!full && nb > tp::kCandCap) {
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPH_B_T) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;
            if (b < n_bid) {
                float lo, hi, e;
                if (tp_hip_interval(sc[b], kn[b].x, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                k = order_key(sc[b]);
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        const uint32_t fk = tp_hip_select(c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_misc);
        if (fk != 0u) F = tp_hip_key_float(fk);
    }
    int wf = 0;
    float emax = 0.0f;
    bool bad = false;
    if (!full) {
        for (int64_t b = t; b < nb; b += TPH_B_T) {
            float lo, hi, e = 0.0f, s;
            int w;
            if (b < n_bid) {
                w = R;
                s = sc[b];
                if (!tp_hip_interval(s, kn[b].x, Q, lo, hi, e)) { bad = true; continue; }
            } else {
                w = w_tail;
                if (w == 0) continue;
                s = lo = hi = sc[b];
            }
            if (lo >= F) wf += w;
            if (hi >= F) {
                const int pos = atomicAdd(&s_n, 1);
                if (pos < tp::kCandCap) { c_key[pos] = order_key(s); c_blk[pos] = (int32_t) b; }
                emax = fmaxf(emax, e);
            }
        }
    }
    wf += qsa_dpp_xor_i32<16>(wf);
    wf += qsa_dpp_xor_i32<8>(wf);
    wf += qsa_dpp_xor_i32<4>(wf);
    wf += qsa_dpp_xor_i32<2>(wf);
    wf += qsa_dpp_xor_i32<1>(wf);
    emax = fmaxf(emax, qsa_dpp_xor_f32<16>(emax));
    emax = fmaxf(emax, qsa_dpp_xor_f32<8>(emax));
    emax = fmaxf(emax, qsa_dpp_xor_f32<4>(emax));
    emax = fmaxf(emax, qsa_dpp_xor_f32<2>(emax));
    emax = fmaxf(emax, qsa_dpp_xor_f32<1>(emax));
    bad = (__any(bad ? 1 : 0) != 0);
    if (lane == 0) { s_wf[warp] = wf; s_e[warp] = emax; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        float E = 0.0f;
        for (int w = 0; w < TPH_B_T / 32; ++w) { W += s_wf[w]; E = fmaxf(E, s_e[w]); }
        s_misc[0] = W;
        s_E = E;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_misc[0] < width;
    if (!full) {
        const uint32_t t1k = tp_hip_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        const float T1 = tp_hip_key_float(t1k), E = s_E;
        const float lo_b = fmaxf(T1 - E, F), hi_b = T1 + E;
        for (int i = t; i < n; i += TPH_B_T) {
            const int64_t b = c_blk[i];
            if (b >= n_bid) continue;
            float lo, hi, e;
            tp_hip_interval(tp_hip_key_float(c_key[i]), kn[b].x, Q, lo, hi, e);
            if (hi >= lo_b && lo <= hi_b) {
                const int r = (int) (b & 7);
                const int p = atomicAdd(&s_cnt[r], 1);
                if (p < tp::kResCap) ids[(qi * 8 + r) * tp::kResCap + p] = (int32_t) b;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int tot = 0, mx = 0;
        for (int r = 0; r < 8; ++r) { tot += s_cnt[r]; mx = max(mx, s_cnt[r]); }
        if (mx > tp::kResCap) full = true;
        atomicAdd(&g_tp_hip_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_hip_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            if (atomicExch(&tiles[qi / TPH_QT], 1) == 0) atomicAdd(&g_tp_hip_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_hip_stats[tp::kStFull], 1ull);
        } else {
            for (int r = 0; r < 8; ++r) cnt[qi * 8 + r] = s_cnt[r];
            qc[qi] = make_float2(0.0f, Q);
            mode[qi] = 1;
            atomicAdd(&g_tp_hip_stats[tp::kStBand], (unsigned long long) tot);
            atomicMax(&g_tp_hip_stats[tp::kStBandMax], (unsigned long long) tot);
            atomicAdd(&g_tp_hip_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_hip_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}

// Pass 2 on RDNA2: exact FP32 rescore (bit-identical to block_scores_kernel) using 1-cycle DPP reductions.
__global__ void __launch_bounds__(256) tp_hip_rescore_kernel(const float* __restrict__ pooled,
                                                             const float* __restrict__ q_idx, int64_t max_blocks,
                                                             const int* __restrict__ mode, const int* __restrict__ cnt,
                                                             const int* __restrict__ ids, const int* __restrict__ tiles,
                                                             float* __restrict__ out) {
    __shared__ __align__(16) float sq[IDX_HEADS * IDX_DIM];
    __shared__ int s_cnt[8];
    const int64_t qi = blockIdx.x;
    if (mode[qi] != 1 || tiles[qi / TPH_QT] != 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += 256) sq[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    if (t < 8) s_cnt[t] = cnt[qi * 8 + t];
    __syncthreads();
    const float4 q0 = *reinterpret_cast<const float4*>(sq + 0 * IDX_DIM + lane * 4);
    const float4 q1 = *reinterpret_cast<const float4*>(sq + 1 * IDX_DIM + lane * 4);
    const float4 q2 = *reinterpret_cast<const float4*>(sq + 2 * IDX_DIM + lane * 4);
    const float4 q3 = *reinterpret_cast<const float4*>(sq + 3 * IDX_DIM + lane * 4);
    const int* lst = ids + qi * 8 * tp::kResCap;
    const int r = warp;
    const int c = s_cnt[r];
    for (int j = 0; j < c; ++j) {
        const int64_t b = lst[r * tp::kResCap + j];
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        const float d0 = qsa_warp_sum32(k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w);
        const float d1 = qsa_warp_sum32(k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w);
        const float d2 = qsa_warp_sum32(k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w);
        const float d3 = qsa_warp_sum32(k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w);
        if (lane == 0) {
            out[qi * max_blocks + b] = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                                       (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
        }
    }
}

// Fallback full exact FP32 scoring for any flagged 16-query tile on HIP.
__global__ void __launch_bounds__(SCORE_WARPS * 32) tp_hip_full_kernel(const float* __restrict__ pooled,
                                                                       const float* __restrict__ q_idx,
                                                                       const int32_t* __restrict__ steps, int64_t nq,
                                                                       int64_t max_blocks, int64_t reach,
                                                                       const int* __restrict__ tiles,
                                                                       float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq || tiles[qi / TPH_QT] == 0) return;
    const int64_t n_bid = steps[qi * kStepCount + kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b >= n_bid || b >= reach || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = qsa_warp_sum32(k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) out[qi * max_blocks + b] = score;
}

bool tp_hip_device_ok() {
    static const bool f16_on = [] {
        const char* v = std::getenv("SLENDER_IDX_FP16_P1");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return f16_on && sel_gfx103_device();
}
}  // namespace

bool qsa_two_pass_on() {
    static two_pass::RequestStatus status(std::getenv("SLENDER_SELECT_TWO_PASS"));
    if (!status.enabled()) return false;
    if (!tp_hip_device_ok()) return status.on("this HIP card");
    return true;
}
bool qsa_two_pass_check_on() { return false; }
int64_t qsa_two_pass_min_blocks() {
    static const int64_t v = [] {
        const char* e = std::getenv("SLENDER_SELECT_TWO_PASS_MIN");
        const long long x = e ? std::atoll(e) : (long long) two_pass::kMinBlocksDefault;
        return (int64_t) (x < 0 ? 0 : x);
    }();
    return v;
}
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }

bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream) {
    if (!qsa_two_pass_on() || !tp_hip_device_ok() || n_blocks > max_blocks || nq_cap <= 0 || nq_cap > 4096) return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    if (n_blocks <= 0) return true;
    float2* kn = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + L.kn);
    tp_hip_keys_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa hip two-pass keys: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (!qsa_two_pass_on() || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        nq > nq_cap || nq_cap > 4096 || !tp_hip_device_ok())
        return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const float2* kn = reinterpret_cast<const float2*>(base + L.kn);
    float2* qc = reinterpret_cast<float2*>(base + L.qc);
    int* mode = reinterpret_cast<int*>(base + L.mode);
    int* cnt = reinterpret_cast<int*>(base + L.cnt);
    int* ids = reinterpret_cast<int*>(base + L.ids);
    int* tiles = reinterpret_cast<int*>(base + L.tiles);
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    static const bool log_tp = [] {
        const char* v = std::getenv("SLENDER_SELECT_TWO_PASS");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    static std::atomic<bool> said{false};
    if (log_tp && !said.exchange(true))
        std::fprintf(stderr, "qsa select: HIP RDNA2 two-pass scores on (%lld+ blocks: fdot2 Pass-1 + exact FP32 Pass-2)\n",
                     (long long) qsa_two_pass_min_blocks());
    const unsigned qtiles = (unsigned) ((nq + TPH_QT - 1) / TPH_QT);
    const int64_t per = (int64_t) TPH_NB * TPH_ITER;
    tp_hip_score1_fdot2_kernel<<<dim3(qtiles, (unsigned) ((reach + per - 1) / per)), 256, 0, st>>>(
        pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    tp_hip_band_kernel<<<(unsigned) nq, TPH_B_T, (size_t) two_pass::kCandCap * 8, st>>>(
        scores, q_idx, steps, max_blocks, kn, qc, mode, cnt, ids, tiles);
    tp_hip_rescore_kernel<<<(unsigned) nq, 256, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    tp_hip_full_kernel<<<dim3((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq),
                         SCORE_WARPS * 32, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa hip two-pass scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_two_pass_check(const float*, const int32_t*, const float*, const int32_t*, const int32_t*, int64_t, int64_t,
                        int64_t, int64_t, void*, void*) {}

bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    void* p = nullptr;
    if (hipGetSymbolAddress(&p, g_tp_hip_stats) != hipSuccess) { (void) hipGetLastError(); return false; }
    const size_t bytes = sizeof(unsigned long long) * two_pass::kStatCount;
    if (cudaMemcpyAsync(out, p, bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        (reset && cudaMemsetAsync(p, 0, bytes, st) != cudaSuccess) || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

// ========================================================================================================
// PILLAR A13: 0-ULP 1-Pass L2-Resident Bound-Pruned fdot2/WMMA QSA Prefill Selector on HIP (RDNA2/3/4)
//   - Pre-packs pooled keys once/layer into L2/Infinity-Cache-resident pow2-scaled FP16 (9.6 MiB @ 150K!)
//   - <= 36K ctx (reach <= 9216): 2-launch L2-resident S1 (<= 16 MiB) + fused rpart select/rescore/emit
//   - > 36K ctx (50K/150K/262K): 2-wave online register-pruned (constant 64 KiB/query, discards ~98%
//     of blocks in registers -> 0 GDDR6 score-matrix traffic, eliminates 35-45 s quadratic cliff!)
//   - RDNA2 (gfx103x): QT=16 x NB=128 XOR-swizzled 0-conflict fdot2 Pass-1 (26.3 KiB LDS, 2 CTAs/CU)
//   - RDNA3/4 (gfx11xx/gfx120x): Native FP16 WMMA Pass-1 (16 KiB LDS, 0 sK LDS)
//   - Borderline exact IEEE FP32 rescore is 0-ULP bit-identical to block_scores_kernel (memcmp == 0!)
// ========================================================================================================
namespace {

constexpr int HP9_QT = 16;
constexpr int HP9_NB = 128;
constexpr int HP9_WMMA_NB = 64;
constexpr int HP9_W0_LO = 2048;
constexpr int HP9_W0_HI = 6144;
constexpr int HP9_W0_CAP = HP9_W0_LO + HP9_W0_HI;       // 8192 Wave-0 seed slots/query (32 KiB)
constexpr int HP9_SURV_CAP = 8192;                      // 8192 uint2 survivors/query (64 KiB overlays W0!)
constexpr uint64_t HP9_BYTES_PER_Q = 65536ull;          // Constant 64 KiB/query regardless of context!
constexpr uint64_t HP9_L2_S1_BYTES = 16ull << 20;       // 16 MiB L2/Infinity-Cache-resident budget
constexpr int64_t HP9_PRUNE_MIN_BLOCKS = 9216;          // > 36K tokens -> 2-wave online register pruning
constexpr int HP9_W0_SMEM_CAP = 2048;
constexpr int HP9_CAND_CAP = 1280;

constexpr int HP9_RPART_T = 256;
constexpr int HP9_RPART_PART = 2048;
constexpr int HP9_RPART_ITEMS = HP9_RPART_PART / HP9_RPART_T;  // 8 keys/thread
constexpr int HP9_RPART_KMAX = 513;
constexpr int HP9_RPART_CAND = 1024;
constexpr int HP9_RPART_WIN_WORDS = 512;
constexpr int HP9_RPART_WIN_BLOCKS = HP9_RPART_WIN_WORDS * 32;

// Airtight FP32 RN-safe error enclosure constants (no directed-rounding PTX intrinsics needed on HIP):
constexpr float HP9_NORM_UP = 1.0f + 0x1p-15f;    // strictly >= true ||x||_2 after 128-elem RN sum+sqrt
constexpr float HP9_G_FP32 = 0x1p-19f;            // 64x margin over 128-elem FP32 warp dot + 4-head sum
constexpr float HP9_G_P1 = 0x1p-15f;              // >8x margin over 64-step fdot2 / 8-step FP16 WMMA + 4-head sum
constexpr float HP9_SLACK = 1.0f + 0x1p-9f;       // absorbs RN rounding in P, Q, eps & norm products

struct Hp9KeyLayout {
    uint64_t k_f16 = 0;     // uint32_t [n_blocks][64] (128 packed halfs, 256 B/block)
    uint64_t k_scale = 0;   // float    [n_blocks]
    uint64_t k_norm = 0;    // float2   [n_blocks] = {||k||_2^up, ||k - s_k * k_f16||_2^up}
    uint64_t total = 0;
};

inline Hp9KeyLayout hp9_key_layout(int64_t n_blocks) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    Hp9KeyLayout l;
    const uint64_t nb = n_blocks > 0 ? (uint64_t) n_blocks : 0ull;
    uint64_t o = 0;
    l.k_f16 = o;   o += up(nb * 256ull);
    l.k_scale = o; o += up(nb * 4ull);
    l.k_norm = o;  o += up(nb * 8ull);
    l.total = o;
    return l;
}

struct Hp9S1BatchLayout {
    uint64_t s1 = 0;
    uint64_t qc = 0;
    uint64_t qbad = 0;
    uint64_t total = 0;
};

inline Hp9S1BatchLayout hp9_s1_batch_layout(int64_t sub_nb, int64_t stride) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    Hp9S1BatchLayout l;
    const uint64_t q = sub_nb > 0 ? (uint64_t) sub_nb : 0ull;
    const uint64_t st = stride > 0 ? (uint64_t) stride : 0ull;
    uint64_t o = 0;
    l.s1 = o;   o += up(q * st * 4ull);
    l.qc = o;   o += up(q * 8ull);
    l.qbad = o; o += up(q * 4ull);
    l.total = o;
    return l;
}

struct Hp9PrunedBatchLayout {
    uint64_t buf = 0;
    uint64_t qc = 0;
    uint64_t qbad = 0;
    uint64_t thresh = 0;
    uint64_t surv_cnt = 0;
    uint64_t overflow = 0;
    uint64_t total = 0;
};

inline Hp9PrunedBatchLayout hp9_pruned_batch_layout(int64_t sub_nb) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    Hp9PrunedBatchLayout l;
    const uint64_t q = sub_nb > 0 ? (uint64_t) sub_nb : 0ull;
    uint64_t o = 0;
    l.buf = o;      o += up(q * HP9_BYTES_PER_Q);
    l.qc = o;       o += up(q * 8ull);
    l.qbad = o;     o += up(q * 4ull);
    l.thresh = o;   o += up(q * 4ull);
    l.surv_cnt = o; o += up(q * 4ull);
    l.overflow = o; o += up(q * 4ull);
    l.total = o;
    return l;
}

__device__ __forceinline__ float hp9_eps_safe(float s1, float P, float Q, float2 kn) {
    const float e_raw = fmaf(P, kn.y, fmaf(Q, kn.x, tp::kAbs));
    return fmaf(0x1p-21f, fabsf(s1), e_raw * 1.0005f);
}

__device__ __forceinline__ uint64_t hp9_rpart_key(float s, int b) {
    return ((uint64_t) order_key(s) << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
}
__device__ __forceinline__ int hp9_rpart_id(uint64_t k) {
    return (int) (0xffffffffu - (uint32_t) k);
}

__device__ __forceinline__ uint32_t hp9_warp_or(uint32_t v) {
    v |= static_cast<uint32_t>(qsa_dpp_xor_i32<16>(static_cast<int>(v)));
    v |= static_cast<uint32_t>(qsa_dpp_xor_i32<8>(static_cast<int>(v)));
    v |= static_cast<uint32_t>(qsa_dpp_xor_i32<4>(static_cast<int>(v)));
    v |= static_cast<uint32_t>(qsa_dpp_xor_i32<2>(static_cast<int>(v)));
    v |= static_cast<uint32_t>(qsa_dpp_xor_i32<1>(static_cast<int>(v)));
    return v;
}

__device__ __forceinline__ uint32_t hp9_warp_max_u32(uint32_t v) {
    uint32_t y = static_cast<uint32_t>(qsa_dpp_xor_i32<16>(static_cast<int>(v))); if (y > v) v = y;
    y = static_cast<uint32_t>(qsa_dpp_xor_i32<8>(static_cast<int>(v)));  if (y > v) v = y;
    y = static_cast<uint32_t>(qsa_dpp_xor_i32<4>(static_cast<int>(v)));  if (y > v) v = y;
    y = static_cast<uint32_t>(qsa_dpp_xor_i32<2>(static_cast<int>(v)));  if (y > v) v = y;
    y = static_cast<uint32_t>(qsa_dpp_xor_i32<1>(static_cast<int>(v)));  if (y > v) v = y;
    return v;
}

__device__ __forceinline__ uint64_t hp9_warp_min_u64(uint64_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint64_t y = __shfl_xor(v, o, 32);
        if (y < v) v = y;
    }
    return v;
}

__device__ __forceinline__ float hp9_warp_max_f32(float v) {
    v = fmaxf(v, qsa_dpp_xor_f32<16>(v));
    v = fmaxf(v, qsa_dpp_xor_f32<8>(v));
    v = fmaxf(v, qsa_dpp_xor_f32<4>(v));
    v = fmaxf(v, qsa_dpp_xor_f32<2>(v));
    v = fmaxf(v, qsa_dpp_xor_f32<1>(v));
    return v;
}

struct Hp9RpartStorage {
    union {
        int hist[4][256];
        uint32_t diff[16];
        uint64_t ties[512];
    } temp;
    int scan_w[9];
    uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
};

__device__ __forceinline__ int hp9_excl_scan(int v, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up(x, o, 32);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = lane < 8 ? wsum[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up(z, o, 32);
            if (lane >= o) z += y;
        }
        if (lane < 8) wsum[lane] = z - w;
        if (lane == 7) wsum[8] = z;
    }
    __syncthreads();
    const int r = wsum[warp] + x - v;
    total = wsum[8];
    __syncthreads();
    return r;
}

template <int Items, class Store>
__device__ __forceinline__ void hp9_rpart_select_exact(const uint64_t (&keys)[Items], int count, int K, Hp9RpartStorage& s, Store store) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull);
        int total_k = 0;
        int rank = hp9_excl_scan(kept, s.scan_w, total_k);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (keys[j] != 0ull) store(rank++, keys[j]);
        return;
    }
    if (tid == 0) {
        uint64_t a = 0ull;
#pragma unroll
        for (int j = 0; j < Items; ++j) if (a == 0ull) a = keys[j];
        s.anchor = a;
    }
    __syncthreads();
    if (s.anchor == 0ull) {
        __syncthreads();
        uint64_t mine = 0ull;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (mine == 0ull && keys[j] != 0ull) mine = keys[j];
        if (mine != 0ull) atomicMax((unsigned long long*) &s.anchor, (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = s.anchor;
    uint64_t diff = 0ull;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull) diff |= (keys[j] ^ anchor);
    const uint32_t low = hp9_warp_or((uint32_t) diff);
    const uint32_t high = hp9_warp_or((uint32_t) (diff >> 32));
    __syncthreads();
    if (lane == 0) {
        s.temp.diff[warp] = low;
        s.temp.diff[8 + warp] = high;
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t lo = hp9_warp_or(lane < 8 ? s.temp.diff[lane] : 0u);
        const uint32_t hi = hp9_warp_or(lane < 8 ? s.temp.diff[8 + lane] : 0u);
        if (lane == 0) {
            const int bit = hi ? (63 - __clz(hi)) : (lo ? (31 - __clz(lo)) : 0);
            s.shift = (bit / 8) * 8;
            s.mask = s.shift >= 56 ? 0ull : (~uint64_t(0) << (s.shift + 8));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= 8) {
#pragma unroll
        for (int c = 0; c < 4; ++c) s.temp.hist[c][tid] = 0;
        __syncthreads();
        const uint64_t mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key != 0ull && (key & mask) == prefix)
                atomicAdd(&s.temp.hist[warp & 3][(int) ((key >> shift) & 255u)], 1);
        }
        __syncthreads();
        const int h = s.temp.hist[0][tid] + s.temp.hist[1][tid] + s.temp.hist[2][tid] + s.temp.hist[3][tid];
        __syncthreads();
        int total = 0;
        const int below = hp9_excl_scan(h, s.scan_w, total);
        const int above = total - below - h;
        const int rem = s.remaining;
        __syncthreads();
        if (above < rem && above + h >= rem) {
            s.prefix |= ((uint64_t) tid << shift);
            s.mask |= (uint64_t(255u) << shift);
            s.remaining = rem - above;
            s.selected_count = h;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t thr = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull && keys[j] >= thr);
    int total_k = 0;
    int rank = hp9_excl_scan(kept, s.scan_w, total_k);
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull && keys[j] >= thr) store(rank++, keys[j]);
}

template <int Items, class Store>
__device__ __forceinline__ void hp9_rpart_select_fast(const uint64_t (&keys)[Items], int count, int K, Hp9RpartStorage& s, Store store) {
    static_assert(Items <= 16, "bitmask fits 16 bits");
    if (count <= K) {
        hp9_rpart_select_exact(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t highest = 0u;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const uint32_t hi = (uint32_t) (keys[j] >> 32);
        if (keys[j] != 0ull && hi > highest) highest = hi;
    }
    highest = hp9_warp_max_u32(highest);
    if (lane == 0) s.temp.diff[warp] = highest;
    __syncthreads();
    if (warp == 0) {
        highest = hp9_warp_max_u32(lane < 8 ? s.temp.diff[lane] : 0u);
        if (lane == 0) s.anchor = highest > (4u << 23) ? (uint64_t) (highest - (4u << 23)) : 0ull;
    }
    __syncthreads();
    const uint32_t base = (uint32_t) s.anchor;
    auto bin_for = [&](uint64_t key) -> uint32_t {
        const uint32_t sc = (uint32_t) (key >> 32);
        const uint32_t d = (sc > base ? sc - base : 0u) >> 17;
        return d < 255u ? d : 255u;
    };
#pragma unroll
    for (int c = 0; c < 4; ++c) s.temp.hist[c][tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull) atomicAdd(&s.temp.hist[warp & 3][(int) bin_for(keys[j])], 1);
    __syncthreads();
    const int n = s.temp.hist[0][tid] + s.temp.hist[1][tid] + s.temp.hist[2][tid] + s.temp.hist[3][tid];
    __syncthreads();
    int total = 0;
    const int below = hp9_excl_scan(n, s.scan_w, total);
    const int above = total - below - n;
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const uint32_t cutoff = (uint32_t) s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        hp9_rpart_select_exact(keys, count, K, s, store);
        return;
    }
    uint32_t in_mask = 0u, eq_mask = 0u;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] == 0ull) continue;
        const uint32_t bin = bin_for(keys[j]);
        if (bin > cutoff || (keep == boundary && bin == cutoff)) in_mask |= (1u << j);
        else if (bin == cutoff) eq_mask |= (1u << j);
    }
    int total_packed = 0;
    const int rank = hp9_excl_scan((__popc(in_mask) << 16) + __popc(eq_mask), s.scan_w, total_packed);
    uint64_t* ties = s.temp.ties;
    int pos_i = rank >> 16, pos_t = rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in_mask & (1u << j)) store(pos_i++, keys[j]);
        if (eq_mask & (1u << j)) ties[pos_t++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (int) (ties[p] > key);
        if (better < keep) store(K - keep + better, key);
    }
}

// 0-ULP bit-exact IEEE FP32 block score matching block_scores_kernel bit-for-bit!
template <bool FP16>
__device__ __forceinline__ float hp9_exact_fp32_score_warp(const float* __restrict__ pooled, int64_t b,
                                                           const float* __restrict__ sQ, int lane) {
    const float4 k4 = load_pooled_f4<FP16>(pooled, b, lane);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(sQ + h * IDX_DIM + lane * 4);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

__device__ __forceinline__ float hp9_exact_fp32_dead_score_warp(const float* __restrict__ dead,
                                                                const float* __restrict__ sQ, int lane) {
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(sQ + h * IDX_DIM + lane * 4);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

// Once-per-layer pre-packing of pooled keys into L2-resident pow2-scaled FP16 + certified upper-bound norms.
template <bool FP16>
__global__ void __launch_bounds__(256)
hip_p9_pack_keys_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                        uint32_t* __restrict__ k_f16, float* __restrict__ k_scale,
                        float2* __restrict__ k_norm) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = load_pooled_f4<FP16>(pooled, b, lane);
    const bool fin = isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
    if (__all(fin ? 1 : 0) == 0) {
        *reinterpret_cast<uint2*>(k_f16 + b * 64 + lane * 2) = make_uint2(0u, 0u);
        if (lane == 0) {
            k_scale[b] = 1.0f;
            k_norm[b] = make_float2(tp_hip_inf(), tp_hip_inf());
        }
        return;
    }
    float sk = 1.0f, ik = 1.0f;
    if constexpr (!FP16) {
        float mk = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        mk = hp9_warp_max_f32(mk);
        tp_hip_pow2_scale(mk, sk, ik);
    }
    const tp_hip_f16x2_t h0 = {static_cast<_Float16>(v.x * ik), static_cast<_Float16>(v.y * ik)};
    const tp_hip_f16x2_t h1 = {static_cast<_Float16>(v.z * ik), static_cast<_Float16>(v.w * ik)};
    uint32_t p0, p1;
    __builtin_memcpy(&p0, &h0, 4);
    __builtin_memcpy(&p1, &h1, 4);
    *reinterpret_cast<uint2*>(k_f16 + b * 64 + lane * 2) = make_uint2(p0, p1);

    const float vx[4] = {v.x, v.y, v.z, v.w};
    const float fx[4] = {sk * static_cast<float>(h0[0]), sk * static_cast<float>(h0[1]),
                         sk * static_cast<float>(h1[0]), sk * static_cast<float>(h1[1])};
    float sk2 = 0.0f, sr2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sk2 = fmaf(vx[j], vx[j], sk2);
        const float r = vx[j] - fx[j];
        sr2 = fmaf(r, r, sr2);
    }
    sk2 = qsa_warp_sum32(sk2);
    sr2 = qsa_warp_sum32(sr2);
    if (lane == 0) {
        float nk = sqrtf(sk2) * HP9_NORM_UP;
        float nr = sqrtf(sr2) * HP9_NORM_UP;
        if (!(nk <= FLT_MAX)) nk = tp_hip_inf();
        if (!(nr <= FLT_MAX)) nr = tp_hip_inf();
        k_scale[b] = sk;
        k_norm[b] = make_float2(nk, nr);
    }
}

struct __align__(16) SmemHipP9Fdot2 {
    tp_hip_f16x2_t sQ[HP9_QT][IDX_DIM / 2][IDX_HEADS];  // 16,384 B (16-way broadcast on read -> 0 bank conflicts!)
    tp_hip_f16x2_t sK[16][HP9_NB];                      //  8,192 B (XOR-swizzled 0-conflict write & ds_read_b128!)
    float sScaleQ[HP9_QT][IDX_HEADS];                   //    256 B
    float sScaleK[HP9_NB];                              //    512 B
    union {
        float2 sNormK[HP9_NB];                          //  1,024 B (MODE 2 tile loop)
        struct {
            float qn[HP9_QT][IDX_HEADS][3];             //    768 B (prologue qc_out)
            int qfin[HP9_QT][IDX_HEADS];                //    256 B
        } pr;
    } u;
    int sNbid[HP9_QT];                                  //     64 B
    float sThr[HP9_QT];                                 //     64 B
    float2 sQc[HP9_QT];                                 //    128 B
};
static_assert(sizeof(SmemHipP9Fdot2) <= 28672, "SmemHipP9Fdot2 <= 28 KiB -> 2 CTAs/CU (16 waves/CU) on RDNA2!");

// RDNA2 high-throughput fdot2 Pass-1 scorer (QT=16 x NB=128, 32 fdot2 per 3 ds_read_b128):
//   MODE == 0: dense L2-resident S1 (<= 36K ctx)
//   MODE == 1: Wave-0 seed [0, 2048) U [b_hi_start, reach) (> 36K ctx)
//   MODE == 2: Wave-1 online register-pruned [2048, b_hi_start) (discards ~98% in registers, 0 global traffic!)
template <int MODE>
__global__ void __launch_bounds__(256, 2)
hip_p9_score1_fdot2_kernel(const uint32_t* __restrict__ k_f16, const float* __restrict__ k_scale,
                           const float2* __restrict__ k_norm, const float* __restrict__ q_idx,
                           const int32_t* __restrict__ steps, int64_t nq, int64_t stride,
                           int64_t b_hi_start, int64_t reach, int total_tiles, int iter_per_cta,
                           float* __restrict__ buf_out, float2* __restrict__ qc_out, int* __restrict__ qbad_out,
                           const float* __restrict__ d_thresh, int32_t* __restrict__ d_surv_cnt,
                           int32_t* __restrict__ d_overflow) {
    __shared__ SmemHipP9Fdot2 M;
    const int t = threadIdx.x, lane = t & 31;
    const int64_t q0 = (int64_t) blockIdx.x * HP9_QT;
    const bool compute_qc = (MODE != 2) && (blockIdx.y == 0);

    if (t < HP9_QT) {
        const int64_t qi = q0 + t;
        int nb = 0;
        if (qi < nq) {
            const int32_t* st = steps + qi * kStepCount;
            nb = (st[kStepNKv] > st[kStepWidth]) ? st[kStepNBid] : 0;
        }
        M.sNbid[t] = nb;
        if constexpr (MODE == 2) {
            M.sThr[t] = (qi < nq) ? __ldg(d_thresh + qi) : 0.0f;
            M.sQc[t] = (qi < nq) ? __ldg(qc_out + qi) : make_float2(0.0f, 0.0f);
        }
    }
    __syncthreads();

    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < HP9_QT; ++i) hi_nbid = max(hi_nbid, M.sNbid[i]);
    const int64_t b_lim = (int64_t) hi_nbid < reach ? (int64_t) hi_nbid : reach;

    const int tile_first = (int) blockIdx.y * iter_per_cta;
    auto tile_to_b0 = [&](int ti) -> int64_t {
        if constexpr (MODE == 0) return (int64_t) ti * HP9_NB;
        else if constexpr (MODE == 1) {
            constexpr int LO_T = HP9_W0_LO / HP9_NB;
            return (ti < LO_T) ? ((int64_t) ti * HP9_NB) : (b_hi_start + (int64_t) (ti - LO_T) * HP9_NB);
        } else {
            return (int64_t) HP9_W0_LO + (int64_t) ti * HP9_NB;
        }
    };
    if (!compute_qc) {
        if (b_lim <= 0 || tile_first >= total_tiles) return;
        const int64_t b_first = tile_to_b0(tile_first);
        if constexpr (MODE == 1) {
            if (b_first >= b_lim && tile_first >= (HP9_W0_LO / HP9_NB)) return;
        } else {
            if (b_first >= b_lim) return;
        }
    }
    if (b_lim <= 0) {
        if (compute_qc && t < HP9_QT && q0 + t < nq) {
            qc_out[q0 + t] = make_float2(0.0f, 0.0f);
            qbad_out[q0 + t] = 0;
        }
        return;
    }

    // Stage all 64 (query, head) rows once into M.sQ[16][64][4] (4 threads/row: r = t >> 2, g = t & 3).
    {
        const int r = t >> 2, g = t & 3;
        const int qr = r >> 2, hh = r & 3;
        const bool q_valid = (q0 + qr < nq) && (M.sNbid[qr] > 0);
        const float4* qptr = reinterpret_cast<const float4*>(
            q_idx + (q_valid ? (q0 + qr) : 0) * (IDX_HEADS * IDX_DIM) + hh * IDX_DIM);
        float4 qv[8];
        float mq = 0.0f;
        int fin = 1;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = u * 4 + g;
            const float4 v = q_valid ? __ldg(qptr + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[u] = v;
            fin &= (isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w)) ? 1 : 0;
            mq = fmaxf(mq, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        mq = fmaxf(mq, qsa_dpp_xor_f32<2>(mq));
        mq = fmaxf(mq, qsa_dpp_xor_f32<1>(mq));
        fin &= qsa_dpp_xor_i32<2>(fin);
        fin &= qsa_dpp_xor_i32<1>(fin);
        float sq = 1.0f, iq = 1.0f;
        if (fin) tp_hip_pow2_scale(mq, sq, iq);
        if (g == 0) M.sScaleQ[qr][hh] = sq;

        float sq2 = 0.0f, sqh2 = 0.0f, srq2 = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int c = u * 4 + g;
            const float4 v = qv[u];
            const tp_hip_f16x2_t h0 = fin ? tp_hip_f16x2_t{static_cast<_Float16>(v.x * iq), static_cast<_Float16>(v.y * iq)}
                                          : tp_hip_f16x2_t{static_cast<_Float16>(0.f), static_cast<_Float16>(0.f)};
            const tp_hip_f16x2_t h1 = fin ? tp_hip_f16x2_t{static_cast<_Float16>(v.z * iq), static_cast<_Float16>(v.w * iq)}
                                          : tp_hip_f16x2_t{static_cast<_Float16>(0.f), static_cast<_Float16>(0.f)};
            M.sQ[qr][2 * c + 0][hh] = h0;
            M.sQ[qr][2 * c + 1][hh] = h1;
            if (compute_qc) {
                const float vx[4] = {v.x, v.y, v.z, v.w};
                const float hx[4] = {sq * static_cast<float>(h0[0]), sq * static_cast<float>(h0[1]),
                                     sq * static_cast<float>(h1[0]), sq * static_cast<float>(h1[1])};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sq2 = fmaf(vx[j], vx[j], sq2);
                    sqh2 = fmaf(hx[j], hx[j], sqh2);
                    const float rq_j = vx[j] - hx[j];
                    srq2 = fmaf(rq_j, rq_j, srq2);
                }
            }
        }
        if (compute_qc) {
            sq2 += qsa_dpp_xor_f32<2>(sq2);   sq2 += qsa_dpp_xor_f32<1>(sq2);
            sqh2 += qsa_dpp_xor_f32<2>(sqh2); sqh2 += qsa_dpp_xor_f32<1>(sqh2);
            srq2 += qsa_dpp_xor_f32<2>(srq2); srq2 += qsa_dpp_xor_f32<1>(srq2);
            if (g == 0) {
                M.u.pr.qn[qr][hh][0] = sqrtf(sq2) * HP9_NORM_UP;
                M.u.pr.qn[qr][hh][1] = sqrtf(sqh2) * HP9_NORM_UP;
                M.u.pr.qn[qr][hh][2] = sqrtf(srq2) * HP9_NORM_UP;
                M.u.pr.qfin[qr][hh] = fin;
            }
        }
    }
    __syncthreads();

    if (compute_qc && t < HP9_QT && q0 + t < nq) {
        if (M.sNbid[t] <= 0) {
            qc_out[q0 + t] = make_float2(0.0f, 0.0f);
            qbad_out[q0 + t] = 0;
        } else {
            int all_fin = 1;
            float sum_q = 0.0f, sum_qh = 0.0f, sum_rq = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                all_fin &= M.u.pr.qfin[t][hh];
                sum_q += M.u.pr.qn[t][hh][0];
                sum_qh += M.u.pr.qn[t][hh][1];
                sum_rq += M.u.pr.qn[t][hh][2];
            }
            const float Pf = sum_qh * (1.0f + HP9_G_P1) * HP9_SLACK;
            const float Qf = (sum_rq + HP9_G_FP32 * sum_q + HP9_G_P1 * sum_qh) * HP9_SLACK;
            const int bad = (!all_fin || !(Pf <= tp::kMaxEps) || !(Qf <= tp::kMaxEps)) ? 1 : 0;
            qc_out[q0 + t] = bad ? make_float2(0.0f, 0.0f) : make_float2(Pf, Qf);
            qbad_out[q0 + t] = bad;
        }
    }
    if (compute_qc) __syncthreads();  // ensure M.u.pr reads finish before M.u.sNormK writes

    const int rq = t >> 4, cb = t & 15;   // 16 queries x 16 groups of 8 key blocks = 256 threads
    const int b_ld = t >> 2, w4 = t & 3;  // 64 blocks/step x 4 uint4s = 256 threads
    const float sq0 = M.sScaleQ[rq][0], sq1 = M.sScaleQ[rq][1];
    const float sq2 = M.sScaleQ[rq][2], sq3 = M.sScaleQ[rq][3];
    const int64_t qi = q0 + rq;
    const int nbq = M.sNbid[rq];
    uint2* surv_out = (MODE == 2) ? reinterpret_cast<uint2*>(buf_out) : nullptr;

    for (int it = 0; it < iter_per_cta; ++it) {
        const int ti = tile_first + it;
        if (ti >= total_tiles) break;
        const int64_t b0 = tile_to_b0(ti);
        const int64_t b_cap = (MODE == 1 && ti < (HP9_W0_LO / HP9_NB))
                                  ? (b_lim < HP9_W0_LO ? b_lim : (int64_t) HP9_W0_LO)
                                  : (MODE == 2 ? (b_lim < b_hi_start ? b_lim : b_hi_start) : b_lim);
        if (b0 >= b_cap) {
            if constexpr (MODE == 1) continue;
            else break;
        }
        // Prevent WAR hazard: all waves must finish reading M.sScaleK / M.u.sNormK from previous tile before overwrite!
        if (it > 0) __syncthreads();

        if (t < HP9_NB) {
            const int64_t b = b0 + t;
            const bool valid = b < b_cap;
            M.sScaleK[t] = valid ? __ldg(k_scale + b) : 0.0f;
            if constexpr (MODE == 2) {
                M.u.sNormK[t] = valid ? __ldg(k_norm + b) : make_float2(0.0f, 0.0f);
            }
        }

        float acc[IDX_HEADS][8];
#pragma unroll
        for (int hh = 0; hh < IDX_HEADS; ++hh) {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[hh][j] = 0.0f;
        }

        // 4 K-quarters of 16 dim-pairs (32 dims) each: 0-conflict XOR-swizzled sK[16][128]
#pragma unroll
        for (int qtr = 0; qtr < 4; ++qtr) {
            __syncthreads();
            const int k_word_base = qtr * 16 + w4 * 4;
#pragma unroll
            for (int half_b = 0; half_b < 2; ++half_b) {
                const int b_loc = half_b * 64 + b_ld;
                const int64_t b_glob = b0 + b_loc;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                if (b_glob < b_cap) {
                    kv = __ldg(reinterpret_cast<const uint4*>(k_f16 + b_glob * 64 + k_word_base));
                }
                const int blk_g = b_loc >> 2;
                const int blk_l = b_loc & 3;
                const int col_swz = ((blk_g ^ (w4 << 1)) << 2) | blk_l;
                tp_hip_f16x2_t f0, f1, f2, f3;
                __builtin_memcpy(&f0, &kv.x, 4);
                __builtin_memcpy(&f1, &kv.y, 4);
                __builtin_memcpy(&f2, &kv.z, 4);
                __builtin_memcpy(&f3, &kv.w, 4);
                M.sK[w4 * 4 + 0][col_swz] = f0;
                M.sK[w4 * 4 + 1][col_swz] = f1;
                M.sK[w4 * 4 + 2][col_swz] = f2;
                M.sK[w4 * 4 + 3][col_swz] = f3;
            }
            __syncthreads();

            const int kbase = qtr * 16;
#pragma unroll 4
            for (int k = 0; k < 16; ++k) {
                const int swz = ((k >> 2) & 3) << 1;
                const int c0 = ((cb * 2 + 0) ^ swz) << 2;
                const int c1 = ((cb * 2 + 1) ^ swz) << 2;
                const uint4 kp0 = *reinterpret_cast<const uint4*>(&M.sK[k][c0]);
                const uint4 kp1 = *reinterpret_cast<const uint4*>(&M.sK[k][c1]);
                const uint4 qp = *reinterpret_cast<const uint4*>(&M.sQ[rq][kbase + k][0]);
                tp_hip_f16x2_t kk[8], qh[4];
                __builtin_memcpy(&kk[0], &kp0, 16);
                __builtin_memcpy(&kk[4], &kp1, 16);
                __builtin_memcpy(&qh[0], &qp, 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[0][j] = tp_hip_fdot2(qh[0], kk[j], acc[0][j]);
                    acc[1][j] = tp_hip_fdot2(qh[1], kk[j], acc[1][j]);
                    acc[2][j] = tp_hip_fdot2(qh[2], kk[j], acc[2][j]);
                    acc[3][j] = tp_hip_fdot2(qh[3], kk[j], acc[3][j]);
                }
            }
        }

        if (qi < nq && nbq > 0) {
            float out8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float skj = M.sScaleK[cb * 8 + j];
                const float d0 = (acc[0][j] * sq0) * skj;
                const float d1 = (acc[1][j] * sq1) * skj;
                const float d2 = (acc[2][j] * sq2) * skj;
                const float d3 = (acc[3][j] * sq3) * skj;
                out8[j] = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                          (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            }
            if constexpr (MODE != 2) {
                const int64_t bc = b0 + cb * 8;
                const int64_t slot0 = (MODE == 0) ? bc : ((int64_t) ti * HP9_NB + cb * 8);
                if (bc + 7 < nbq && bc + 7 < b_cap && (slot0 & 3) == 0 && (stride & 3) == 0) {
                    float* dst = buf_out + qi * stride + slot0;
                    *reinterpret_cast<float4*>(dst) = make_float4(out8[0], out8[1], out8[2], out8[3]);
                    *reinterpret_cast<float4*>(dst + 4) = make_float4(out8[4], out8[5], out8[6], out8[7]);
                } else {
                    float* dst = buf_out + qi * stride + slot0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (bc + j < nbq && bc + j < b_cap) dst[j] = out8[j];
                    }
                }
            } else {
                // MODE == 2: Online register pruning! Lanes 0..15 own rq_even, lanes 16..31 own rq_odd!
                const float thr = M.sThr[rq];
                const float2 pq = M.sQc[rq];
                const int64_t bc = b0 + cb * 8;
                uint32_t kmask = 0u;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int64_t b = bc + j;
                    if (b < nbq && b < b_cap) {
                        const float s1 = out8[j];
                        const float e = hp9_eps_safe(s1, pq.x, pq.y, M.u.sNormK[cb * 8 + j]);
                        if (!isfinite(s1) || !(e <= tp::kMaxEps) || (s1 + e >= thr)) kmask |= (1u << j);
                    }
                }
                const int my_cnt = __popc(kmask);
                int incl = my_cnt;
                {
                    int y = __shfl_up(incl, 1, 32); if (cb >= 1) incl += y;
                    y = __shfl_up(incl, 2, 32);     if (cb >= 2) incl += y;
                    y = __shfl_up(incl, 4, 32);     if (cb >= 4) incl += y;
                    y = __shfl_up(incl, 8, 32);     if (cb >= 8) incl += y;
                }
                const int excl = incl - my_cnt;
                const int half_top_lane = (lane & 16) | 15;
                const int tot = __shfl(incl, half_top_lane, 32);
                if (tot > 0) {
                    int base = 0;
                    if (cb == 15) base = atomicAdd(&d_surv_cnt[qi], tot);
                    base = __shfl(base, half_top_lane, 32);
                    if (base + tot > HP9_SURV_CAP) {
                        if (cb == 15) atomicExch(&d_overflow[qi], 1);
                    } else if (kmask != 0u) {
                        uint2* dst = surv_out + qi * HP9_SURV_CAP + base + excl;
                        int wp = 0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (kmask & (1u << j)) {
                                dst[wp++] = make_uint2((uint32_t) (bc + j), __float_as_uint(out8[j]));
                            }
                        }
                    }
                }
            }
        }
    }
}

#if SLENDER_SEL_GFX11 || SLENDER_SEL_GFX12
typedef _Float16 hp9_wh_t __attribute__((ext_vector_type(SEL_KL)));

__device__ __forceinline__ sel_f8 hp9_wmma_f16(const hp9_wh_t& a, const hp9_wh_t& b, const sel_f8& c) {
#if SLENDER_SEL_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}

struct __align__(16) SmemHipP9Wmma {
    uint32_t sQ[IDX_HEADS][HP9_QT][IDX_DIM / 2];  // 16,384 B (packed f16x2, 0 sK LDS needed!)
    float sScaleQ[IDX_HEADS][HP9_QT];             //    256 B
    float qn[HP9_QT][IDX_HEADS][3];               //    768 B
    int qfin[HP9_QT][IDX_HEADS];                  //    256 B
    int sNbid[HP9_QT];                            //     64 B
    float sThr[HP9_QT];                           //     64 B
    float2 sQc[HP9_QT];                           //    128 B
};

// RDNA3/4 (gfx11xx/gfx120x) Native FP16 WMMA Pass-1 scorer (QT=16 x NB=64, 4 waves x 16 blocks, 0 sK LDS):
template <int MODE>
__global__ void __launch_bounds__(128, 2)
hip_p9_score1_wmma_kernel(const uint32_t* __restrict__ k_f16, const float* __restrict__ k_scale,
                          const float2* __restrict__ k_norm, const float* __restrict__ q_idx,
                          const int32_t* __restrict__ steps, int64_t nq, int64_t stride,
                          int64_t b_hi_start, int64_t reach, int total_tiles, int iter_per_cta,
                          float* __restrict__ buf_out, float2* __restrict__ qc_out, int* __restrict__ qbad_out,
                          const float* __restrict__ d_thresh, int32_t* __restrict__ d_surv_cnt,
                          int32_t* __restrict__ d_overflow) {
    __shared__ SmemHipP9Wmma M;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * HP9_QT;
    const bool compute_qc = (MODE != 2) && (blockIdx.y == 0);

    if (t < HP9_QT) {
        const int64_t qi = q0 + t;
        int nb = 0;
        if (qi < nq) {
            const int32_t* st = steps + qi * kStepCount;
            nb = (st[kStepNKv] > st[kStepWidth]) ? st[kStepNBid] : 0;
        }
        M.sNbid[t] = nb;
        if constexpr (MODE == 2) {
            M.sThr[t] = (qi < nq) ? __ldg(d_thresh + qi) : 0.0f;
            M.sQc[t] = (qi < nq) ? __ldg(qc_out + qi) : make_float2(0.0f, 0.0f);
        }
    }
    __syncthreads();

    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < HP9_QT; ++i) hi_nbid = max(hi_nbid, M.sNbid[i]);
    const int64_t b_lim = (int64_t) hi_nbid < reach ? (int64_t) hi_nbid : reach;

    const int tile_first = (int) blockIdx.y * iter_per_cta;
    auto tile_to_b0 = [&](int ti) -> int64_t {
        if constexpr (MODE == 0) return (int64_t) ti * HP9_WMMA_NB;
        else if constexpr (MODE == 1) {
            constexpr int LO_T = HP9_W0_LO / HP9_WMMA_NB;
            return (ti < LO_T) ? ((int64_t) ti * HP9_WMMA_NB) : (b_hi_start + (int64_t) (ti - LO_T) * HP9_WMMA_NB);
        } else {
            return (int64_t) HP9_W0_LO + (int64_t) ti * HP9_WMMA_NB;
        }
    };
    if (!compute_qc) {
        if (b_lim <= 0 || tile_first >= total_tiles) return;
        const int64_t b_first = tile_to_b0(tile_first);
        if constexpr (MODE == 1) {
            if (b_first >= b_lim && tile_first >= (HP9_W0_LO / HP9_WMMA_NB)) return;
        } else {
            if (b_first >= b_lim) return;
        }
    }
    if (b_lim <= 0) {
        if (compute_qc && t < HP9_QT && q0 + t < nq) {
            qc_out[q0 + t] = make_float2(0.0f, 0.0f);
            qbad_out[q0 + t] = 0;
        }
        return;
    }

    // Stage all 64 (head, query) rows: 2 threads per row (r = t >> 1, g2 = t & 1).
    {
        const int r = t >> 1, g2 = t & 1;
        const int qr = r >> 2, hh = r & 3;
        const bool q_valid = (q0 + qr < nq) && (M.sNbid[qr] > 0);
        const float4* qptr = reinterpret_cast<const float4*>(
            q_idx + (q_valid ? (q0 + qr) : 0) * (IDX_HEADS * IDX_DIM) + hh * IDX_DIM);
        float4 qv[16];
        float mq = 0.0f;
        int fin = 1;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int c = u * 2 + g2;
            const float4 v = q_valid ? __ldg(qptr + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[u] = v;
            fin &= (isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w)) ? 1 : 0;
            mq = fmaxf(mq, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        mq = fmaxf(mq, qsa_dpp_xor_f32<1>(mq));
        fin &= qsa_dpp_xor_i32<1>(fin);
        float sq = 1.0f, iq = 1.0f;
        if (fin) tp_hip_pow2_scale(mq, sq, iq);
        if (g2 == 0) M.sScaleQ[hh][qr] = sq;

        float sq2 = 0.0f, sqh2 = 0.0f, srq2 = 0.0f;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int c = u * 2 + g2;
            const float4 v = qv[u];
            const tp_hip_f16x2_t h0 = fin ? tp_hip_f16x2_t{static_cast<_Float16>(v.x * iq), static_cast<_Float16>(v.y * iq)}
                                          : tp_hip_f16x2_t{static_cast<_Float16>(0.f), static_cast<_Float16>(0.f)};
            const tp_hip_f16x2_t h1 = fin ? tp_hip_f16x2_t{static_cast<_Float16>(v.z * iq), static_cast<_Float16>(v.w * iq)}
                                          : tp_hip_f16x2_t{static_cast<_Float16>(0.f), static_cast<_Float16>(0.f)};
            uint32_t p0, p1;
            __builtin_memcpy(&p0, &h0, 4);
            __builtin_memcpy(&p1, &h1, 4);
            M.sQ[hh][qr][2 * c + 0] = p0;
            M.sQ[hh][qr][2 * c + 1] = p1;
            if (compute_qc) {
                const float vx[4] = {v.x, v.y, v.z, v.w};
                const float hx[4] = {sq * static_cast<float>(h0[0]), sq * static_cast<float>(h0[1]),
                                     sq * static_cast<float>(h1[0]), sq * static_cast<float>(h1[1])};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sq2 = fmaf(vx[j], vx[j], sq2);
                    sqh2 = fmaf(hx[j], hx[j], sqh2);
                    const float rq_j = vx[j] - hx[j];
                    srq2 = fmaf(rq_j, rq_j, srq2);
                }
            }
        }
        if (compute_qc) {
            sq2 += qsa_dpp_xor_f32<1>(sq2);
            sqh2 += qsa_dpp_xor_f32<1>(sqh2);
            srq2 += qsa_dpp_xor_f32<1>(srq2);
            if (g2 == 0) {
                M.qn[qr][hh][0] = sqrtf(sq2) * HP9_NORM_UP;
                M.qn[qr][hh][1] = sqrtf(sqh2) * HP9_NORM_UP;
                M.qn[qr][hh][2] = sqrtf(srq2) * HP9_NORM_UP;
                M.qfin[qr][hh] = fin;
            }
        }
    }
    __syncthreads();

    if (compute_qc && t < HP9_QT && q0 + t < nq) {
        if (M.sNbid[t] <= 0) {
            qc_out[q0 + t] = make_float2(0.0f, 0.0f);
            qbad_out[q0 + t] = 0;
        } else {
            int all_fin = 1;
            float sum_q = 0.0f, sum_qh = 0.0f, sum_rq = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                all_fin &= M.qfin[t][hh];
                sum_q += M.qn[t][hh][0];
                sum_qh += M.qn[t][hh][1];
                sum_rq += M.qn[t][hh][2];
            }
            const float Pf = sum_qh * (1.0f + HP9_G_P1) * HP9_SLACK;
            const float Qf = (sum_rq + HP9_G_FP32 * sum_q + HP9_G_P1 * sum_qh) * HP9_SLACK;
            const int bad = (!all_fin || !(Pf <= tp::kMaxEps) || !(Qf <= tp::kMaxEps)) ? 1 : 0;
            qc_out[q0 + t] = bad ? make_float2(0.0f, 0.0f) : make_float2(Pf, Qf);
            qbad_out[q0 + t] = bad;
        }
    }

    const int64_t qi = q0 + l16;
    const int nbq = M.sNbid[l16];
    const float sq0 = M.sScaleQ[0][l16], sq1 = M.sScaleQ[1][l16];
    const float sq2 = M.sScaleQ[2][l16], sq3 = M.sScaleQ[3][l16];
    uint2* surv_out = (MODE == 2) ? reinterpret_cast<uint2*>(buf_out) : nullptr;

    for (int it = 0; it < iter_per_cta; ++it) {
        const int ti = tile_first + it;
        if (ti >= total_tiles) break;
        const int64_t b_tile = tile_to_b0(ti);
        const int64_t b_cap = (MODE == 1 && ti < (HP9_W0_LO / HP9_WMMA_NB))
                                  ? (b_lim < HP9_W0_LO ? b_lim : (int64_t) HP9_W0_LO)
                                  : (MODE == 2 ? (b_lim < b_hi_start ? b_lim : b_hi_start) : b_lim);
        const int64_t b0 = b_tile + (int64_t) warp * 16;
        if (b0 >= b_cap) {
            if constexpr (MODE == 1) continue;
            else break;
        }
        const int64_t row = b0 + l16;
        const bool rv = row < b_cap;
        const uint32_t* kp = k_f16 + (rv ? row : 0) * 64 + (SEL_KOFF(g) / 2);

        sel_f8 acc[IDX_HEADS];
#pragma unroll
        for (int hh = 0; hh < IDX_HEADS; ++hh) acc[hh] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 2
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            uint32_t kw[SEL_KL / 2];
#pragma unroll
            for (int j = 0; j < SEL_KL / 2; ++j) kw[j] = rv ? __ldg(kp + kk * 8 + j) : 0u;
            hp9_wh_t afrag;
            __builtin_memcpy(&afrag, kw, sizeof(afrag));
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                uint32_t qw[SEL_KL / 2];
                const uint32_t* qs = &M.sQ[hh][l16][kk * 8 + (SEL_KOFF(g) / 2)];
#pragma unroll
                for (int j = 0; j < SEL_KL / 2; ++j) qw[j] = qs[j];
                hp9_wh_t bfrag;
                __builtin_memcpy(&bfrag, qw, sizeof(bfrag));
                acc[hh] = hp9_wmma_f16(afrag, bfrag, acc[hh]);
            }
        }

        if (qi < nq && nbq > 0) {
            float out8[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                const float skj = (b < b_cap) ? __ldg(k_scale + b) : 0.0f;
                const float d0 = (acc[0][i] * sq0) * skj;
                const float d1 = (acc[1][i] * sq1) * skj;
                const float d2 = (acc[2][i] * sq2) * skj;
                const float d3 = (acc[3][i] * sq3) * skj;
                out8[i] = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                          (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
            }
            if constexpr (MODE != 2) {
                const int64_t slot_base = (MODE == 0) ? b0 : ((int64_t) ti * HP9_WMMA_NB + (int64_t) warp * 16);
                float* dst = buf_out + qi * stride + slot_base;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = SEL_ROW(i, g);
                    if (b0 + r_loc < nbq && b0 + r_loc < b_cap) dst[r_loc] = out8[i];
                }
            } else {
                const float thr = M.sThr[l16];
                const float2 pq = M.sQc[l16];
                uint32_t kmask = 0u;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t b = b0 + SEL_ROW(i, g);
                    if (b < nbq && b < b_cap) {
                        const float s1 = out8[i];
                        const float e = hp9_eps_safe(s1, pq.x, pq.y, __ldg(k_norm + b));
                        if (!isfinite(s1) || !(e <= tp::kMaxEps) || (s1 + e >= thr)) kmask |= (1u << i);
                    }
                }
                const int my_cnt = __popc(kmask);
                const int peer_cnt = qsa_dpp_xor_i32<16>(my_cnt);
                const int tot = my_cnt + peer_cnt;
                if (tot > 0) {
                    int base = 0;
                    if (g == 0) base = atomicAdd(&d_surv_cnt[qi], tot);
                    const int base_peer = qsa_dpp_xor_i32<16>(base);
                    if (g == 1) base = base_peer;
                    if (base + tot > HP9_SURV_CAP) {
                        if (g == 0) atomicExch(&d_overflow[qi], 1);
                    } else if (kmask != 0u) {
                        uint2* dst = surv_out + qi * HP9_SURV_CAP + base + (g == 1 ? peer_cnt : 0);
                        int wp = 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (kmask & (1u << i)) {
                                dst[wp++] = make_uint2((uint32_t) (b0 + SEL_ROW(i, g)), __float_as_uint(out8[i]));
                            }
                        }
                    }
                }
            }
        }
    }
}
#endif

// Wave-0 seed threshold + in-place compaction (for > 36K ctx):
struct SmemHipP9Seed {
    Hp9RpartStorage rp;
    uint64_t sel[HP9_RPART_KMAX];
    uint64_t wmin[8];
    uint2 tmp[HP9_W0_SMEM_CAP];
    int misc[4];
};
static_assert(sizeof(SmemHipP9Seed) <= 32768, "SmemHipP9Seed <= 32 KiB");

__global__ void __launch_bounds__(HP9_RPART_T, 2)
hip_p9_seed_compact_kernel(const int32_t* __restrict__ steps, const float2* __restrict__ k_norm,
                           const float2* __restrict__ qc_buf, const int* __restrict__ qbad_buf,
                           int64_t b_hi_start, int64_t w0_count,
                           float* __restrict__ buf, float* __restrict__ d_thresh,
                           int32_t* __restrict__ d_surv_cnt, int32_t* __restrict__ d_overflow) {
    __shared__ SmemHipP9Seed m;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (n_kv <= width || __ldg(qbad_buf + qi) != 0) {
        if (tid == 0) {
            d_thresh[qi] = 0.0f;
            d_surv_cnt[qi] = 0;
            d_overflow[qi] = (n_kv <= width) ? 0 : 1;
        }
        return;
    }
    const int K_full = (width + R - 1) / R;
    const int lo_cnt = n_bid < HP9_W0_LO ? n_bid : HP9_W0_LO;
    const int hi_cnt = n_bid > b_hi_start ? (int) (n_bid - b_hi_start) : 0;
    const int avail = lo_cnt + hi_cnt;
    if (avail < K_full || w0_count > HP9_W0_CAP) {
        if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
        return;
    }

    const float* w0_row = buf + qi * (HP9_SURV_CAP * 2);
    const float2 qcv = __ldg(qc_buf + qi);
    const float Pf = qcv.x, Qf = qcv.y;

    auto slot_to_blk = [&](int i) -> int { return (i < lo_cnt) ? i : (int) (b_hi_start + (i - lo_cnt)); };
    auto slot_of = [&](int i) -> int { return (i < lo_cnt) ? i : (HP9_W0_LO + (i - lo_cnt)); };
    auto min_sel = [&]() -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_full; i += HP9_RPART_T) if (m.sel[i] < mn) mn = m.sel[i];
        mn = hp9_warp_min_u64(mn);
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    {
        uint64_t keys[HP9_RPART_ITEMS];
        const int p0 = avail < HP9_RPART_PART ? avail : HP9_RPART_PART;
        int bad_loc = 0;
#pragma unroll
        for (int j = 0; j < HP9_RPART_ITEMS; ++j) {
            const int i = j * HP9_RPART_T + tid;
            if (i < p0) {
                const int blk = slot_to_blk(i);
                const float s1 = __ldg(w0_row + slot_of(i));
                const float2 kn = __ldg(k_norm + blk);
                const float eps = hp9_eps_safe(s1, Pf, Qf, kn);
                if (!isfinite(s1) || !(eps <= tp::kMaxEps)) {
                    bad_loc = 1;
                    keys[j] = 0ull;
                } else {
                    const float lv = s1 - eps;
                    keys[j] = hp9_rpart_key(lv > 0.0f ? lv : 0.0f, blk);
                }
            } else {
                keys[j] = 0ull;
            }
        }
        if (__syncthreads_or(bad_loc)) {
            if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
            return;
        }
        hp9_rpart_select_fast(keys, p0, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }

    if (avail > HP9_RPART_PART) {
        uint64_t kth_min = min_sel();
        uint64_t* cand64 = reinterpret_cast<uint64_t*>(m.tmp);
        int cand_cnt = 0;
        auto flush_cand = [&]() {
            if (cand_cnt == 0) return;
            const int total_m = K_full + cand_cnt;
            uint64_t mkeys[7];
#pragma unroll
            for (int j = 0; j < 7; ++j) {
                const int idx = j * HP9_RPART_T + tid;
                if (idx < K_full) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = cand64[idx - K_full];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            hp9_rpart_select_fast(mkeys, total_m, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            __syncthreads();
            kth_min = min_sel();
            cand_cnt = 0;
        };
        for (int base_i = HP9_RPART_PART; base_i < avail; base_i += 1024) {
            const int cnt = (avail - base_i) < 1024 ? (avail - base_i) : 1024;
            uint64_t loc[4];
            uint32_t cmask = 0u;
            int bloc = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = j * HP9_RPART_T + tid;
                if (i < cnt) {
                    const int gi = base_i + i;
                    const int blk = slot_to_blk(gi);
                    const float s1 = __ldg(w0_row + slot_of(gi));
                    const float2 kn = __ldg(k_norm + blk);
                    const float eps = hp9_eps_safe(s1, Pf, Qf, kn);
                    if (!isfinite(s1) || !(eps <= tp::kMaxEps)) { bloc = 1; }
                    else {
                        const float lv = s1 - eps;
                        const uint64_t kv = hp9_rpart_key(lv > 0.0f ? lv : 0.0f, blk);
                        if (kv > kth_min) { cmask |= (1u << j); loc[j] = kv; }
                    }
                }
            }
            if (__syncthreads_or(bloc)) {
                if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
                return;
            }
            int add = 0;
            const int pos = hp9_excl_scan(__popc(cmask), m.rp.scan_w, add);
            if (add == 0) continue;
            if (cand_cnt + add > 1024) flush_cand();
            if (cmask != 0u) {
                int wp = cand_cnt + pos;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (cmask & (1u << j)) cand64[wp++] = loc[j];
            }
            cand_cnt += add;
            __syncthreads();
        }
        flush_cand();
    }

    const uint64_t gmn = min_sel();
    const uint32_t k_ord = (uint32_t) (gmn >> 32);
    const float T_seed = tp_hip_key_float(k_ord);

    int n_surv = 0;
    for (int base_i = 0; base_i < avail; base_i += HP9_RPART_PART) {
        const int cnt = (avail - base_i) < HP9_RPART_PART ? (avail - base_i) : HP9_RPART_PART;
        uint32_t kmask = 0u;
        int32_t blk_l[HP9_RPART_ITEMS];
        float s1_l[HP9_RPART_ITEMS];
#pragma unroll
        for (int j = 0; j < HP9_RPART_ITEMS; ++j) {
            const int i = j * HP9_RPART_T + tid;
            if (i < cnt) {
                const int gi = base_i + i;
                const int blk = slot_to_blk(gi);
                const float s1 = __ldg(w0_row + slot_of(gi));
                const float2 kn = __ldg(k_norm + blk);
                const float eps = hp9_eps_safe(s1, Pf, Qf, kn);
                if (s1 + eps >= T_seed) {
                    kmask |= (1u << j);
                    blk_l[j] = blk;
                    s1_l[j] = s1;
                }
            }
        }
        int add = 0;
        const int pos = hp9_excl_scan(__popc(kmask), m.rp.scan_w, add);
        if (n_surv + add > HP9_W0_SMEM_CAP) {
            if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
            return;
        }
        if (kmask != 0u) {
            int wp = n_surv + pos;
#pragma unroll
            for (int j = 0; j < HP9_RPART_ITEMS; ++j)
                if (kmask & (1u << j)) m.tmp[wp++] = make_uint2((uint32_t) blk_l[j], __float_as_uint(s1_l[j]));
        }
        n_surv += add;
    }
    __syncthreads();
    if (n_surv < K_full) {
        if (tid == 0) { d_thresh[qi] = 0.0f; d_surv_cnt[qi] = 0; d_overflow[qi] = 1; }
        return;
    }
    uint2* surv_dst = reinterpret_cast<uint2*>(buf) + qi * HP9_SURV_CAP;
    for (int i = tid; i < n_surv; i += HP9_RPART_T) surv_dst[i] = m.tmp[i];
    if (tid == 0) {
        d_thresh[qi] = T_seed;
        d_surv_cnt[qi] = n_surv;
        d_overflow[qi] = 0;
    }
}

struct SmemHipP9Emit {
    Hp9RpartStorage rp;
    uint64_t sel[HP9_RPART_KMAX];
    uint64_t wmin[8];
    int32_t cert_in[HP9_RPART_KMAX];
    union {
        struct {
            int32_t blk[HP9_CAND_CAP];
            uint32_t lo_k[HP9_CAND_CAP];
            uint32_t hi_k[HP9_CAND_CAP];
        } sc;
        struct {
            float sQ[IDX_HEADS * IDX_DIM];
            int32_t border_blk[HP9_CAND_CAP];
            uint64_t border_key[HP9_CAND_CAP];
        } res;
        struct {
            float sQ[IDX_HEADS * IDX_DIM];
            uint64_t chunk[512];
        } fb;
        uint64_t cand[HP9_RPART_CAND];
        uint32_t bits[HP9_RPART_WIN_WORDS];
    } u;
    float s_tail_score;
    int misc[4];
};
static_assert(sizeof(SmemHipP9Emit) <= 32768, "SmemHipP9Emit <= 32 KiB -> 2 CTAs/CU on RDNA2");

__device__ void hp9_combine_and_emit(SmemHipP9Emit& m, int n_cert_in, int K_have, int rem_width, int n_bid, int w_tail,
                                     float tail_score, int width, int32_t* __restrict__ out) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    auto min_sel = [&](int K_n, uint64_t skip_key) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += HP9_RPART_T) {
            const uint64_t v = m.sel[i];
            if (v != skip_key && v < mn) mn = v;
        }
        mn = hp9_warp_min_u64(mn);
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    const int K_rem = (rem_width + R - 1) / R;
    const uint64_t min0 = K_have > 0 ? min_sel(K_have, 0ull) : 0ull;
    int cutoff_blk = K_have > 0 ? hp9_rpart_id(min0) : -1;
    int cutoff_cells = rem_width - (K_rem - 1) * R;
    int tail_emit = 0;
    uint64_t drop_key = 0ull;
    bool filter_gt_tail = false;
    uint64_t tail_key = 0ull;

    if (w_tail > 0) {
        tail_key = hp9_rpart_key(tail_score, n_bid);
        int my_gt = 0;
        for (int i = tid; i < K_have; i += HP9_RPART_T) my_gt += (int) (m.sel[i] > tail_key);
        int tail_better = 0;
        (void) hp9_excl_scan(my_gt, m.rp.scan_w, tail_better);
        if (tail_better * R < rem_width) {
            const int rem = rem_width - tail_better * R;
            if (rem <= w_tail) {
                filter_gt_tail = true;
                cutoff_blk = -1;
                cutoff_cells = R;
                tail_emit = rem;
            } else {
                tail_emit = w_tail;
                const int from_c = rem_width - w_tail;
                const int K_c = (from_c + R - 1) / R;
                if (K_c == K_have) {
                    cutoff_blk = K_have > 0 ? hp9_rpart_id(min0) : -1;
                    cutoff_cells = from_c - (K_c - 1) * R;
                } else {
                    drop_key = min0;
                    const uint64_t min1 = min_sel(K_have, min0);
                    cutoff_blk = hp9_rpart_id(min1);
                    cutoff_cells = from_c - (K_c - 1) * R;
                }
            }
        }
    }

    int run_base = 0;
    for (int wb0 = 0; wb0 < n_bid; wb0 += HP9_RPART_WIN_BLOCKS) {
        const int wlim = (n_bid - wb0) < HP9_RPART_WIN_BLOCKS ? (n_bid - wb0) : HP9_RPART_WIN_BLOCKS;
        const int words = (wlim + 31) / 32;
        for (int i = tid; i < words; i += HP9_RPART_T) m.u.bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n_cert_in; i += HP9_RPART_T) {
            const int b = m.cert_in[i] - wb0;
            if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
        }
        for (int i = tid; i < K_have; i += HP9_RPART_T) {
            const uint64_t k = m.sel[i];
            if (k == drop_key) continue;
            if (filter_gt_tail && !(k > tail_key)) continue;
            const int b = hp9_rpart_id(k) - wb0;
            if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        const int per = (words + HP9_RPART_T - 1) / HP9_RPART_T;
        const int w0 = tid * per;
        const int w1 = (w0 + per < words) ? (w0 + per) : words;
        int c = 0;
        for (int w = w0; w < w1; ++w) c += __popc(m.u.bits[w]);
        int win_total = 0;
        int run = run_base + hp9_excl_scan(c, m.rp.scan_w, win_total);
        for (int w = w0; w < w1; ++w) {
            uint32_t bm = m.u.bits[w];
            while (bm != 0u) {
                const int bit = __ffs((int) bm) - 1;
                bm &= bm - 1u;
                const int b = wb0 + w * 32 + bit;
                int at = run * R;
                if (cutoff_blk >= 0 && b > cutoff_blk) at -= (R - cutoff_cells);
                const int nc = (b == cutoff_blk) ? cutoff_cells : R;
                for (int k = 0; k < nc; ++k) out[at + k] = b * R + k;
                ++run;
            }
        }
        run_base += win_total;
        if (wb0 + HP9_RPART_WIN_BLOCKS < n_bid) __syncthreads();
    }
    if (tail_emit > 0) {
        const int head = width - tail_emit;
        for (int k = tid; k < tail_emit; k += HP9_RPART_T) out[head + k] = n_bid * R + k;
    }
}

// Shared exact Pass-2 resolution + borderline exact IEEE FP32 rescore + ascending emit.
// PRUNED == false: reads dense L2 s1_buf[qi * stride + b] (<= 36K ctx).
// PRUNED == true:  reads compact survivors surv_buf[qi * HP9_SURV_CAP + i] (> 36K ctx: 50K/150K/262K).
template <bool FP16, bool PRUNED>
__global__ void __launch_bounds__(HP9_RPART_T, 2)
hip_p9_pass2_emit_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                         const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                         const float2* __restrict__ k_norm, const float* __restrict__ s1_buf,
                         const uint2* __restrict__ surv_buf, const int32_t* __restrict__ d_surv_cnt,
                         const int32_t* __restrict__ d_overflow, const float2* __restrict__ qc_buf,
                         const int* __restrict__ qbad_buf, int64_t stride, int64_t cap,
                         int32_t* __restrict__ ids) {
    __shared__ SmemHipP9Emit m;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (n_kv <= width) {
        for (int j = tid; j < n_kv; j += HP9_RPART_T) out[j] = j;
        return;
    }
    const int w_tail = n_kv - n_bid * R;
    const int K_full = (width + R - 1) / R;
    const int K_min = (width - w_tail + R - 1) / R;
    const float2 qcv = __ldg(qc_buf + qi);
    const float Pf = qcv.x, Qf = qcv.y;

    const float* sc = PRUNED ? nullptr : (s1_buf + qi * stride);
    const uint2* surv_row = PRUNED ? (surv_buf + qi * HP9_SURV_CAP) : nullptr;
    const int n_items = PRUNED ? __ldg(d_surv_cnt + qi) : n_bid;
    const int ovf = (PRUNED ? __ldg(d_overflow + qi) : 0) | __ldg(qbad_buf + qi);

    if (tid == 0) {
        m.misc[0] = (ovf != 0 || n_items < K_full || (PRUNED && n_items > HP9_SURV_CAP)) ? 1 : 0;
    }
    __syncthreads();

    auto min_sel = [&](int K_n) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += HP9_RPART_T) {
            const uint64_t v = m.sel[i];
            if (v < mn) mn = v;
        }
        mn = hp9_warp_min_u64(mn);
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    if (m.misc[0] == 0) {
        const int p0 = n_items < HP9_RPART_PART ? n_items : HP9_RPART_PART;
        int bad_loc = 0;
        {
            uint64_t keys[HP9_RPART_ITEMS];
#pragma unroll
            for (int j = 0; j < HP9_RPART_ITEMS; ++j) {
                const int i = j * HP9_RPART_T + tid;
                if (i < p0) {
                    int blk;
                    float s1;
                    if constexpr (PRUNED) {
                        const uint2 e = __ldg(surv_row + i);
                        blk = (int) e.x;
                        s1 = __uint_as_float(e.y);
                    } else {
                        blk = i;
                        s1 = __ldg(sc + i);
                    }
                    const float2 kn = __ldg(k_norm + blk);
                    const float eps = hp9_eps_safe(s1, Pf, Qf, kn);
                    if (!isfinite(s1) || !(eps <= tp::kMaxEps)) {
                        bad_loc = 1;
                        keys[j] = 0ull;
                    } else {
                        keys[j] = hp9_rpart_key(s1 - eps, blk);
                    }
                } else {
                    keys[j] = 0ull;
                }
            }
            if (__syncthreads_or(bad_loc)) {
                if (tid == 0) m.misc[0] = 1;
                __syncthreads();
            } else {
                hp9_rpart_select_fast(keys, p0, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
                __syncthreads();
            }
        }
        if (m.misc[0] == 0 && n_items > HP9_RPART_PART) {
            uint64_t kth_min = min_sel(K_full);
            int cand_cnt = 0;
            auto flush_cand = [&]() {
                if (cand_cnt == 0) return;
                const int total_m = K_full + cand_cnt;
                uint64_t mkeys[7];
#pragma unroll
                for (int j = 0; j < 7; ++j) {
                    const int idx = j * HP9_RPART_T + tid;
                    if (idx < K_full) mkeys[j] = m.sel[idx];
                    else if (idx < total_m) mkeys[j] = m.u.cand[idx - K_full];
                    else mkeys[j] = 0ull;
                }
                __syncthreads();
                hp9_rpart_select_fast(mkeys, total_m, K_full, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
                __syncthreads();
                kth_min = min_sel(K_full);
                cand_cnt = 0;
            };
            for (int base_i = HP9_RPART_PART; base_i < n_items; base_i += HP9_RPART_PART) {
                const int pcnt = (n_items - base_i) < HP9_RPART_PART ? (n_items - base_i) : HP9_RPART_PART;
                uint64_t keys[HP9_RPART_ITEMS];
                uint32_t surv_mask = 0u;
                int bloc = 0;
#pragma unroll
                for (int j = 0; j < HP9_RPART_ITEMS; ++j) {
                    const int i = j * HP9_RPART_T + tid;
                    if (i < pcnt) {
                        int blk;
                        float s1;
                        if constexpr (PRUNED) {
                            const uint2 e = __ldg(surv_row + base_i + i);
                            blk = (int) e.x;
                            s1 = __uint_as_float(e.y);
                        } else {
                            blk = base_i + i;
                            s1 = __ldg(sc + blk);
                        }
                        const float2 kn = __ldg(k_norm + blk);
                        const float eps = hp9_eps_safe(s1, Pf, Qf, kn);
                        if (!isfinite(s1) || !(eps <= tp::kMaxEps)) {
                            bloc = 1;
                            keys[j] = 0ull;
                        } else {
                            const uint64_t k = hp9_rpart_key(s1 - eps, blk);
                            keys[j] = k;
                            if (k > kth_min) surv_mask |= (1u << j);
                        }
                    } else {
                        keys[j] = 0ull;
                    }
                }
                if (__syncthreads_or(bloc)) {
                    if (tid == 0) m.misc[0] = 1;
                    __syncthreads();
                    break;
                }
                int n_surv = 0;
                const int pos = hp9_excl_scan(__popc(surv_mask), m.rp.scan_w, n_surv);
                if (n_surv == 0) continue;
                if (n_surv <= HP9_RPART_CAND) {
                    if (cand_cnt + n_surv > HP9_RPART_CAND) flush_cand();
                    int wp = cand_cnt + pos;
#pragma unroll
                    for (int j = 0; j < HP9_RPART_ITEMS; ++j)
                        if (surv_mask & (1u << j)) m.u.cand[wp++] = keys[j];
                    cand_cnt += n_surv;
                    __syncthreads();
                    if (cand_cnt >= HP9_RPART_KMAX) flush_cand();
                } else {
                    flush_cand();
                    hp9_rpart_select_fast(keys, pcnt, K_full, m.rp, [&](int r, uint64_t k) { m.u.cand[r] = k; });
                    cand_cnt = K_full;
                    __syncthreads();
                    flush_cand();
                }
            }
            if (m.misc[0] == 0) flush_cand();
        }
    }

    int n_cand = 0;
    if (m.misc[0] == 0) {
        const uint32_t T_lo_key = (uint32_t) (min_sel(K_full) >> 32);
        for (int base_i = 0; base_i < n_items; base_i += HP9_RPART_T) {
            const int i = base_i + tid;
            bool keep = false;
            int blk = -1;
            uint32_t lk = 0u, hk = 0u;
            if (i < n_items) {
                float s1;
                if constexpr (PRUNED) {
                    const uint2 e = __ldg(surv_row + i);
                    blk = (int) e.x;
                    s1 = __uint_as_float(e.y);
                } else {
                    blk = i;
                    s1 = __ldg(sc + blk);
                }
                const float2 kn = __ldg(k_norm + blk);
                const float eps = hp9_eps_safe(s1, Pf, Qf, kn);
                hk = order_key(s1 + eps);
                if (hk >= T_lo_key) {
                    lk = order_key(s1 - eps);
                    keep = true;
                }
            }
            int add = 0;
            const int pos = hp9_excl_scan(keep ? 1 : 0, m.rp.scan_w, add);
            if (n_cand + add > HP9_CAND_CAP) {
                if (tid == 0) m.misc[0] = 1;
                __syncthreads();
                break;
            }
            if (keep) {
                m.u.sc.blk[n_cand + pos] = blk;
                m.u.sc.lo_k[n_cand + pos] = lk;
                m.u.sc.hi_k[n_cand + pos] = hk;
            }
            n_cand += add;
        }
        __syncthreads();
    }

    if (m.misc[0] != 0) {
        // Rare 0-ULP exact IEEE FP32 streaming fallback (non-finite / overflow / all-equal scores).
        const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
        for (int i = tid; i < IDX_HEADS * IDX_DIM; i += HP9_RPART_T) m.u.fb.sQ[i] = qsrc[i];
        __syncthreads();
        if (w_tail > 0 && warp == 0) {
            const float ts = hp9_exact_fp32_dead_score_warp(dead, m.u.fb.sQ, lane) + 1e9f;
            if (lane == 0) m.s_tail_score = ts;
        }
        __syncthreads();
        const float tail_score = w_tail > 0 ? m.s_tail_score : 0.0f;
        int cur_k = 0;
        for (int b0 = 0; b0 < n_bid; b0 += 512) {
            const int cnt = (n_bid - b0) < 512 ? (n_bid - b0) : 512;
            for (int j = warp; j < cnt; j += 8) {
                const float sc_e = hp9_exact_fp32_score_warp<FP16>(pooled, (int64_t) (b0 + j), m.u.fb.sQ, lane);
                if (lane == 0) m.u.fb.chunk[j] = hp9_rpart_key(sc_e, b0 + j);
            }
            __syncthreads();
            const int total_m = cur_k + cnt;
            uint64_t mkeys[5];
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int idx = j * HP9_RPART_T + tid;
                if (idx < cur_k) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = m.u.fb.chunk[idx - cur_k];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            const int take = total_m < K_full ? total_m : K_full;
            hp9_rpart_select_fast(mkeys, total_m, take, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            cur_k = take;
            __syncthreads();
        }
        hp9_combine_and_emit(m, 0, cur_k, width, n_bid, w_tail, tail_score, width, out);
        return;
    }

    // Phase C: find exact T_hi_key (K_min-th largest hi among ~530 survivors).
    constexpr int kCandPerT = (HP9_CAND_CAP + HP9_RPART_T - 1) / HP9_RPART_T;  // 6
    uint32_t lo_r[kCandPerT], hi_r[kCandPerT];
    int32_t blk_r[kCandPerT];
    uint64_t hkeys[kCandPerT];
#pragma unroll
    for (int j = 0; j < kCandPerT; ++j) {
        const int idx = j * HP9_RPART_T + tid;
        if (idx < n_cand) {
            blk_r[j] = m.u.sc.blk[idx];
            lo_r[j] = m.u.sc.lo_k[idx];
            hi_r[j] = m.u.sc.hi_k[idx];
            hkeys[j] = ((uint64_t) hi_r[j] << 32) | (uint32_t) (0xffffffffu - (uint32_t) blk_r[j]);
        } else {
            blk_r[j] = -1; lo_r[j] = 0u; hi_r[j] = 0u; hkeys[j] = 0ull;
        }
    }
    __syncthreads();
    hp9_rpart_select_fast(hkeys, n_cand, K_min, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
    __syncthreads();
    const uint32_t T_hi_key = (uint32_t) (min_sel(K_min) >> 32);

    // Phase D: split into certified-IN (lo > T_hi) and borderline (lo <= T_hi, ~10-30 blocks!).
    uint32_t in_mask = 0u, bd_mask = 0u;
#pragma unroll
    for (int j = 0; j < kCandPerT; ++j) {
        if (blk_r[j] < 0) continue;
        if (lo_r[j] > T_hi_key) in_mask |= (1u << j);
        else bd_mask |= (1u << j);
    }
    int tot_packed = 0;
    const int rank = hp9_excl_scan((__popc(in_mask) << 16) + __popc(bd_mask), m.rp.scan_w, tot_packed);
    const int n_cert_in = tot_packed >> 16;
    const int n_border = tot_packed & 65535;
    int pi = rank >> 16, pb = rank & 65535;
#pragma unroll
    for (int j = 0; j < kCandPerT; ++j) {
        if (in_mask & (1u << j)) m.cert_in[pi++] = blk_r[j];
        if (bd_mask & (1u << j)) m.u.res.border_blk[pb++] = blk_r[j];
    }
    const float* qsrc = q_idx + qi * IDX_HEADS * IDX_DIM;
    for (int i = tid; i < IDX_HEADS * IDX_DIM; i += HP9_RPART_T) m.u.res.sQ[i] = qsrc[i];
    __syncthreads();
    if (w_tail > 0 && warp == 0) {
        const float ts = hp9_exact_fp32_dead_score_warp(dead, m.u.res.sQ, lane) + 1e9f;
        if (lane == 0) m.s_tail_score = ts;
    }

    // Phase E: exact IEEE FP32 rescore of ONLY the ~10-30 borderline blocks (8 warps parallel!).
    for (int j = warp; j < n_border; j += 8) {
        const int blk = m.u.res.border_blk[j];
        const float sc_e = hp9_exact_fp32_score_warp<FP16>(pooled, (int64_t) blk, m.u.res.sQ, lane);
        if (lane == 0) m.u.res.border_key[j] = hp9_rpart_key(sc_e, blk);
    }
    __syncthreads();
    const float tail_score = w_tail > 0 ? m.s_tail_score : 0.0f;

    // Phase F: exact top-K_rem over borderline blocks + ascending bitmap emit (0-ULP memcmp == 0!).
    const int rem_width = width - n_cert_in * R;
    const int K_rem = (rem_width + R - 1) / R;
    const int K_have = n_border < K_rem ? n_border : K_rem;
    if (K_have > 0) {
        uint64_t bkeys[kCandPerT];
#pragma unroll
        for (int j = 0; j < kCandPerT; ++j) {
            const int idx = j * HP9_RPART_T + tid;
            bkeys[j] = idx < n_border ? m.u.res.border_key[idx] : 0ull;
        }
        __syncthreads();
        hp9_rpart_select_fast(bkeys, n_border, K_have, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }
    hp9_combine_and_emit(m, n_cert_in, K_have, rem_width, n_bid, w_tail, tail_score, width, out);
}

inline int hp9_cu_count() {
    static int cus[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 28; }
    if (cus[dev] == 0) {
        int c = 0;
        if (cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || c <= 0) c = 28;
        cudaGetLastError();
        cus[dev] = c;
    }
    return cus[dev];
}

inline bool hp9_device_ok() {
    return sel_gfx103_device() || sel_gfx12_device();
}

inline bool hp9_use_wmma() {
#if SLENDER_SEL_GFX11 || SLENDER_SEL_GFX12
    static const bool wmma_ok = [] {
        const char* v = std::getenv("SLENDER_SELECT_1PASS_WMMA");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return wmma_ok && sel_gfx12_device();
#else
    return false;
#endif
}

template <int MODE>
inline void hp9_launch_score1(bool use_wmma, dim3 grid, cudaStream_t st,
                              const uint32_t* k_f16, const float* k_scale, const float2* k_norm,
                              const float* q_idx, const int32_t* steps, int64_t nq, int64_t stride,
                              int64_t b_hi_start, int64_t reach, int total_tiles, int iter_per_cta,
                              float* buf_out, float2* qc_out, int* qbad_out,
                              const float* d_thresh, int32_t* d_surv_cnt, int32_t* d_overflow) {
#if SLENDER_SEL_GFX11 || SLENDER_SEL_GFX12
    if (use_wmma) {
        hip_p9_score1_wmma_kernel<MODE><<<grid, 128, 0, st>>>(
            k_f16, k_scale, k_norm, q_idx, steps, nq, stride, b_hi_start, reach, total_tiles, iter_per_cta,
            buf_out, qc_out, qbad_out, d_thresh, d_surv_cnt, d_overflow);
        return;
    }
#else
    (void) use_wmma;
#endif
    hip_p9_score1_fdot2_kernel<MODE><<<grid, 256, 0, st>>>(
        k_f16, k_scale, k_norm, q_idx, steps, nq, stride, b_hi_start, reach, total_tiles, iter_per_cta,
        buf_out, qc_out, qbad_out, d_thresh, d_surv_cnt, d_overflow);
}

}  // namespace

bool qsa_select_1pass_on() {
    static const bool env_ok = [] {
        const char* v = std::getenv("SLENDER_SELECT_1PASS");
        if (v != nullptr && v[0] == '0' && v[1] == '\0') return false;
        const char* tp = std::getenv("SLENDER_SELECT_TWO_PASS");
        if (tp != nullptr && tp[0] == '0' && tp[1] == '\0') return false;
        return true;
    }();
    return env_ok && hp9_device_ok();
}

uint64_t qsa_select_1pass_key_bytes(int64_t n_blocks) { return hp9_key_layout(n_blocks).total; }

uint64_t qsa_select_1pass_batch_bytes(int64_t nq_batch) {
    (void) nq_batch;
    return HP9_L2_S1_BYTES + 262144ull;
}

int64_t qsa_select_1pass_batch_size(int64_t nq_total, int64_t n_blocks, uint64_t scratch_bytes) {
    const uint64_t kb = hp9_key_layout(n_blocks).total;
    if (scratch_bytes <= kb) return 0;
    const uint64_t avail = scratch_bytes - kb;
    if (n_blocks > HP9_PRUNE_MIN_BLOCKS) {
        if (avail < hp9_pruned_batch_layout(HP9_QT).total) return 0;
        const uint64_t budget = avail > 65536ull
                                    ? ((avail - 65536ull) < HP9_L2_S1_BYTES ? (avail - 65536ull) : HP9_L2_S1_BYTES)
                                    : 0ull;
        int64_t batch = (int64_t) (budget / HP9_BYTES_PER_Q);
        if (batch >= 512) batch = 512;
        else if (batch >= 256) batch = 256;
        else if (batch >= HP9_QT) batch = (batch / HP9_QT) * HP9_QT;
        else return 0;
        if (nq_total > 0 && batch > nq_total) batch = nq_total;
        return batch;
    }
    const int64_t stride = ((n_blocks + 63) / 64) * 64;
    if (stride <= 0 || avail < hp9_s1_batch_layout(HP9_QT, stride).total) return 0;
    const uint64_t s1_budget = avail > 262144ull
                                   ? ((avail - 262144ull) < HP9_L2_S1_BYTES ? (avail - 262144ull) : HP9_L2_S1_BYTES)
                                   : 0ull;
    int64_t batch = (int64_t) (s1_budget / ((uint64_t) stride * 4ull));
    if (batch >= 1024) batch = 1024;
    else if (batch >= 512) batch = 512;
    else if (batch >= 256) batch = 256;
    else if (batch >= HP9_QT) batch = (batch / HP9_QT) * HP9_QT;
    else return 0;
    if (nq_total > 0 && batch > nq_total) batch = nq_total;
    return batch;
}

bool qsa_select_1pass_pack_keys(const float* pooled, int64_t n_blocks, void* key_scratch, uint64_t key_bytes,
                                void* stream, bool pooled_fp16) {
    if (!qsa_select_1pass_on() || n_blocks < 0) return false;
    const Hp9KeyLayout L = hp9_key_layout(n_blocks);
    if (key_scratch == nullptr || key_bytes < L.total || (reinterpret_cast<uintptr_t>(key_scratch) & 15u) != 0)
        return false;
    if (n_blocks == 0) return true;
    uint8_t* base = static_cast<uint8_t*>(key_scratch);
    uint32_t* k_f16 = reinterpret_cast<uint32_t*>(base + L.k_f16);
    float* k_scale = reinterpret_cast<float*>(base + L.k_scale);
    float2* k_norm = reinterpret_cast<float2*>(base + L.k_norm);
    const unsigned grid = (unsigned) ((n_blocks + 7) / 8);
    if (pooled_fp16)
        hip_p9_pack_keys_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, k_f16, k_scale, k_norm);
    else
        hip_p9_pack_keys_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, k_f16, k_scale, k_norm);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_1pass_pack_keys(hip): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_select_1pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, const void* key_scratch,
                      uint64_t key_bytes, void* batch_scratch, uint64_t batch_bytes, void* stream,
                      int64_t active_blocks, bool pooled_fp16) {
    if (nq <= 0) return true;
    if (!qsa_select_1pass_on() || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        qsa_selection_width(kTopkMaxCells, s) > HP9_RPART_KMAX * R || cap < qsa_selection_width(kTopkMaxCells, s))
        return false;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const Hp9KeyLayout KL = hp9_key_layout(max_blocks);
    if (key_scratch == nullptr || key_bytes < KL.total || batch_scratch == nullptr ||
        (reinterpret_cast<uintptr_t>(key_scratch) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(batch_scratch) & 15u) != 0)
        return false;

    const uint8_t* kbase = static_cast<const uint8_t*>(key_scratch);
    const uint32_t* k_f16 = reinterpret_cast<const uint32_t*>(kbase + KL.k_f16);
    const float* k_scale = reinterpret_cast<const float*>(kbase + KL.k_scale);
    const float2* k_norm = reinterpret_cast<const float2*>(kbase + KL.k_norm);
    const cudaStream_t st = (cudaStream_t) stream;
    const bool use_wmma = hp9_use_wmma();
    const int tile_nb = use_wmma ? HP9_WMMA_NB : HP9_NB;

    const int cu_slots = 2 * hp9_cu_count();
    auto pick_iter = [&](int total_t, unsigned qtiles) -> int {
        const int target_btiles = (cu_slots + (int) qtiles - 1) / (int) qtiles;
        int iter = total_t / (target_btiles > 0 ? target_btiles : 1);
        if (iter < 1) iter = 1;
        if (iter > 16) iter = 16;
        return iter;
    };

    const bool use_pruned = (reach > HP9_PRUNE_MIN_BLOCKS);
    if (!use_pruned) {
        const int64_t stride = ((reach + 63) / 64) * 64;
        const uint64_t s1_budget = batch_bytes > 262144ull
                                       ? ((batch_bytes - 262144ull) < HP9_L2_S1_BYTES ? (batch_bytes - 262144ull) : HP9_L2_S1_BYTES)
                                       : 0ull;
        if (stride <= 0 || s1_budget < (uint64_t) stride * 4ull) return false;
        int64_t sub_nb = (int64_t) (s1_budget / ((uint64_t) stride * 4ull));
        if (sub_nb >= HP9_QT) sub_nb = (sub_nb / HP9_QT) * HP9_QT;
        if (sub_nb > 1024) sub_nb = 1024;
        if (sub_nb > nq) sub_nb = nq;
        if (sub_nb <= 0) return false;
        const Hp9S1BatchLayout BL = hp9_s1_batch_layout(sub_nb, stride);
        if (batch_bytes < BL.total) return false;

        uint8_t* bbase = static_cast<uint8_t*>(batch_scratch);
        float* s1_buf = reinterpret_cast<float*>(bbase + BL.s1);
        float2* qc_buf = reinterpret_cast<float2*>(bbase + BL.qc);
        int* qbad_buf = reinterpret_cast<int*>(bbase + BL.qbad);
        const int total_t = (int) ((reach + tile_nb - 1) / tile_nb);

        for (int64_t qoff = 0; qoff < nq; qoff += sub_nb) {
            const int64_t cur_nq = (nq - qoff) < sub_nb ? (nq - qoff) : sub_nb;
            const unsigned qtiles = (unsigned) ((cur_nq + HP9_QT - 1) / HP9_QT);
            const int iter0 = pick_iter(total_t, qtiles);
            const unsigned bt0 = (unsigned) ((total_t + iter0 - 1) / iter0);
            const float* q_sub = q_idx + qoff * IDX_HEADS * IDX_DIM;
            const int32_t* st_sub = steps + qoff * kStepCount;
            int32_t* ids_sub = ids + qoff * cap;

            hp9_launch_score1<0>(use_wmma, dim3(qtiles, bt0), st,
                                 k_f16, k_scale, k_norm, q_sub, st_sub, cur_nq, stride, reach, reach,
                                 total_t, iter0, s1_buf, qc_buf, qbad_buf, nullptr, nullptr, nullptr);
            if (pooled_fp16)
                hip_p9_pass2_emit_kernel<true, false><<<(unsigned) cur_nq, HP9_RPART_T, 0, st>>>(
                    pooled, dead, q_sub, st_sub, k_norm, s1_buf, nullptr, nullptr, nullptr,
                    qc_buf, qbad_buf, stride, cap, ids_sub);
            else
                hip_p9_pass2_emit_kernel<false, false><<<(unsigned) cur_nq, HP9_RPART_T, 0, st>>>(
                    pooled, dead, q_sub, st_sub, k_norm, s1_buf, nullptr, nullptr, nullptr,
                    qc_buf, qbad_buf, stride, cap, ids_sub);
        }
    } else {
        const uint64_t budget = batch_bytes > 65536ull
                                    ? ((batch_bytes - 65536ull) < HP9_L2_S1_BYTES ? (batch_bytes - 65536ull) : HP9_L2_S1_BYTES)
                                    : 0ull;
        int64_t sub_nb = (int64_t) (budget / HP9_BYTES_PER_Q);
        if (sub_nb >= HP9_QT) sub_nb = (sub_nb / HP9_QT) * HP9_QT;
        if (sub_nb > 256) sub_nb = 256;
        if (sub_nb > nq) sub_nb = nq;
        if (sub_nb <= 0) return false;
        const Hp9PrunedBatchLayout BL = hp9_pruned_batch_layout(sub_nb);
        if (batch_bytes < BL.total) return false;

        uint8_t* bbase = static_cast<uint8_t*>(batch_scratch);
        float* buf = reinterpret_cast<float*>(bbase + BL.buf);
        float2* qc_buf = reinterpret_cast<float2*>(bbase + BL.qc);
        int* qbad_buf = reinterpret_cast<int*>(bbase + BL.qbad);
        float* d_thresh = reinterpret_cast<float*>(bbase + BL.thresh);
        int32_t* d_surv_cnt = reinterpret_cast<int32_t*>(bbase + BL.surv_cnt);
        int32_t* d_overflow = reinterpret_cast<int32_t*>(bbase + BL.overflow);

        const int64_t b_hi_start = ((reach - HP9_W0_HI + tile_nb - 1) / tile_nb) * tile_nb;
        const int64_t w0_count = (int64_t) HP9_W0_LO + (reach - b_hi_start);
        const int w0_tiles = (int) ((w0_count + tile_nb - 1) / tile_nb);
        const int w1_tiles = (int) ((b_hi_start - HP9_W0_LO + tile_nb - 1) / tile_nb);

        for (int64_t qoff = 0; qoff < nq; qoff += sub_nb) {
            const int64_t cur_nq = (nq - qoff) < sub_nb ? (nq - qoff) : sub_nb;
            const unsigned qtiles = (unsigned) ((cur_nq + HP9_QT - 1) / HP9_QT);
            const float* q_sub = q_idx + qoff * IDX_HEADS * IDX_DIM;
            const int32_t* st_sub = steps + qoff * kStepCount;
            int32_t* ids_sub = ids + qoff * cap;

            const int iter0 = pick_iter(w0_tiles, qtiles);
            const unsigned bt0 = (unsigned) ((w0_tiles + iter0 - 1) / iter0);
            hp9_launch_score1<1>(use_wmma, dim3(qtiles, bt0), st,
                                 k_f16, k_scale, k_norm, q_sub, st_sub, cur_nq, HP9_SURV_CAP * 2,
                                 b_hi_start, reach, w0_tiles, iter0, buf, qc_buf, qbad_buf,
                                 nullptr, nullptr, nullptr);
            hip_p9_seed_compact_kernel<<<(unsigned) cur_nq, HP9_RPART_T, 0, st>>>(
                st_sub, k_norm, qc_buf, qbad_buf, b_hi_start, w0_count, buf, d_thresh, d_surv_cnt, d_overflow);
            if (w1_tiles > 0) {
                const int iter1 = pick_iter(w1_tiles, qtiles);
                const unsigned bt1 = (unsigned) ((w1_tiles + iter1 - 1) / iter1);
                hp9_launch_score1<2>(use_wmma, dim3(qtiles, bt1), st,
                                     k_f16, k_scale, k_norm, q_sub, st_sub, cur_nq, HP9_SURV_CAP * 2,
                                     b_hi_start, reach, w1_tiles, iter1, buf, qc_buf, qbad_buf,
                                     d_thresh, d_surv_cnt, d_overflow);
            }
            if (pooled_fp16)
                hip_p9_pass2_emit_kernel<true, true><<<(unsigned) cur_nq, HP9_RPART_T, 0, st>>>(
                    pooled, dead, q_sub, st_sub, k_norm, nullptr, reinterpret_cast<const uint2*>(buf),
                    d_surv_cnt, d_overflow, qc_buf, qbad_buf, 0, cap, ids_sub);
            else
                hip_p9_pass2_emit_kernel<false, true><<<(unsigned) cur_nq, HP9_RPART_T, 0, st>>>(
                    pooled, dead, q_sub, st_sub, k_norm, nullptr, reinterpret_cast<const uint2*>(buf),
                    d_surv_cnt, d_overflow, qc_buf, qbad_buf, 0, cap, ids_sub);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_select_1pass(hip): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#else   // SLENDER_HIP_GFX906
bool qsa_two_pass_on() {
    static two_pass::RequestStatus status(std::getenv("SLENDER_SELECT_TWO_PASS"));
    return status.on("HIP gfx906");
}
bool qsa_two_pass_check_on() { return false; }
int64_t qsa_two_pass_min_blocks() { return two_pass::kMinBlocksDefault; }
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }
bool qsa_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*) { return false; }
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t) { return false; }
void qsa_two_pass_check(const float*, const int32_t*, const float*, const int32_t*, const int32_t*, int64_t, int64_t,
                        int64_t, int64_t, void*, void*) {}
bool qsa_two_pass_stats(unsigned long long*, bool, void*) { return false; }
bool qsa_select_1pass_on() { return false; }
uint64_t qsa_select_1pass_key_bytes(int64_t) { return 0; }
uint64_t qsa_select_1pass_batch_bytes(int64_t) { return 0; }
int64_t qsa_select_1pass_batch_size(int64_t, int64_t, uint64_t) { return 0; }
bool qsa_select_1pass_pack_keys(const float*, int64_t, void*, uint64_t, void*, bool) { return false; }
bool qsa_select_1pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                      const QsaShapes&, int32_t*, const void*, uint64_t, void*, uint64_t, void*, int64_t, bool) {
    return false;
}
#endif
void qsa_pooled_pack_bitplane(const float*, uint16_t*, int64_t, const QsaShapes&, void*) {}
bool qsa_select_decode_bitplane(const uint16_t*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                                const QsaShapes&, float*, float*, int32_t*, void*) {
    return false;
}
#endif

}  // namespace slender::kernels

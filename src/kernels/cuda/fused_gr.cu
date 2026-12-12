// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 tails divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/core/geometry.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_hc_q8.hpp"
#endif
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/platform/slender_env.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int HC = 4;           // streams
// the latency-hidden norm/up (gr_norm_fast_kernel / gr_up_fast_kernel, STRATA_GR_FAST): gfx906's, built for CUDA too
#if defined(STRATA_HIP_GFX906) || !defined(__HIPCC__)
#define STRATA_GR_FAST_BUILD 1
#else
#define STRATA_GR_FAST_BUILD 0
#endif
static_assert(HC == strata::core::kCompiledGeometry.hc &&
                  strata::core::kCompiledGeometry.n_embd == 2560 &&
                  strata::core::kCompiledGeometry.hc_lr == 320 &&
                  strata::core::kQwen435BGeometry.hc == HC &&
                  strata::core::kQwen435BGeometry.n_embd == 2048 &&
                  strata::core::kQwen435BGeometry.hc_lr == 256,
              "fused_gr is compiled for Flash-Next (2560/320) and Qwen4-35B-A3B (2048/256)");
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)

inline void resolve_gr_geom(const FusedGrArgs* a, int n_tok, int& n_embd, int& hc_lr) {
    if (a[0].n_embd > 0 || a[0].hc_lr > 0) {
        n_embd = a[0].n_embd > 0 ? a[0].n_embd : (a[0].hc_lr == 256 ? 2048 : 2560);
        hc_lr = a[0].hc_lr > 0 ? a[0].hc_lr : (n_embd == 2048 ? 256 : 320);
    } else if (n_tok >= 2 && a[1].mixed && a[0].mixed && a[1].lo && a[0].lo &&
               (a[1].mixed - a[0].mixed) == 2048 && (a[1].lo - a[0].lo) == 256) {
        n_embd = 2048;
        hc_lr = 256;
    } else {
        n_embd = 2560;
        hc_lr = 320;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// warp_sum of 8 independent values at once, token t's total ending in every lane whose bits 4..2 spell t ((lane >> 2) & 7).  The same
// additions as warp_sum(a[t]) in the same order (offset 16, 8, 4, 2, 1; a + b = b + a, so a lane adding its partner's value to its own gets the
// bits the plain butterfly gets): each level only exchanges the half of the values the partner keeps, 4 + 2 + 1 + 1 + 1 shuffles instead of 40.
__device__ __forceinline__ float warp_sum8(const float (&a)[8], int lane) {
    const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
    float b[4], c[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float send = h4 ? a[j] : a[j + 4], keep = h4 ? a[j + 4] : a[j];
        b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float send = h3 ? b[j] : b[j + 2], keep = h3 ? b[j + 2] : b[j];
        c[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h2 ? c[0] : c[1], keep = h2 ? c[1] : c[0];
    float d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    d += __shfl_xor_sync(0xffffffffu, d, 2);
    d += __shfl_xor_sync(0xffffffffu, d, 1);
    return d;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4, unpacked to two float4 once when reused across tokens.
struct Bf16x8 { float4 a, b; };
__device__ __forceinline__ Bf16x8 unpack8(const uint4 w) {
    return {
        make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)),
        make_float4(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u),
                    __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u))
    };
}
__device__ __forceinline__ float dot8u(const Bf16x8& w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w.a.x, x0.x, acc);
    acc = fmaf(w.a.y, x0.y, acc);
    acc = fmaf(w.a.z, x0.z, acc);
    acc = fmaf(w.a.w, x0.w, acc);
    acc = fmaf(w.b.x, x1.x, acc);
    acc = fmaf(w.b.y, x1.y, acc);
    acc = fmaf(w.b.z, x1.z, acc);
    acc = fmaf(w.b.w, x1.w, acc);
    return acc;
}
__device__ __forceinline__ float dot8u_ptr(const Bf16x8& w, const float* x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    return dot8u(w, x4[0], x4[1]);
}

// 8 bf16 packed in a uint4 against 8 16-byte-aligned floats (same 8-FMA order).
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    return dot8u_ptr(unpack8(w), x);
}

// STRATA_HC_Q8: a weight chunk of 8 values in one uint4 register either way - bf16 (4 words), or Q8 (8 int8 codes in
// .x/.y and the chunk's 32-value block scale in .z), so the kernels keep their register budget.
__device__ __forceinline__ float dot8q(const uint32_t a, const uint32_t b, const float* x) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (a >> (8 * i)), x[i], acc);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (b >> (8 * i)), x[4 + i], acc);
    return acc;
}
/// STRATA_HC_REQ8: the chunk at element `e` (a multiple of 8) of a matrix - bf16 `wb`, or (Q8 and `sq` non-null)
/// int8 codes with scales `sq`, packed into the same uint4 register as 8 int8 codes in .x/.y and the 32-value block's
/// scale in .z.  Q8 is a template parameter: the BF16 instantiations compile exactly as before.
template <bool Q8>
__device__ __forceinline__ uint4 ldw(const uint16_t* wb, const float* sq, size_t e) {
    if constexpr (Q8) {
        if (sq != nullptr) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(wb) + e));
            return make_uint4(v.x, v.y, __float_as_uint(__ldg(sq + e / 32)), 0u);
        }
    }
    return __ldg(reinterpret_cast<const uint4*>(wb + e));
}
template <bool Q8>
__device__ __forceinline__ float dotw(const bool q8, const uint4 w, const float* x) {
    if constexpr (Q8) {
        if (q8) return __uint_as_float(w.z) * dot8q(w.x, w.y, x);
    }
    return dot8(w, x);
}

template <int N, int LR, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_down_kernel(FusedGrArgs a) {
    constexpr int D = N * HC;
    constexpr int DOWN_BLOCKS = LR / WARPS;
    __shared__ __align__(16) float xn[D];
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (blockIdx.x == 0) a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
    __syncthreads();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wmat = inject_block ? a.w_inject : a.w_down;
    const float* sq = (Q8 && !inject_block) ? a.s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    float acc = 0.0f;
#pragma unroll 1
    for (int j = lane; j < D / 8; j += 32) acc += dotw<Q8>(q8, ldw<Q8>(wmat, sq, (size_t) row * D + (size_t) j * 8), xn + j * 8);
    acc = warp_sum(acc);
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

template <int N, int LR, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_up_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    __syncthreads();
    // 128 rows (4 streams x 32 columns), 16 per warp: LR bf16 = LR/8 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const bool q8 = Q8;
        float acc = dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) lane * 8), lo + lane * 8);
        if constexpr (LR > 256) {
            if (lane < LR / 8 - 32)
                acc += dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) (32 + lane) * 8), lo + (32 + lane) * 8);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;                       // this block owns column d0+dd of every stream
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < UP_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};


// S26 STRATA_QFUSE=1: the q8_1 image of `mixed`, written by the up kernels below. A q8_1 block is 32 columns and an
// up block owns UPM_COLS = 16, so the second of the two blocks that own a 32-column group (a per-group counter,
// incremented after the block's writes are fenced, reset by that block for the next launch) reads the 32 values back
// and quantizes them with native_quantize_q8_1_kernel's quantizer: one warp per token, the same XOR-tree max and sum,
// d = amax / 127, roundf(x / d), ds = (d, sum) - the bytes the separate launch writes.
struct GrQ81 { half2 ds; int8_t qs[32]; };
static_assert(2 * 16 == 32, "two up blocks per q8_1 group");
template <int BLOCKS_PER_Q8 = 2>
__device__ __forceinline__ void gr_q8_tail_n(const GrMulti& m, int d0) {
    __shared__ int last;
    if ((int) threadIdx.x < m.T * (32 / BLOCKS_PER_Q8)) __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        const bool is_last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        last = is_last ? 1 : 0;
        if (is_last) *c = 0u;
    }
    __syncthreads();
    if (!last) return;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (warp >= m.T) return;
    __threadfence();
    const int nwarps = (int) (blockDim.x >> 5);
    const int c0 = (d0 / 32) * 32;
    for (int w = warp; w < m.T; w += nwarps) {
#if !defined(__HIPCC__)
        const float xi = __ldcg(m.a[w].mixed + c0 + lane);
#else
        const float xi = *reinterpret_cast<const volatile float*>(m.a[w].mixed + c0 + lane);
#endif
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[w].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);   // #606: clamped scale/sum - an unclamped pair NaN-poisons the dot path
    }
}
__device__ __forceinline__ void gr_q8_tail(const GrMulti& m, int d0) { gr_q8_tail_n<2>(m, d0); }
// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
template <int N>
__global__ void __launch_bounds__(THREADS) gr_norm_multi_kernel(GrMulti m) {
    constexpr int D = N * HC;
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
//
// TILEV = xn floats per token staged at a time.  The tile only changes the staging granularity: the lane's chunk
// order (lane + 32*q within the tile, tiles ascending) is strictly increasing for either value, so the results are
// bitwise identical to `gr_down_kernel` for both.  2560 stages 320 chunks of 8 per tile (10 per lane); cards whose
// opt-in below 8 * 2560 * 4 B slices the tokens - sm_75 (64 KiB) carries 6 tokens of it - run TILEV 1280 instead,
// which fits all eight tokens in one 40 KiB launch and stages 160 chunks of 8 (5 per lane, half the registers held
// for the weight prefetch); smaller tiles raise how many blocks share an SM (the 41-block grid), e.g. three blocks
// of four tokens instead of one on sm_75.
template <int N, int LR, int TILEV, int MAX_T = kFusedGrMaxT, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_down_multi_kernel(GrMulti m) {
    constexpr int D = N * HC;
    constexpr int DOWN_BLOCKS = LR / WARPS;
    constexpr int TQ = TILEV / 8 / 32;      // uint4 weight chunks per lane per tile
    extern __shared__ __align__(16) float tile[];   // [T][TILEV]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wmat = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    const float* sq = (Q8 && !inject_block) ? m.a[0].s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    const size_t row0 = (size_t) (active ? row : 0) * D;
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILEV) {
        uint4 wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = ldw<Q8>(wmat, sq, row0 + (size_t) base + (size_t) (lane + 32 * q) * 8);
        }
        __syncthreads();                                   // the previous tile is consumed
        const float4* src4 = reinterpret_cast<const float4*>(m.xn);
        float4* tile4 = reinterpret_cast<float4*>(tile);
        for (int i = t; i < T * (TILEV / 4); i += THREADS) {
            const int k = i / (TILEV / 4), off = i - k * (TILEV / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        __syncthreads();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (k < T) acc[k] += dotw<Q8>(q8, wv[q], tile + k * TILEV + j * 8);
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <int N, int LR, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
        Bf16x8 wa{}, wb{};
        if constexpr (Q8) {
            qa = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) lane * 8);
            if constexpr (LR > 256) {
                if (lane < LR / 8 - 32) qb = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) (32 + lane) * 8);
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(__ldg(w4 + lane));
            if constexpr (LR > 256)
                wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc;
            if constexpr (Q8) {
                acc = dotw<true>(true, qa, lo[k] + lane * 8);
                if constexpr (LR > 256) {
                    if (lane < LR / 8 - 32) acc += dotw<true>(true, qb, lo[k] + (32 + lane) * 8);
                }
            } else {
                acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if constexpr (LR > 256) {
                    if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
                }
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

// 149-cuda: the same up projection with one warp per row instead of eight rows per warp.  A block still covers
// all HC streams x a few columns, so the cross-stream sum stays in shared memory, and every row's dot, xor tree
// and epilogue are gr_up_multi_kernel's - bitwise the same outputs.  8 warps cover 2 columns x 4 streams (8
// rows), so the grid grows from UPM_BLOCKS (160) to N/2 (1280): the card's SMs get ~8x the warps, which is what
// this read is short of on a 12.0 card (160 blocks do not fill 192 SMs; measured 2.6 ms per round for 1.26 GB,
// about 0.5 TB/s).  Not used when the S26 q8_1 tail is on (its counter assumes UPM_COLS columns a block).
constexpr int UPW_COLS = 2;

/// STRATA_GR_UP_WIDE: the wide up read.  ON BY DEFAULT on a 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 or
/// STRATA_GR_UP_WIDE=0 turns it off, =1 forces it on any card).  Measured on the RTX PRO 5000 (IQ3_S, all experts
/// resident, 5 interleaved pairs of fresh engines): story 197.6 -> 201.3 tok/s (+1.9%), code 243.5 -> 245.1 (+0.7%),
/// the produced token ids identical in 6/6 runs; the isolated read (fused_gr_bench) is bitwise the old kernel's.
bool gr_up_wide_on() {
#if defined(__HIPCC__)
    // A HIP build never takes it: gfx1200 / gfx1201 report compute capability 12.0 too, and sm120_default() would turn the
    // CUDA-measured kernel on there (unmeasured on AMD).  The persistent HC read is the HIP card's own opt-in.
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_GR_UP_WIDE");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0, sms = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
        const int cc = ok ? 10 * strata::cc_major_of(major) + strata::cc_minor_of(minor) : 0;
        const bool v026 = strata::qwen_defaults_026();
        const bool high_sm = !strata::is_sm120(major, minor) && !v026 && cc >= 80 && sms >= 80;
        per_dev[dev] = (ok && (strata::gr_up_wide_default(false, major, minor, v026) || high_sm)) ? 2 : 1;
        cudaGetLastError();   // drop what an attribute query on a CPU-only box leaves behind
    }
    return per_dev[dev] == 2;
#endif
}

template <int N, int LR, int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS) gr_up_wide_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPW_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPW_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    if (warp < HC * UPW_COLS) {
        const int c = warp / UPW_COLS, dd = warp - c * UPW_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const Bf16x8 wa = unpack8(__ldg(w4 + lane));
        Bf16x8 wb{};
        if constexpr (LR > 256)
            wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if constexpr (LR > 256) {
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPW_COLS; i += THREADS) {
        const int k = i / UPW_COLS, col = i - k * UPW_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// Turing (sm_75): gr_up_multi_kernel's rows, sums and epilogue with the latency taken out of the warp's chain.  A warp's
// 8 rows of w_up are all loaded before any dot (was: one row's load after the previous row's epilogue: ~9k of the
// warp's ~22k cycles were waits on memory, ncu on an RTX 2080 Ti); a token's 8 activations per lane are read from
// shared memory once for the 8 rows; and the 8 rows' xor reductions run interleaved (8 independent shuffles per stage
// instead of one chain of 5 per row).  A row's last 8 chunks (lanes 0-7 of gr_up_multi_kernel) are held 4 rows to a
// uint4 - lane 8 i + j holds chunk 32 + j of row i - and their dot is shuffled to lane j before it is added, so lane j
// still sums its two dots in gr_up_multi_kernel's order.  Every row's lane sums, xor tree and epilogue are
// gr_up_multi_kernel's: the same bits.  STRATA_GR_UP75=0 keeps gr_up_multi_kernel.
template <int N, int LR, int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS, 4) gr_up75_kernel(GrMulti m) {
    constexpr int RPW = HC * UPM_COLS / WARPS;    // 8 rows per warp: row r = warp + WARPS i -> stream i / 2
    static_assert(RPW == 8 && UPM_COLS == 2 * WARPS && HC == 4 && (LR == 320 || LR == 256), "geometry");
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    const int tj = lane & 7, ti = lane >> 3;       // tail: chunk 32 + tj of row 4 b + ti
    float mine[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) mine[i] = 0.0f;
#pragma unroll
    for (int bt = 0; bt < 2; ++bt) {               // two batches of 4 rows: 4 loads in flight, registers for 4 blocks
        uint4 wa[4], wt = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * bt + i, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wa[i] = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + lane);
        }
        if constexpr (LR > 256) {
            const int r = 4 * bt + ti, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wt = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + 32 + tj);
        }
        if (bt == 0) {
            for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
            __syncthreads();
        }
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float4* la = reinterpret_cast<const float4*>(lo[k] + lane * 8);
            float tb = 0.0f;
            if constexpr (LR > 256) {
                const float4* lb = reinterpret_cast<const float4*>(lo[k] + (32 + tj) * 8);
                tb = dot8u(unpack8(wt), lb[0], lb[1]);
            }
            const float4 x0 = la[0], x1 = la[1];
            float p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float acc = dot8u(unpack8(wa[i]), x0, x1);
                if constexpr (LR > 256) {
                    const float b = __shfl_sync(0xffffffffu, tb, i * 8 + tj);
                    if (lane < 8) acc += b;
                }
                p[i] = acc;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] += __shfl_xor_sync(0xffffffffu, p[i], o);
            }
            if (lane == k) {
#pragma unroll
                for (int i = 0; i < 4; ++i) mine[4 * bt + i] = p[i];
            }
        }
    }
    if (lane < T) {
        const FusedGrArgs& a = m.a[lane];
        const bool apply = a.apply;
        float rv[RPW], wn[RPW], bo[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            rv[i] = a.R[row];
            wn[i] = a.w_norm[row];
            bo[i] = apply ? a.bo_prev[d0 + dd] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            float x0 = rv[i];
            if (apply) {
                x0 = fmaf(bo[i], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), x0);
                a.R_out[row] = x0;
            }
            const float x = x0 * wn[i] * a.rs[c];
            g[lane][c][dd] = x * sigmoidf_(mine[i]);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}


// 143-amdk (STRATA_QFUSE_HC): gr_up_multi_kernel with 32 columns a block (512 threads, 80 blocks, the same 8 rows a warp), so a block owns a whole
// q8_1 group of `mixed` and writes its image itself.  STRATA_QFUSE's version (16 columns a block) needs a counter, two fences and a last block
// to finish the group; this one needs none.  Every row's math is gr_up_multi_kernel's.  Needs q8_mixed set for every token.
constexpr int Q32_COLS = 32, Q32_THREADS = 512, Q32_WARPS = Q32_THREADS / 32;
template <int N, int LR, int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q32_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][Q32_COLS];
    __shared__ float mixed_s[MAX_T][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * Q32_COLS;
    for (int i = t; i < T * LR; i += Q32_THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * Q32_COLS; r += Q32_WARPS) {
        const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const Bf16x8 wa = unpack8(__ldg(w4 + lane));
        Bf16x8 wb{};
        if constexpr (LR > 256)
            wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if constexpr (LR > 256) {
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        const float v = s / (float) HC;
        m.a[k].mixed[d0 + col] = v;
        mixed_s[k][col] = v;
    }
    __syncthreads();
    // the block owns the whole q8_1 group (32 columns): quantize it here, no counter, no fence.  One warp a token, the
    // quantizer of gr_q8_tail (native_quantize_q8_1's: XOR-tree max and sum, d = amax / 127, roundf(x / d)).
    if (warp < T) {
        const float xi = mixed_s[warp][lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}



// ================================ hc read v3 (opt-in: STRATA_GR_V3=1) - two kernels, stream-split ================
// The norm kernel runs on only T blocks (~16 us of pure latency per call) and `down` on 41 blocks (~280 GB/s).
// v3: `down` is split over (row group, stream[, column half]) = 164 or 328 blocks; each block stages its slice of
// R' * w_norm for the T tokens, reduces that slice's sum of squares itself, and writes UNSCALED partial dots.  The
// rms scale is per stream, so  w_down . xn = sum_c rs[c] * (w_down[:, c] . (R'[c] * w_norm[c]))  - `up` applies it
// in its prologue (lo, inject, rs).  Same maths, ANOTHER SUMMATION ORDER: not bitwise the default kernels, hence
// opt-in.  Dynamic shared memory is T * (N / S) floats: S (1 or 2 column halves) is the smallest that fits the
// card's opt-in limit at kFusedGrMaxT tokens (Ampere 99 KB: S = 1; Turing / HIP 64 KB: S = 2); a card where
// neither fits keeps the default kernels.
// BW-DENSE (STRATA_GR_V3_PF): the v3 kernels issue their weight loads FIRST, into registers, so the DRAM fetch overlaps the
// prologue (gr_down: staging R / bo / w_norm into shared memory; gr_up: the partial sums -> lo) instead of starting behind it.
// The same loads, the same values, the same arithmetic in the same order: bitwise the kernels without it (gr_v3_screen).
// ld.global.nc as a volatile asm so the compiler cannot sink the load back to its first use, behind the barrier.
__device__ __forceinline__ uint4 ldg_v4(const uint4* p) {
#if defined(__HIPCC__)
    return *p;   // (PTX does not exist on HIP; the plain load)
#else
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the staging's loads (R, bo, w_norm of every token) before using any
// of them; bit 1 loads the warp's weight row into registers first. R2V == 1, S == 1 only.
// RB (DF2-MORE, STRATA_GR_V3_PF bit 7 (windows of 5+ rows, 2 rows a warp) / bit 8 (4 rows, any window), R2V > 1 only, bitwise the RB = false kernel): the dot phase loops over the lane's chunks first, then the tokens, then
// the warp's R2V rows, so a token's 8 activations are read from shared memory once for all R2V rows (it was once per row).  Each (row, token) accumulator
// adds the same chunk dots in the same ascending order, then the same warp reduction.
template <int N, int LR, int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int R2V = 1, int PF = 0, bool RB = false>
__global__ void __launch_bounds__(THREADS) gr_down_v3_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    extern __shared__ __align__(16) float xs[];    // [T][N / S]
    constexpr int R2 = R2V;                        // down rows per warp (R2V > 1: fewer blocks, each stages its stream slice once for R2V x the rows; the same dots)
    __shared__ float red[WARPS][MAX_T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // S = 2: each stream's 2560 columns in two halves (blockIdx.y = stream * S + half): twice the blocks
    constexpr int SL = N / S, TQS = SL / 8 / 32;
    const int rg = blockIdx.x, c = blockIdx.y / S, h = blockIdx.y - (blockIdx.y / S) * S;
    constexpr int NDB = LR / (WARPS * R2);          // down row blocks per stream; block NDB = the inject rows
    const bool inject_block = rg == NDB;
    // warp w owns rows row0 + w * R2 + r (r < R2); the inject block: warps 0-3, one row each
    const int row0 = inject_block ? warp : (rg * WARPS + warp) * R2;
    const int nrows = inject_block ? ((m.a[0].w_inject != nullptr && warp < HC) ? 1 : 0) : R2;
    const bool active = nrows > 0;
    const uint16_t* wbase = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    uint4 wq[(PF & 2) ? TQS : 1];   // PF bit 1: this warp's row of weights, loaded before the staging below
    if constexpr (PF != 0) static_assert(R2V == 1 && S == 1, "the prefetch variants are for the one-row-a-warp kernels");
    if constexpr ((PF & 2) != 0) {
        if (active) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) row0 * D + (size_t) c * N + (size_t) h * SL);
#pragma unroll
            for (int q = 0; q < TQS; ++q) wq[q] = ldg_v4(w4 + lane + 32 * q);
        }
    }
    float ssp[MAX_T];
    if constexpr ((PF & 1) != 0) {
        // the same per-thread sums in the same order (items i = t, t + THREADS, ... ascending, tokens in order), with the
        // loads of a group of tokens in flight together instead of one dependent L2 round trip per item
        constexpr int NI = (SL / 4 + THREADS - 1) / THREADS;
        constexpr int TG = (MAX_T >= 5) ? 2 : (MAX_T < 4 ? MAX_T : 4);
        float4 gv[NI];
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int i = t + ii * THREADS;
            gv[ii] = i < SL / 4 ? reinterpret_cast<const float4*>(m.a[0].w_norm + (size_t) c * N + (size_t) h * SL)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int k0 = 0; k0 < MAX_T; k0 += TG) {
            float4 rv[TG][NI], bv[TG][NI];
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T || (!EXACT_T && k >= T)) continue;
                const FusedGrArgs& a = m.a[k];
                const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
                const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    rv[kk][ii] = i < SL / 4 ? R4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                    bv[kk][ii] = (a.apply && i < SL / 4) ? B4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T) continue;
                ssp[k] = 0.0f;
                if (!EXACT_T && k >= T) continue;
                const FusedGrArgs& a = m.a[k];
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    if (i < SL / 4) {
                        float4 r = rv[kk][ii];
                        if (a.apply) {
                            const float4 b = bv[kk][ii];
                            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                        }
                        const float4 g = gv[ii];
                        ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                        X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        ssp[k] = 0.0f;
        if (!EXACT_T && k >= T) continue;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
        const float4* G4 = reinterpret_cast<const float4*>(a.w_norm + (size_t) c * N + (size_t) h * SL);
        const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
        float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
        for (int i = t; i < SL / 4; i += THREADS) {
            float4 r = R4[i];
            if (a.apply) {
                const float4 b = B4[i];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = G4[i];
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (!EXACT_T && k >= T) break;
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float sum = 0.0f;
        for (int w = 0; w < WARPS; ++w) sum += red[w][t];
        ssg[(t * HC + c) * S + h] = sum;
    }
    if (!active) return;
    if constexpr (RB && R2V > 1) {
        static_assert(S == 1 && EXACT_T && PF == 0, "the register-blocked down dots are for the exact-T, one-half, plain-staging kernels");
        float accr[R2][MAX_T];
#pragma unroll
        for (int r = 0; r < R2; ++r)
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accr[r][k] = 0.0f;
        // S05: compute row pointers on the fly and stream w per row to eliminate STACK:8 B spills on R2=4, MAX_T=8.
        const size_t slice_off = (size_t) c * N + (size_t) h * SL;
#pragma unroll 1
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int r = 0; r < R2; ++r) {
                const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + (r < nrows ? r : 0)) * D + slice_off);
                const Bf16x8 wv = unpack8(__ldg(w4 + j));
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    const float4* x4 = reinterpret_cast<const float4*>(xs + (size_t) k * SL + j * 8);
                    accr[r][k] += dot8u(wv, x4[0], x4[1]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R2; ++r) {
            if (r >= nrows) break;
            const int prow = inject_block ? LR + warp : row0 + r;
            if constexpr (MAX_T >= 5 && MAX_T <= 8) {
                float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) accs[k] = accr[r][k];
                const float d8 = warp_sum8(accs, lane);
                const int k = (lane >> 2) & 7;
                if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
            } else {
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    const float v = warp_sum(accr[r][k]);
                    if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
                }
            }
        }
        return;
    } else {
#pragma unroll 1
    for (int r = 0; r < R2; ++r) {
        if (r >= nrows) break;
        const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + r) * D + (size_t) c * N + (size_t) h * SL);
        float acc[MAX_T];
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
        if constexpr ((PF & 2) != 0) {
#pragma unroll
            for (int q = 0; q < TQS; ++q) {
                const int j = lane + 32 * q;
                const Bf16x8 wvq = unpack8(wq[q]);
#pragma unroll
                for (int k = 0; k < MAX_T; ++k)
                    if (EXACT_T || k < T) acc[k] += dot8u_ptr(wvq, xs + (size_t) k * SL + j * 8);
            }
        } else {
            // S05: stream __ldg(w4 + j) per step (eliminates remaining STACK:8 B spills on MAX_T=5,8 R2=1).
#pragma unroll 1
            for (int q = 0; q < TQS; ++q) {
                const int j = lane + 32 * q;
                const Bf16x8 wvq = unpack8(__ldg(w4 + j));
#pragma unroll
                for (int k = 0; k < MAX_T; ++k)
                    if (EXACT_T || k < T) acc[k] += dot8u_ptr(wvq, xs + (size_t) k * SL + j * 8);
            }
        }
        const int prow = inject_block ? LR + warp : row0 + r;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // warp_sum8: token k's total sits in lanes 4k..4k+3
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accs[k] = acc[k];
            const float d8 = warp_sum8(accs, lane);
            const int k = (lane >> 2) & 7;
            if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
        }
        }
    }
    }
}

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
template <int N, int LR, int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int PF = 0>
__global__ void __launch_bounds__(THREADS) gr_up_v3_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    constexpr int PR = LR + HC;
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float rsS[MAX_T][HC];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    constexpr int RPW = HC * UPM_COLS / WARPS;     // 8 rows per warp
    uint4 pwa[(PF & 2) ? RPW : 1], pwb[(PF & 2) ? RPW : 1];   // PF bit 1: the warp's 8 rows of w_up, loaded before the prologue
    if constexpr (PF != 0) static_assert(S == 1 && EXACT_T, "the prefetch variants are for the exact-T, one-half kernels");
    if constexpr ((PF & 2) != 0) {
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            const int r = warp + q * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            pwa[q] = ldg_v4(w4 + lane);
            if constexpr (LR > 256)
                pwb[q] = lane < LR / 8 - 32 ? ldg_v4(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        }
    }
    constexpr int NIT = (MAX_T * LR + THREADS - 1) / THREADS;
    float ppv[(PF & 1) ? NIT : 1][HC];                        // PF bit 0: the partial sums lo is built from
    float prv[(PF & 1) ? RPW : 1], pwn[(PF & 1) ? RPW : 1], pbo[(PF & 1) ? RPW : 1], pip[(PF & 1) ? RPW : 1];
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                ppv[it][c] = 0.0f;
                if (i < MAX_T * LR) {
                    const int k = i / LR, r = i - k * LR;
                    ppv[it][c] = part[(((size_t) k * HC + c) * S + 0) * PR + r];
                }
            }
        }
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
#pragma unroll
            for (int q = 0; q < RPW; ++q) {
                const int r = warp + q * WARPS;
                const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                prv[q] = a.R[i];
                pwn[q] = a.w_norm[i];
                pbo[q] = 0.0f;
                pip[q] = 0.0f;
                if (a.apply) { pbo[q] = a.bo_prev[d0 + dd]; pip[q] = a.inj_prev[c]; }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < S; ++h) ss += ssg[t * S + h];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
            if (i < MAX_T * LR) {
                const int k = i / LR, r = i - k * LR;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float p = 0.0f;
                    p += ppv[it][c];
                    sum = fmaf(rsS[k][c], p, sum);
                }
                const float x = sum / (float) HC;
                lo[k][r] = x / (1.0f + __expf(-x));
            }
        }
    } else
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        lo[k][r] = x / (1.0f + __expf(-x));
    }
    if (blockIdx.x == 0 && t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        if (m.a[k].w_inject != nullptr) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + LR + cc];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[cc] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = warp + q * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        Bf16x8 wa{}, wb{};
        if constexpr ((PF & 2) != 0) {
            wa = unpack8(pwa[q]);
            if constexpr (LR > 256) wb = unpack8(pwb[q]);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(__ldg(w4 + lane));
            if constexpr (LR > 256)
                wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            apply = a.apply;
            if constexpr ((PF & 1) != 0) { rv = prv[q]; wn = pwn[q]; bo = pbo[q]; ip = pip[q]; }
            else {
                rv = a.R[i];
                wn = a.w_norm[i];
                if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
            }
        }
        float mine = 0.0f;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // the tokens' warp sums together (warp_sum8, missing tokens 0): the same bits
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                float acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if constexpr (LR > 256) {
                    if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
                }
                accs[k] = acc;
            }
            const float d8 = warp_sum8(accs, lane);
            mine = __shfl_sync(0xffffffffu, d8, (lane & 7) << 2);
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if constexpr (LR > 256) {
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
}

#if !defined(__HIPCC__)
// SM80+ 4-warp register-preloaded small-M up+gate+mix (`grid = N`, `block = 128` = 4 warps = 1 warp/stream).
// Default ON on CUDA sm_80+; STRATA_GR_UP_SMALLM=0 opts out, =1 forces on.
bool gr_up_smallm_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_GR_UP_SMALLM");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    if (env > 0) return true;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = (ok && strata::cc_major_of(major) >= 8) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

// 4-warp register-preloaded small-M up+gate+mix: grid = N (one column d per CTA), block = 128 (4 warps = 1/stream).
// Preloads W_up row [c*N + d, 0..LR-1] into registers before staging lo[T][LR], runs exact lane == k warp_sum
// across k = 0..T-1 and cross-stream sum in stream order 0,1,2,3 (0-ULP bitwise identical to gr_up_multi_kernel).
template <int N, int LR, int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(128) hc_up_gate_mix_smallm_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC];
    const int t = threadIdx.x, lane = t & 31, c = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d = blockIdx.x;
    const int i = c * N + d;

    const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
    const uint4 raw_a = ldg_v4(w4 + lane);
    [[maybe_unused]] uint4 raw_b = make_uint4(0, 0, 0, 0);
    if constexpr (LR > 256) {
        if (lane < LR / 8 - 32) raw_b = ldg_v4(w4 + 32 + lane);
    }

    for (int idx = t; idx < T * LR; idx += 128) lo[idx / LR][idx % LR] = m.a[idx / LR].lo[idx % LR];

    float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
    bool apply = false;
    if (lane < T) {
        const FusedGrArgs& a = m.a[lane];
        rv = a.R[i];
        wn = a.w_norm[i];
        rsc = a.rs[c];
        apply = a.apply;
        if (apply) { bo = a.bo_prev[d]; ip = a.inj_prev[c]; }
    }
    __syncthreads();

    const Bf16x8 wa = unpack8(raw_a);
    [[maybe_unused]] Bf16x8 wb{};
    if constexpr (LR > 256) wb = unpack8(raw_b);

    float mine = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (!EXACT_T && k >= T) break;
        float acc = dot8u_ptr(wa, lo[k] + lane * 8);
        if constexpr (LR > 256) {
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
        }
        acc = warp_sum(acc);
        if (lane == k) mine = acc;
    }
    if (lane < T) {
        if (apply) {
            rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
            m.a[lane].R_out[i] = rv;
        }
        const float x = rv * wn * rsc;
        g[lane][c] = x * sigmoidf_(mine);
    }
    __syncthreads();
    if (t < T) {
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[t][cc];
        m.a[t].mixed[d] = s / (float) HC;
    }
}

// 4-warp register-preloaded small-M v3 up kernel (S == 1): grid = N, block = 128 (4 warps = 1/stream).
// Exact same part -> rsS, lo, inject_out prologue and 0-ULP bitwise parity with gr_up_v3_kernel<N, LR, 1, ...>.
template <int N, int LR, int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(128) gr_up_v3_smallm_kernel(GrMulti m, const float* __restrict__ part,
                                                              const float* __restrict__ ssg) {
    constexpr int PR = LR + HC;
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float rsS[MAX_T][HC];
    __shared__ float g[MAX_T][HC];
    const int t = threadIdx.x, lane = t & 31, c = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d = blockIdx.x;
    const int i = c * N + d;

    const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
    const uint4 raw_a = ldg_v4(w4 + lane);
    [[maybe_unused]] uint4 raw_b = make_uint4(0, 0, 0, 0);
    if constexpr (LR > 256) {
        if (lane < LR / 8 - 32) raw_b = ldg_v4(w4 + 32 + lane);
    }

    if (t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        const float ss = ssg[t];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][cc] = r;
        if (blockIdx.x == 0) m.a[k].rs[cc] = r;
    }
    __syncthreads();
    for (int idx = t; idx < T * LR; idx += 128) {
        const int k = idx / LR, r = idx - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const float p = part[((size_t) k * HC + cc) * PR + r];
            sum = fmaf(rsS[k][cc], p, sum);
        }
        const float x = sum / (float) HC;
        lo[k][r] = x / (1.0f + __expf(-x));
    }
    if (blockIdx.x == 0 && t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        if (m.a[k].w_inject != nullptr) {
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                const float p = part[((size_t) k * HC + cs) * PR + LR + cc];
                sum = fmaf(rsS[k][cs], p, sum);
            }
            m.a[k].inject_out[cc] = sum;
        }
    }

    float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
    bool apply = false;
    if (lane < T) {
        const FusedGrArgs& a = m.a[lane];
        apply = a.apply;
        rv = a.R[i];
        wn = a.w_norm[i];
        if (apply) { bo = a.bo_prev[d]; ip = a.inj_prev[c]; }
    }
    __syncthreads();

    const Bf16x8 wa = unpack8(raw_a);
    [[maybe_unused]] Bf16x8 wb{};
    if constexpr (LR > 256) wb = unpack8(raw_b);

    float mine = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (!EXACT_T && k >= T) break;
        float acc = dot8u_ptr(wa, lo[k] + lane * 8);
        if constexpr (LR > 256) {
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
        }
        acc = warp_sum(acc);
        if (lane == k) mine = acc;
    }
    if (lane < T) {
        if (apply) {
            rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
            m.a[lane].R_out[i] = rv;
        }
        const float x = rv * wn * rsS[lane][c];
        g[lane][c] = x * sigmoidf_(mine);
    }
    __syncthreads();
    if (t < T) {
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += g[t][cc];
        m.a[t].mixed[d] = sum / (float) HC;
    }
}
#endif
// ================================ #315: split / staged - the same arithmetic, split differently ==================
// The multi read's variants beside the plain read (0.1.31's default; not main's opt-in STRATA_GR_V3 read, which sums
// in another order).  Every variant computes each output with exactly the plain read's operations in its order (so
// bitwise the plain read and the single-token read); only who does what, and when, changes.  `fused_gr_check`
// compares them on the card before a verify window uses them (STRATA_HC_SPLIT below).
//  - the norm (split and staged): one block per token AND stream instead of one per token.  Each thread visits
//    exactly the elements, in the order, it visited for that stream in the plain read, so every sum of squares and rs
//    is the same; it stores R' * w_norm and scales it in place, with the plain read's two roundings.
//    Before this scratch reuse, the split norm measured 0.23 ms per 4-token round (96 launches) on an RTX 4080
//    SUPER, compared with 0.58 ms for the plain read's norm.
//  - the down projection, split: the plain read's kernel.
//  - the down projection, staged: the plain read's 8 rows per block and lane order, but the activations arrive by
//    cp.async in half-stream tiles, two in flight, so no thread waits on a chain of loads, and they sit in shared
//    memory as two planes (floats 0-3 and 4-7 of every 8), so a warp's reads hit no bank twice.  The next tile's
//    weights are loaded while the current one is used.  A tile is 160 = 5 x 32 chunks of 8, so a lane still
//    accumulates its chunks lane + 32 q in ascending order, as in the plain read with either tile.  Before sm_80
//    (and on HIP) the staging is a plain copy: the same bits, only not asynchronous.
constexpr int kHcPlain = 1, kHcSplit = 2, kHcStaged = 3;

template <int N>
__global__ void __launch_bounds__(THREADS) gr_norm_split_kernel(GrMulti m) {
    constexpr int D = N * HC;
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        if (i / N != c) continue;                       // another stream's element: another block's
        const int d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ss += sq;
        // Retain the unscaled product in the existing scratch instead of reloading R
        // and recomputing the pending write after the reduction.
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
    for (int d = t; d < N; d += THREADS) xn[c * N + d] *= rs;
}

// 143-amdk: gr_norm_split_kernel with the loads of a thread's (at most three) float4 issued together and the scaled
// product written once from registers.  The same elements go through the same operations in the same order (the
// thread's own sum of squares ascends in k; the warp sum, part[] sum and rsqrt are the kernel's), so rs and xn are
// bitwise the same; what goes is the loop's one-iteration-at-a-time loads and the second pass that read xn back from
// global memory (a write, a barrier, a read: two memory latencies).
template <int N>
__global__ void __launch_bounds__(THREADS) gr_norm_split_fast_kernel(GrMulti m) {
    constexpr int D = N * HC;
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // the thread's float4 of stream c: i = 4 t + 1024 k in [c N, (c + 1) N), ascending k
    constexpr int KS = (N + THREADS * 4 - 1) / (THREADS * 4);
    int k0 = (c * N - 4 * t + THREADS * 4 - 1) / (THREADS * 4);
    if (k0 < 0) k0 = 0;
    float4 r[KS], g[KS];
    bool ok[KS];
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        const int i = t * 4 + (k0 + j) * THREADS * 4;
        ok[j] = i < (c + 1) * N;
        if (ok[j]) {
            r[j] = *reinterpret_cast<const float4*>(a.R + i);
            g[j] = *reinterpret_cast<const float4*>(a.w_norm + i);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (i - c * N));
                r[j].x = fmaf(b.x, gw, r[j].x); r[j].y = fmaf(b.y, gw, r[j].y);
                r[j].z = fmaf(b.z, gw, r[j].z); r[j].w = fmaf(b.w, gw, r[j].w);
            }
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        if (ok[j]) {
            const float sq = r[j].x * r[j].x + r[j].y * r[j].y + r[j].z * r[j].z + r[j].w * r[j].w;
            ss += sq;
            r[j] = make_float4(r[j].x * g[j].x, r[j].y * g[j].y, r[j].z * g[j].z, r[j].w * g[j].w);
        }
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
#pragma unroll
    for (int j = 0; j < KS; ++j)
        if (ok[j])
            *reinterpret_cast<float4*>(xn + t * 4 + (k0 + j) * THREADS * 4) =
                make_float4(r[j].x * rs, r[j].y * rs, r[j].z * rs, r[j].w * rs);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
#define STRATA_GR_CP_ASYNC 1
#endif
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(STRATA_GR_CP_ASYNC)
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem) : "memory");
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// `dot8` with its 8 activations as two float4: the same eight fmaf in the same order
__device__ __forceinline__ float dot8v(const uint4 w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

// Stage tile `h` of every token into `buf`: [T][2 planes][H_TILE/8 chunks] float4, plane 0 = floats 0-3 of a chunk.
template <int N>
__device__ __forceinline__ void stage_htile(const GrMulti& m, int T, int h, float4* buf, int t, int k0 = 0) {
    constexpr int D = N * HC;
    constexpr int H_TILE = N / 2;
    for (int i = t; i < T * (H_TILE / 4); i += THREADS) {
        const int k = i / (H_TILE / 4), s4 = i - k * (H_TILE / 4);   // s4: float4 of the tile, chunk s4/2, half s4&1
        const float* src = m.xn + (size_t) (k0 + k) * D + (size_t) h * H_TILE + (size_t) s4 * 4;
        cp_async16(buf + (size_t) k * (H_TILE / 4) + (s4 & 1) * (H_TILE / 8) + (s4 >> 1), src);
    }
}

template <int N, int LR, int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS) gr_down_staged_kernel(GrMulti m) {
    constexpr int D = N * HC;
    constexpr int DOWN_BLOCKS = LR / WARPS;
    constexpr int H_TILE = N / 2;
    constexpr int HQ = H_TILE / 8 / 32;
    constexpr int N_HTILES = D / H_TILE;
    static_assert(N % H_TILE == 0 && H_TILE % 256 == 0, "staged tile geometry");
    extern __shared__ __align__(16) float4 hbuf[];      // 2 buffers x [T][2][H_TILE/8] float4
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // sm_75: a launch of EXACT_T groups of MAX_T tokens, one per blockIdx.y (gridDim.y 1: the whole launch); every
    // (row, token) is summed by one warp exactly as before - only more blocks share the card (#down-tg)
    const int k0 = EXACT_T ? (int) blockIdx.y * MAX_T : 0;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    const size_t buf_f4 = (size_t) T * (H_TILE / 4);    // float4 per buffer (the second one follows the first)
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    stage_htile<N>(m, T, 0, hbuf, t, k0);
    cp_async_commit();
    stage_htile<N>(m, T, 1, hbuf + buf_f4, t, k0);
    cp_async_commit();
#pragma unroll 1
    for (int h = 0; h < N_HTILES; ++h) {
        if (active && h + 1 < N_HTILES) {
            (void) 0;
        }
        if (h + 1 < N_HTILES) cp_async_wait1();         // tile h has landed (h + 1 may still be on its way)
        else cp_async_wait0();
        __syncthreads();
        const float4* cur = hbuf + (h & 1) * buf_f4;
        if (active) {
            uint4 wcur = __ldg(w4 + h * (H_TILE / 8) + lane);
#pragma unroll 1
            for (int q = 0; q < HQ; ++q) {
                uint4 wnxt{};
                if (q + 1 < HQ) wnxt = __ldg(w4 + h * (H_TILE / 8) + lane + 32 * (q + 1));
                const int j = lane + 32 * q;
                const Bf16x8 wvq = unpack8(wcur);
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (EXACT_T || k < T) {
                        const float4* pk = cur + (size_t) k * (H_TILE / 4);
                        acc[k] += dot8u(wvq, pk[j], pk[H_TILE / 8 + j]);
                    }
                }
                if (q + 1 < HQ) wcur = wnxt;
            }
        }
        __syncthreads();                                // every warp is done with buffer h & 1
        if (h + 2 < N_HTILES) stage_htile<N>(m, T, h + 2, hbuf + (h & 1) * buf_f4, t, k0);
        cp_async_commit();                              // an empty group at the end keeps the wait counts simple
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = (EXACT_T || k < T) ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if ((!EXACT_T && k >= T) || lane != k) continue;
        if (inject_block) {
            m.a[k0 + k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k0 + k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// the current device is Volta (sm_70): the fast norm/up is its default
bool cur_dev_volta() {
#if defined(__HIPCC__)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = major == 7 && minor == 0 ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

// The tokens a down kernel may carry in one launch on the current card, and the plain read's tile: the plain read
// stages n_tok * TILEV floats (1280 on sm_75, 2560 elsewhere), staged two tiles of n_tok * H_TILE.  The shared-memory
// opt-in is set here once per device (a per-DEVICE setting: a layer split runs these kernels on two cards).
template <int N, int LR>
int down_chunk(bool staged, int* tile_out) {
    constexpr int TV_SM = N / 2;
    constexpr int TV_LG = N;
    constexpr int H_TILE = N / 2;
    static bool attr[64] = {};
    static int chunk[64] = {};   // tokens the plain down kernel may carry in one launch on this card
    static int chunk_staged[64] = {};  // the same for staged
    static int tile[64] = {};    // the plain down kernel's TILEV on this card (N/2 on sm_75, N elsewhere)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        *tile_out = TV_LG;
        return kFusedGrMaxT;
    }
    if (!attr[dev]) {
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        optin = strata::smem_optin_of(optin);   // STRATA_EMULATE_CC (tests only)
#if defined(__HIPCC__)
#if defined(STRATA_HIP_GFX906)
        const bool small_tile = false;
#else
        const bool small_tile = true;
#endif
#else
        int cc_maj = 0, cc_min = 0;
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
        const bool small_tile = strata::cc_major_of(cc_maj) * 10 + strata::cc_minor_of(cc_min) == 75;
#endif
        const int tv = small_tile ? TV_SM : TV_LG;
        tile[dev] = tv;
        int want = (int) (kFusedGrMaxT * tv * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        if (small_tile) {
            cudaFuncSetAttribute(gr_down_multi_kernel<N, LR, TV_SM>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, LR, TV_SM, kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, LR, TV_SM, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        } else {
            cudaFuncSetAttribute(gr_down_multi_kernel<N, LR, TV_LG>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, LR, TV_LG, kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, LR, TV_LG, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        }
        auto set_staged_attr = [&](auto kernel, int max_t) {
            int ws = (int) (2 * max_t * H_TILE * sizeof(float));
            if (optin > 0 && ws > optin) ws = optin;
            if (ws > 48 * 1024)
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ws);
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        set_staged_attr(gr_down_staged_kernel<N, LR, 1, true>, 1);
        set_staged_attr(gr_down_staged_kernel<N, LR, 2, true>, 2);
        set_staged_attr(gr_down_staged_kernel<N, LR, 3, true>, 3);
        set_staged_attr(gr_down_staged_kernel<N, LR, 4, true>, 4);
        set_staged_attr(gr_down_staged_kernel<N, LR, 5, true>, 5);
        set_staged_attr(gr_down_staged_kernel<N, LR, 6, true>, 6);
        set_staged_attr(gr_down_staged_kernel<N, LR, 4, false>, 4);
        set_staged_attr(gr_down_staged_kernel<N, LR, kFusedGrMaxT, false>, kFusedGrMaxT);
        cudaGetLastError();      // drop any error the attempt left behind
#if defined(__HIPCC__)
        const int usable = optin > 0 ? optin : 48 * 1024;
#else
        int cc = 0, per_block = 0;
        cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&per_block, cudaDevAttrMaxSharedMemoryPerBlock, dev);
        cc = strata::cc_major_of(cc);
        const int usable = (cc >= 7 && optin > 0) ? optin : per_block;
#endif
        const int capacity = usable / (int) (tv * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        const int capacity_staged = usable / (int) (2 * H_TILE * sizeof(float));
        chunk_staged[dev] = capacity_staged < 1 ? 1 : (capacity_staged > kFusedGrMaxT ? kFusedGrMaxT : capacity_staged);
        attr[dev] = true;
    }
    *tile_out = tile[dev] ? tile[dev] : TV_LG;
    return staged ? chunk_staged[dev] : chunk[dev];
}

// The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as
// many tokens as fit the card, the up projection; the profile's stamps after the norm and after the down projection.
// kHcPlain is the default read exactly as before (never main's opt-in STRATA_GR_V3 path, which fused_gr_read_multi
// takes first).
#if STRATA_GR_FAST_BUILD
template <int N>
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m);   // below, with the AMD fast path
template <int N, int LR>
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m);
}  // namespace
static bool gr_fast();
namespace {
#endif
// STRATA_GR_DOWN_MAX4=1 (opt-in): launches of up to 4 tokens hold 4 tokens' sums per thread instead of kFusedGrMaxT (the
// same bits; checked bitwise on the 5070 for 0.1.40). Default off: a 10-pair interleaved decode A/B on the RTX 5070 (Q2_0,
// default config) did not show the +2.8-3.5% of bench #832 (medians 0.97-0.99 of the off arm).
bool gr_down_max4() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_MAX4");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// the split norm with registers (gr_norm_split_fast_kernel): on by default on gfx12; CUDA opt-in (measured on sm_70 only);
// STRATA_GR_NORM_FAST=0 / 1 forces it off / on
bool norm_fast_on() {
#if defined(__HIPCC__)
    static const int env = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: opt-in with STRATA_GR_NORM_FAST=1 (measured on sm_70 only)
    static const bool on = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
#endif
}

// STRATA_QFUSE_HC_LOCAL=0 puts the atomic-tail up kernel back under STRATA_QFUSE_HC (default: the 32-column kernel)
bool qfuse_hc_local() {
    const char* e = std::getenv("STRATA_QFUSE_HC_LOCAL");
    return e == nullptr || std::atoi(e) != 0;
}
// Turing: gr_up75_kernel for 3+ tokens (bitwise gr_up_multi_kernel; fused_gr_bench cold on an RTX 2080 Ti, up incl. a
// stamp: T 3 27.3 -> 24.6 us, T 4 33.2 -> 28.7, T 6 46.6 -> 36.6); STRATA_GR_UP75=0 / 1 forces it off / on
bool up75_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GR_UP75"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        // Turing (STRATA_SM75_PERF=1), and a 12.0 card (sm120_series.hpp: RTX PRO 5000, a 4-token verify round -1.7%)
        per_dev[dev] = strata::sm75_default(major, minor) || strata::sm120_default(major, minor) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
// sm_75 / a 12.0 card: the staged down kernel's tokens per block (gridDim.y = ct / tg), 0 = one block row for all of them.
// STRATA_GR_DOWN_TG=n forces n where it divides the launch (0 = off).
int down_tg(int ct) {
#if defined(__HIPCC__)
    (void) ct;
    return 0;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GR_DOWN_TG"); return v ? std::atoi(v) : -1; }();
    if (ct < 2) return 0;
    if (env >= 0) return env > 0 && env <= 3 && ct % env == 0 ? env : 0;
    // fused_gr_bench cold on an RTX 2080 Ti (down incl. a stamp): T 4 29.1 -> 27.3 us, T 6 38.5 -> 32.2 with pairs;
    // one token per block is slower at every T (the weights are read from L2 once per group)
    static int per_dev[64];   // 0 unknown, 1 no, 2 sm_75, 3 cc >= 80 with 80+ SMs (tg=1), 4 sm_120 with < 80 SMs (tg=2)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (!per_dev[dev]) {
        int major = 0, minor = 0, sms = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
        const int cc = ok ? 10 * strata::cc_major_of(major) + strata::cc_minor_of(minor) : 0;
        if (!ok) {
            per_dev[dev] = 1;
        } else if (strata::sm75_default(major, minor)) {
            per_dev[dev] = 2;   // Turing, STRATA_SM75_PERF=1
        } else if (strata::is_sm120(major, minor)) {
            per_dev[dev] = strata::sm120_default(major, minor) ? (sms >= 80 ? 3 : 4) : 1;
        } else if (!strata::qwen_defaults_026() && cc >= 80 && sms >= 80) {
            // High-SM Ampere/Ada/Hopper/Blackwell (RTX 3090 82 SMs, A6000 84, A100 108, RTX 4090 128, H100): 0-ULP bitwise identical
            per_dev[dev] = 3;
        } else {
            per_dev[dev] = 1;
        }
        cudaGetLastError();
    }
    // a 12.0 card (sm120_series.hpp) with 80+ SMs: one token a block row for every launch of 2+ tokens (RTX PRO 5000, fixed
    // rounds against token pairs: 2 tokens -2.1%, 3 -2.3%, 4 -0.2%, 5 -2.5%; pairs against no split at 4 tokens -2.4%); a
    // smaller one (RTX 5070, 48 SMs: 1 and 2 could not be told apart, an earlier run leaned to 2) token pairs at every even launch
    if (per_dev[dev] == 3) return ct >= 2 ? 1 : 0;
    if (per_dev[dev] == 4) return ct % 2 == 0 ? 2 : 0;
    return per_dev[dev] == 2 && (ct == 4 || ct == 6) ? 2 : 0;
#endif
}
// STRATA_GR_R2 (v3 read, 5..8-token launches; default 2): 0 = the generic kernels as before, 1 / 2 / 4 = the exact-T kernels with that many down
// rows per warp (the same dots in the same order, so the same bits; fewer blocks stage the same activations less often)
static int gr_r2() {
    static const int v = [] { const char* e = std::getenv("STRATA_GR_R2"); return e != nullptr ? std::atoi(e) : 2; }();
    return v == 1 || v == 2 || v == 4 ? v : 0;
}
template <int N, int LR>
void launch_multi(const GrMulti& m, int variant, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int D = N * HC;
    constexpr int DOWN_BLOCKS = LR / WARPS;
    constexpr int UPM_BLOCKS = N / UPM_COLS;
    constexpr int UPW_BLOCKS = N / UPW_COLS;
#if !STRATA_GR_FAST_BUILD
    constexpr int Q32_BLOCKS = N / Q32_COLS;
#endif
    constexpr int H_TILE = N / 2;
    constexpr int TV_SM = N / 2;
    constexpr int TV_LG = N;
    const int n_tok = m.T;
    const bool q8w = m.a[0].s_down != nullptr;   // STRATA_HC_REQ8: w_down / w_up hold int8 codes
#if STRATA_GR_FAST_BUILD
    // gfx906: the latency-hidden norm/up (STRATA_GR_FAST=0: off) - the same sums in the same order as the kernels
    // they replace (gr_parity checks the multi-token read against single-token calls bitwise)
    const bool fast = gr_fast();
    if (variant >= kHcSplit) {
        if (norm_fast_on()) gr_norm_split_fast_kernel<N><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        else gr_norm_split_kernel<N><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
    } else if (fast) gr_norm_fast_kernel<N><<<n_tok, THREADS, 0, st>>>(m);
    else gr_norm_multi_kernel<N><<<n_tok, THREADS, 0, st>>>(m);
#else
    if (variant >= kHcSplit) {
        if (norm_fast_on()) gr_norm_split_fast_kernel<N><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        else gr_norm_split_kernel<N><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
    } else gr_norm_multi_kernel<N><<<n_tok, THREADS, 0, st>>>(m);
#endif
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    // STRATA_HC_Q8: the staged down kernel reads bf16 only, so Q8 weights take split's down kernel (the plain one)
    const bool staged = variant >= kHcStaged && m.a[0].s_down == nullptr;
    int tv = TV_LG;
    const int chunk_tok = down_chunk<N, LR>(staged, &tv);
    // BW-MEASURE: the hyper-connection read's form: var = layout variant (0 plain, 1 split, 2 staged), type = 1 for Q8 weights, n_in = down tile,
    // n_out = tokens a down launch, ncols = tokens
    strata::dispatch::kernel(strata::dispatch::kHc, variant, m.a[0].s_down != nullptr ? 1 : 0, tv, chunk_tok, n_tok);
    const size_t per_tok = (staged ? (size_t) 2 * H_TILE : (size_t) tv) * sizeof(float);
    static const bool no_multi_gr = [] {
        const char* no = std::getenv("STRATA_NO_MULTI_GR");
        return no != nullptr && no[0] != '\0' && no[0] != '0';
    }();
    const bool exact_t = !no_multi_gr;
    for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
        const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
        GrMulti c{};
        if (ct == n_tok) {
            c = m;
        } else {
            c.xn = m.xn + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = m.a[c0 + k];
        }
        const size_t smem = (size_t) ct * per_tok;
        const bool max4 = ct <= 4 && gr_down_max4();
        if (staged) {
            const int tg = down_tg(ct);
            if (exact_t && tg > 0 && tg < ct) {
                const dim3 grid(DOWN_BLOCKS + 1, (unsigned) (ct / tg));
                const size_t sm_g = (size_t) tg * per_tok;
                if (tg == 1) gr_down_staged_kernel<N, LR, 1, true><<<grid, THREADS, sm_g, st>>>(c);
                else if (tg == 2) gr_down_staged_kernel<N, LR, 2, true><<<grid, THREADS, sm_g, st>>>(c);
                else gr_down_staged_kernel<N, LR, 3, true><<<grid, THREADS, sm_g, st>>>(c);
            } else
            if (exact_t && ct == 1) gr_down_staged_kernel<N, LR, 1, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 2) gr_down_staged_kernel<N, LR, 2, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 3) gr_down_staged_kernel<N, LR, 3, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 4) gr_down_staged_kernel<N, LR, 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 5) gr_down_staged_kernel<N, LR, 5, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 6) gr_down_staged_kernel<N, LR, 6, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (max4) gr_down_staged_kernel<N, LR, 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_staged_kernel<N, LR><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else if (tv == TV_SM) {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<N, LR, TV_SM, 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<N, LR, TV_SM, kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<N, LR, TV_SM, 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<N, LR, TV_SM><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<N, LR, TV_LG, 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<N, LR, TV_LG, kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<N, LR, TV_LG, 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<N, LR, TV_LG><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
#if !defined(__HIPCC__)
    // SM80+ 4-warp register-preloaded small-M up+gate+mix (0-ULP bitwise gr_up_multi_kernel; STRATA_GR_UP_SMALLM=0 opts out).
    if (!q8w && m.a[0].q8_mixed == nullptr && n_tok >= 2 && n_tok <= kFusedGrMaxT && gr_up_smallm_on()) {
        switch (no_multi_gr ? 0 : n_tok) {
            case 2: hc_up_gate_mix_smallm_kernel<N, LR, 2, true><<<N, 128, 0, st>>>(m); break;
            case 3: hc_up_gate_mix_smallm_kernel<N, LR, 3, true><<<N, 128, 0, st>>>(m); break;
            case 4: hc_up_gate_mix_smallm_kernel<N, LR, 4, true><<<N, 128, 0, st>>>(m); break;
            case 5: hc_up_gate_mix_smallm_kernel<N, LR, 5, true><<<N, 128, 0, st>>>(m); break;
            case 6: hc_up_gate_mix_smallm_kernel<N, LR, 6, true><<<N, 128, 0, st>>>(m); break;
            case 7: if constexpr (kFusedGrMaxT >= 7) { hc_up_gate_mix_smallm_kernel<N, LR, 7, true><<<N, 128, 0, st>>>(m); break; }
                    [[fallthrough]];
            case 8: if constexpr (kFusedGrMaxT >= 8) { hc_up_gate_mix_smallm_kernel<N, LR, 8, true><<<N, 128, 0, st>>>(m); break; }
                    [[fallthrough]];
            default: hc_up_gate_mix_smallm_kernel<N, LR, kFusedGrMaxT, false><<<N, 128, 0, st>>>(m); break;
        }
    } else
#endif
    // 149-cuda: the wide up read (test arm; STRATA_GR_UP_WIDE=1).  The q8_1 tail of S26 needs the 16-column
    // blocks, so the wide kernel is only used when no q8_1 image is written.
    if (!q8w && m.a[0].q8_mixed == nullptr && gr_up_wide_on()) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_wide_kernel<N, LR, 1, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up_wide_kernel<N, LR, 2, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up_wide_kernel<N, LR, 3, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up_wide_kernel<N, LR, 4, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up_wide_kernel<N, LR, 5, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up_wide_kernel<N, LR, 6, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up_wide_kernel<N, LR, kFusedGrMaxT, false><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else
#if STRATA_GR_FAST_BUILD
    if (fast && !q8w) gr_up_fast_kernel<N, LR><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
    else
#endif
#if !STRATA_GR_FAST_BUILD
    if (!q8w && m.a[0].q8_mixed != nullptr && qfuse_hc_local()) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_q32_kernel<N, LR, 1, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 2: gr_up_q32_kernel<N, LR, 2, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 3: gr_up_q32_kernel<N, LR, 3, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 4: gr_up_q32_kernel<N, LR, 4, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 5: gr_up_q32_kernel<N, LR, 5, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 6: gr_up_q32_kernel<N, LR, 6, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            default: gr_up_q32_kernel<N, LR, kFusedGrMaxT, false><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
        }
        return;
    }
#endif
    if (q8w) {   // STRATA_HC_REQ8: the up kernel on int8 rows
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_multi_kernel<N, LR, 1, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up_multi_kernel<N, LR, 2, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up_multi_kernel<N, LR, 3, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up_multi_kernel<N, LR, 4, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up_multi_kernel<N, LR, 5, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up_multi_kernel<N, LR, 6, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up_multi_kernel<N, LR, kFusedGrMaxT, false, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else if (n_tok >= 3 && up75_on()) {   // T 1-2: gr_up_multi_kernel is as fast or faster (fused_gr_bench, cold)
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up75_kernel<N, LR, 1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up75_kernel<N, LR, 2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up75_kernel<N, LR, 3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up75_kernel<N, LR, 4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up75_kernel<N, LR, 5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up75_kernel<N, LR, 6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up75_kernel<N, LR, kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else
    switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
        case 1: gr_up_multi_kernel<N, LR, 1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 2: gr_up_multi_kernel<N, LR, 2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 3: gr_up_multi_kernel<N, LR, 3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 4: gr_up_multi_kernel<N, LR, 4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 5: gr_up_multi_kernel<N, LR, 5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 6: gr_up_multi_kernel<N, LR, 6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        default: gr_up_multi_kernel<N, LR, kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
    }
}

/// STRATA_HC_SPLIT: unset or 2 = the newest the check accepts (staged), 1 = at most split, 0 = the plain read
int env_variant() {
    const char* e = std::getenv("STRATA_HC_SPLIT");
    if (e == nullptr || e[0] == '\0') return kHcStaged;
    if (e[0] == '0') return kHcPlain;
    if (e[0] == '1') return kHcSplit;
    return kHcStaged;
}

// per device: the variant `fused_gr_check` chose (0 = not checked yet)
std::atomic<int> g_variant[64];


#if STRATA_GR_FAST_BUILD
// ---- AMD fast path (STRATA_GR_FAST, default 1; 0 = the old kernels): the same arithmetic per value in the same order, latency
// hidden.  gr_norm: one block per token (as before) but a thread's 10 float4 of R / bo / w_norm are loaded
// before any is used, and xn stays in registers until rs is known (was: store, then re-read the 40 KB).
// gr_up: a warp's 8 rows of w_up and their epilogue inputs are loaded before the dots (was: one row's load chain
// after another).
template <int N>
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m) {
    constexpr int D = N * HC;
    constexpr int NQ = D / (THREADS * 4);   // 10 (N=2560) or 8 (N=2048) float4 per thread
    static_assert(D % (THREADS * 4) == 0, "whole float4 per thread");
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float4 r[NQ], g[NQ];
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        r[k] = *reinterpret_cast<const float4*>(a.R + i);
        g[k] = *reinterpret_cast<const float4*>(a.w_norm + i);
    }
    if (a.apply) {
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const int i = t * 4 + k * THREADS * 4, c = i / N, d = i - c * N;
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r[k].x = fmaf(b.x, gw[c], r[k].x); r[k].y = fmaf(b.y, gw[c], r[k].y);
            r[k].z = fmaf(b.z, gw[c], r[k].z); r[k].w = fmaf(b.w, gw[c], r[k].w);
        }
    }
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4, c = i / N;
        const float sq = r[k].x * r[k].x + r[k].y * r[k].y + r[k].z * r[k].z + r[k].w * r[k].w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        r[k] = make_float4(r[k].x * g[k].x, r[k].y * g[k].y, r[k].z * g[k].z, r[k].w * g[k].w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        const float sr = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) = make_float4(r[k].x * sr, r[k].y * sr, r[k].z * sr, r[k].w * sr);
    }
}
// gr_up: 8 lanes per row instead of a 32-lane warp.  Lane j holds the old lanes j, j+8, j+16, j+24 (and chunk
// 32+j, the old lane j's second chunk): the xor tree's stages 16 and 8 are its own adds (a + b == b + a), stages
// 4, 2, 1 are shuffles inside the 8 - the same tree, bitwise the same sum, 3 shuffles a token instead of 5 and no
// idle lanes on the tail chunks.  A block's 64 rows are 2 passes of 32 groups, their weights loaded up front.
__device__ __forceinline__ float xor8(float v) {
#pragma unroll
#if defined(__HIPCC__)
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
#else
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}
template <int N, int LR>
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, j = t & 7, grp = t >> 3;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    constexpr int CH5 = LR / 64;   // 5 (LR=320) or 4 (LR=256)
    static_assert((LR == 40 * 8 || LR == 32 * 8) && HC * UPM_COLS == 64 && THREADS == 256, "geometry");
    uint4 w[2][CH5];
    float rv[2] = {0.0f, 0.0f}, wn[2] = {0.0f, 0.0f}, rsc[2] = {0.0f, 0.0f}, bo[2] = {0.0f, 0.0f}, ip[2] = {0.0f, 0.0f};
    const bool apply = j < T && m.a[j < T ? j : 0].apply;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[p][q] = __ldg(w4 + j + 8 * q);
        if constexpr (LR > 256) w[p][4] = __ldg(w4 + 32 + j);
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            rv[p] = a.R[i];
            wn[p] = a.w_norm[i];
            rsc[p] = a.rs[c];
            if (apply) { bo[p] = a.bo_prev[d0 + dd]; ip[p] = a.inj_prev[c]; }
        }
    }
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float* l = lo[k];
            float p0 = dot8(w[p][0], l + j * 8);
            if constexpr (LR > 256) p0 += dot8(w[p][4], l + (32 + j) * 8);   // old lane j
            const float p1 = dot8(w[p][1], l + (j + 8) * 8);                               // old lane j + 8
            const float p2 = dot8(w[p][2], l + (j + 16) * 8);                              // old lane j + 16
            const float p3 = dot8(w[p][3], l + (j + 24) * 8);                              // old lane j + 24
            const float s = xor8((p0 + p2) + (p1 + p3));   // stage 16: (j, j+16), (j+8, j+24); stage 8; then 4, 2, 1
            if (j == k) mine = s;
        }
        if (j < T) {
            float x0 = rv[p];
            if (apply) {
                x0 = fmaf(bo[p], 2.0f * sigmoidf_(ip[p] / (float) HC), x0);
                m.a[j].R_out[i] = x0;
            }
            const float x = x0 * wn[p] * rsc[p];
            g[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}
#endif

#if defined(STRATA_HIP_GFX906)
// ---- AMD: `gr_down_multi` split along K.  The CUDA kernel is one warp per row of w_down (320 + 4 rows), 41
// blocks: on a 60-CU gfx906 that left most of the card idle and read the 6.5 MB matrix at ~100 GB/s.  Here a block
// is 8 wavefronts = 8 rows of one K-slice of 2048 (the slice of every token's xn staged in LDS once), 41 x 5
// blocks, and a second kernel adds the 5 slice sums in a fixed order and runs the epilogue.  A token's result does
// not depend on how many tokens share the window (each column is reduced on its own).
constexpr int GS_N = 2560, GS_D = GS_N * HC, GS_LR = 320, GS_DOWN_BLOCKS = GS_LR / WARPS;
constexpr int GS_SL = 2048;                   // K per slice
constexpr int GS_S = GS_D / GS_SL;            // 5 slices
constexpr int GS_ROWS = GS_LR + HC;           // 324: the down rows, then the inject rows
constexpr int GS_WAVES = 8;
static_assert(GS_D % GS_SL == 0 && GS_SL == 64 * 8 * 4, "a lane takes 4 chunks of 8 per slice");
// the slice sums: a module-scope device array is per device by construction, and needs no allocation during a
// graph capture
__device__ float g_gr_part[GS_S * kFusedGrMaxT * GS_ROWS];
__global__ void __launch_bounds__(GS_WAVES * 64) gr_down_split_kernel(GrMulti m) {
    float* part = g_gr_part;
    extern __shared__ __align__(16) float tile[];   // [T][GS_SL]
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int T = m.T, sl = blockIdx.y;
    const bool inject_block = blockIdx.x == GS_DOWN_BLOCKS;
    const int row = inject_block ? wave : blockIdx.x * GS_WAVES + wave;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || wave >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * GS_D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow) + sl * (GS_SL / 8);
    uint4 wv[4];
    if (active) {
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = __ldg(w4 + lane + 64 * q);
    }
    const float4* src4 = reinterpret_cast<const float4*>(m.xn);
    float4* tile4 = reinterpret_cast<float4*>(tile);
    for (int i = t; i < T * (GS_SL / 4); i += GS_WAVES * 64) {
        const int k = i / (GS_SL / 4), off = i - k * (GS_SL / 4);
        tile4[i] = src4[((size_t) k * GS_D + (size_t) sl * GS_SL) / 4 + off];
    }
    __syncthreads();
    if (!active) return;
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int j = lane + 64 * q;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k)
            if (k < T) acc[k] += dot8(wv[q], tile + k * GS_SL + j * 8);
    }
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) break;
        float v = acc[k];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
        if (lane == 0) part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + (inject_block ? GS_LR + row : row)] = v;
    }
}
__global__ void gr_down_finish_kernel(GrMulti m) {
    const float* part = g_gr_part;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = i / GS_ROWS, r = i - k * GS_ROWS;
    if (k >= m.T) return;
    const bool inject = r >= GS_LR;
    if (inject && m.a[0].w_inject == nullptr) return;
    float s = 0.0f;
#pragma unroll
    for (int sl = 0; sl < GS_S; ++sl) s += part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + r];
    if (inject) {
        m.a[k].inject_out[r - GS_LR] = s;
    } else {
        const float x = s / (float) HC;
        m.a[k].lo[r] = x / (1.0f + __expf(-x));
    }
}

#endif

// ================================ S23 experiment (STRATA_HC_Q8=1): the read with the GGUF's Q8_0 projections ======
// The pack holds the hyper-connection projections as BF16 (iq_pack.py --compat-bf16 rounds the GGUF's Q8_0 values to
// BF16: 1.20 GiB per verify step); this read takes the Q8_0 bytes as stored (0.65 GiB - and the GGUF's own values,
// not a rounding of them).  The layout is the stream split of the v3 read above, at 4 chunks per stream: `down` runs
// on (10 groups of 32 rows + the inject rows) x 16 chunks of 640 columns = 176 blocks, each staging its chunk of
// R' * w_norm (unscaled) for the T tokens and writing the chunk's partial dots and sums of squares; `up` sums them
// per stream in a fixed order, applies rs, SwiGLU-free silu, and runs the default epilogue.  Another summation order
// and other weights than the default read: an output-changing step (measured, quality-checked).
constexpr int Q8B = 34;                             // Q8_0 block: fp16 d + 32 int8
constexpr int Q8_RPW = 4;                           // down rows per warp
#if !defined(__HIPCC__)
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
#else
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
#endif
__device__ __forceinline__ uint32_t q8_smem_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}
// Zero-I2F 0-ULP bit-exact int8x4 -> float4 * d using PRMT + FP32 2^23 magic bias (FADD/FMUL pipes, avoids XU I2F).
__device__ __forceinline__ float4 q8_four_fast(uint32_t q, float d) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    const uint32_t qb = q ^ 0x80808080u;
    const float f0 = __fsub_rn(__uint_as_float(__byte_perm(qb, 0x4b000000u, 0x7650u)), 8388736.0f);
    const float f1 = __fsub_rn(__uint_as_float(__byte_perm(qb, 0x4b000000u, 0x7651u)), 8388736.0f);
    const float f2 = __fsub_rn(__uint_as_float(__byte_perm(qb, 0x4b000000u, 0x7652u)), 8388736.0f);
    const float f3 = __fsub_rn(__uint_as_float(__byte_perm(qb, 0x4b000000u, 0x7653u)), 8388736.0f);
    return make_float4(__fmul_rn(d, f0), __fmul_rn(d, f1), __fmul_rn(d, f2), __fmul_rn(d, f3));
#else
    return q8_four(q, d);
#endif
}
// Deterministic 0-ULP sum of squares matching gr_down_q8_kernel's contraction order across all T, RPW, WARPS_D,
// and SM architectures (prevents --use_fast_math / --fmad=true from flipping FMUL(r.x,r.x)+FFMA(r.y,r.y) vs
// FMUL(r.y,r.y)+FFMA(r.x,r.x) depending on register scheduling).
__device__ __forceinline__ float q8_ss4(float4 r) {
    float s = fmaf(r.y, r.y, 0.0f);
    s = fmaf(r.x, r.x, s);
    s = fmaf(r.z, r.z, s);
    s = fmaf(r.w, r.w, s);
    return s;
}
#if !defined(__HIPCC__)
// Decode 4 contiguous Q8_0 blocks (136 B = 34 uint32s) already preloaded coalesced into (w_lo, w_hi) across the warp.
// Produces the exact 0-ULP (q_out, d_out) that lane=(bl<<3)|sub would load via uncoalesced q8_ld16.
__device__ __forceinline__ void q8_decode4blocks_warp(uint32_t w_lo, uint32_t w_hi, int lane, int nblocks,
                                                      uint32_t& q_out, float& d_out) {
    const int bl = lane >> 3, sub = lane & 7;
    const int dw_idx = (bl * 17) >> 1;
    const uint32_t dw = __shfl_sync(0xffffffffu, w_lo, dw_idx);
    const int w0_idx = ((bl * 17 + 1) >> 1) + sub;
    const uint32_t a = __shfl_sync(0xffffffffu, w_lo, w0_idx & 31);
    const uint32_t ah = __shfl_sync(0xffffffffu, w_hi, w0_idx & 31);
    const uint32_t b = __shfl_sync(0xffffffffu, w_lo, (w0_idx + 1) & 31);
    if (bl < nblocks) {
        d_out = q8_half((dw >> ((bl & 1) << 4)) & 0xffffu);
        if ((bl & 1) == 0) {
            q_out = __funnelshift_r(a, b, 16);
        } else {
            q_out = (w0_idx < 32) ? a : ah;
        }
    } else {
        d_out = 0.0f;
        q_out = 0u;
    }
}
#endif

template <int N, int LR, int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_RG = LR / (WARPS * Q8_RPW);        // 10 (320) or 8 (256) row groups (+1: the inject rows)
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC;    // 16 chunks, 4 per stream (640 for 2560, 512 for 2048)
    constexpr int Q8_CPS = N / Q8_KC;                   // 4 chunks per stream
    constexpr int Q8_SPB = Q8_KC / 128;                 // 5 (2560) or 4 (2048) steps of 4 Q8_0 blocks
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == Q8_RG;
    // S25: the inject rows are F32 in the GGUF with BF16-exact values, so by default they are read as the pack's BF16
    // (exact); a Q8_0 copy (STRATA_HC_Q8_INJECT=1) is the other option
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : Q8_RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * Q8_RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;       // lanes 8b..8b+7: one Q8_0 block, 4 values each
    uint32_t q[Q8_RPW][Q8_SPB];
    float dq[Q8_RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dq[r][s] = q8_half(q8_ld16(blk));
            q[r][s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
        }
    }
    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        ssp[k] = 0.0f;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
            ssp[k] += q8_ss4(r);
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows) break;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + prow] = v;
        }
    }
}

template <int N, int LR, int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int USTEPS = (LR + 127) / 128;        // 3 (LR=320) or 2 (LR=256)
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
    constexpr int RPW8 = HC * UPM_COLS / WARPS;     // 8 rows per warp
#pragma unroll 1
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[USTEPS];
#pragma unroll
        for (int s = 0; s < USTEPS; ++s) {   // lane: values 4 lane + 128 s
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < USTEPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc = fmaf(w[s].x, x.x, acc); acc = fmaf(w[s].y, x.y, acc);
                    acc = fmaf(w[s].z, x.z, acc); acc = fmaf(w[s].w, x.w, acc);
                }
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}


// STRATA_HC_Q8 on HIP gfx12: gr_up_q8_kernel with 32 columns / 512 threads a block, so a block owns a whole q8_1 group
// (STRATA_QFUSE_HC: no counter, no fence; the same arithmetic per value as gr_up_q8_kernel)
template <int N, int LR, int T, int G = 1, bool PL = false>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q8_q32_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int USTEPS = (LR + 127) / 128;        // 3 (LR=320) or 2 (LR=256)
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * Q32_COLS;
    constexpr int RPW8 = HC * Q32_COLS / Q32_WARPS;     // 8 rows per warp
    constexpr int NG = RPW8 / G;
    constexpr int NB = PL ? 2 : 1;
    float4 w[NB][G][USTEPS];
    float rvA[NB][G], wnA[NB][G], boA[NB][G], ipA[NB][G];
    bool applyA[NB][G];
    // G rows a warp are loaded together (weights, R, w_norm, bo, inj) before the first of them is computed and stored: the in-place
    // R_out store of one row otherwise ends the loads the compiler could issue for the next (G = 1 is the plain one-row loop).  PL: the
    // next group is loaded before this one is computed, the first before the norm / partial-sum phases (their latency hides the weights').
    // Every row's arithmetic is unchanged, so the outputs are bitwise the same.
    auto load_grp = [&](int qq0, int bf) {
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (qq0 + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < USTEPS; ++s) {   // lane: values 4 lane + 128 s
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    w[bf][gg][s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
                } else {
                    w[bf][gg][s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            rvA[bf][gg] = 0.0f; wnA[bf][gg] = 0.0f; boA[bf][gg] = 0.0f; ipA[bf][gg] = 0.0f;
            applyA[bf][gg] = false;
            if (lane < T) {
                const FusedGrArgs& a = m.a[lane];
                rvA[bf][gg] = a.R[i];
                wnA[bf][gg] = a.w_norm[i];
                applyA[bf][gg] = a.apply;
                if (applyA[bf][gg]) { boA[bf][gg] = a.bo_prev[d0 + dd]; ipA[bf][gg] = a.inj_prev[c]; }
            }
        }
    };
    if constexpr (PL) load_grp(0, 0);
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += Q32_THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < NG; ++sg) {
        const int bf = PL ? (sg & 1) : 0;
        if constexpr (PL) { if (sg + 1 < NG) load_grp((sg + 1) * G, bf ^ 1); }
        else load_grp(sg * G, 0);
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (sg * G + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            float rv = rvA[bf][gg];
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < USTEPS; ++s) {
                    const int v = 4 * lane + 128 * s;
                    if (v < LR) {
                        const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                        acc = fmaf(w[bf][gg][s].x, x.x, acc); acc = fmaf(w[bf][gg][s].y, x.y, acc);
                        acc = fmaf(w[bf][gg][s].z, x.z, acc); acc = fmaf(w[bf][gg][s].w, x.w, acc);
                    }
                }
                acc = warp_sum(acc);
                if (lane == k) mine = acc;
            }
            if (lane < T) {
                if (applyA[bf][gg]) {
                    rv = fmaf(boA[bf][gg], 2.0f * sigmoidf_(ipA[bf][gg] / (float) HC), rv);
                    m.a[lane].R_out[i] = rv;
                }
                const float x = rv * wnA[bf][gg] * rsS[lane][c];
                g[lane][c][dd] = x * sigmoidf_(mine);
            }
        }
    }
    __syncthreads();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    __syncthreads();
    // the block owns the whole q8_1 group (32 columns): quantize it here (gr_up_q32_kernel's tail), no counter, no fence
    if (m.a[0].q8_mixed != nullptr && warp < T) {
        const float xi = m.a[warp].mixed[d0 + lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}



// S26 STRATA_TSUM=1: gr_down_q8_kernel / gr_up_q8_kernel with each row's T per-token warp sums (and the sums of
// squares) as one transposed butterfly (s26_tsum.cuh): bitwise the same values (S26 ws4 harness, every output equal,
// T 1-4: 1.00 / 1.03 / 1.03 / 1.15x per read). PF (all rows' weights in registers before the part / lo phase) was
// slower (0.92-1.03x) and is off.
using s26ts::tsum;
using s26ts::tsum_token;
using s26ts::tsum_lane;
using s26ts::pow2_ceil;
// gr_down_q8_kernel / gr_up_q8_kernel with every per-token warp sum done as one transposed butterfly per row (tsum)
template <int N, int LR, int T, int RPW = Q8_RPW, bool PFS = false>
__global__ void __launch_bounds__(THREADS, (RPW == 1 && T <= 4) ? 4 : 2)
gr_down_q8_fast_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC, Q8_SPB = Q8_KC / 128;
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    static_assert(((D / 32) * Q8B) % 4 == 0 && ((Q8_KC / 32) * Q8B) % 4 == 0 && (Q8_KC % 128) == 0,
                  "q8 down 4B coalesced alignment");
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if constexpr (PFS) {
        // Staging loads issued in parallel (hoisting shared w_norm once and capping batch width at 4 to keep 0 spills at T=5..8).
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
            constexpr int B = (T <= 2) ? T : 2;
#pragma unroll
            for (int k0 = 0; k0 < T; k0 += B) {
                float4 rr[B], bb[B];
                float gwk[B];
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                        gwk[j] = 0.0f;
                        if (a.apply) {
                            bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                            gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.a[k].apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        ssp[k] += q8_ss4(r);
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
            ssp[k] += q8_ss4(r);
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll 1
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
#if !defined(__HIPCC__)
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row + (size_t) (4 * s) * Q8B);
                const uint32_t wlo = __ldg(p32 + lane);
                const uint32_t whi = (lane < 2) ? __ldg(p32 + 32 + lane) : 0u;
                uint32_t qv = 0u;
                float dqv = 0.0f;
                q8_decode4blocks_warp(wlo, whi, lane, 4, qv, dqv);
                w = q8_four(qv, dqv);
#else
                const uint8_t* blk = row + (4 * s + bl) * Q8B;
                const float dqv = q8_half(q8_ld16(blk));
                const uint32_t qv = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                w = q8_four(qv, dqv);
#endif
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

// Wave E2 Batch 2B (SLENDER_GR_DOWN_NOSPILL=1 default on CUDA, 0 opts out):
// 0-ULP bit-exact spill-free Q8_0 HC-down kernel across T=1..8, RPW=1/2/4, N=2048/2560:
//   - Hoists shared w_norm once per staging thread and stages PFS in <=2-token chunks.
//   - Computes ssp/tsum/red only on rg == 0 using exact q8_ss4(r) matching gr_down_q8_fast_kernel.
//   - Streams Q8_0 weights one row at a time per r iteration (#pragma unroll 1) instead of keeping
//     all RPW rows live in registers across PFS staging -> STACK:0 LOCAL:0 on sm_86/sm_89/sm_120.
template <int N, int LR, int T, int RPW>
__global__ void __launch_bounds__(THREADS, (RPW == 1 && T <= 4) ? 4 : 2)
gr_down_q8_nospill_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC, Q8_SPB = Q8_KC / 128;
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    static_assert(((D / 32) * Q8B) % 4 == 0 && ((Q8_KC / 32) * Q8B) % 4 == 0 && (Q8_KC % 128) == 0 &&
                      (Q8_KC / 4) <= THREADS,
                  "gr_down_q8_nospill geometry");
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
        constexpr int B = (T <= 2) ? T : 2;
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += B) {
            float4 rr[B], bb[B];
            float gwk[B];
#pragma unroll
            for (int j = 0; j < B; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    const FusedGrArgs& a = m.a[k];
                    rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                    gwk[j] = 0.0f;
                    if (a.apply) {
                        bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                        gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < B; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    float4 r = rr[j];
                    if (m.a[k].apply) {
                        const float4 b = bb[j];
                        r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                        r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                    }
                    if (rg == 0) ssp[k] += q8_ss4(r);
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                }
            }
        }
    }
    if (rg == 0) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
#if !defined(__HIPCC__)
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row + (size_t) (4 * s) * Q8B);
                const uint32_t wlo = __ldg(p32 + lane);
                const uint32_t whi = (lane < 2) ? __ldg(p32 + 32 + lane) : 0u;
                uint32_t qv = 0u;
                float dqv = 0.0f;
                q8_decode4blocks_warp(wlo, whi, lane, 4, qv, dqv);
                w = q8_four(qv, dqv);
#else
                const uint8_t* blk = row + (4 * s + bl) * Q8B;
                const float dqv = q8_half(q8_ld16(blk));
                const uint32_t qv = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                w = q8_four(qv, dqv);
#endif
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int N, int LR, int T, bool PF = false>
__global__ void __launch_bounds__(THREADS) gr_up_q8_fast_kernel(GrMulti m, const float* __restrict__ part,
                                                                const float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int USTEPS = (LR + 127) / 128;        // 3 (LR=320) or 2 (LR=256)
    constexpr int P = pow2_ceil(T);
    constexpr int RPW8 = HC * UPM_COLS / WARPS;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    // PF: every row's weights in registers before the part / lo phase (its latency hides the weight read)
    uint32_t pq[PF ? RPW8 : 1][USTEPS];
    float pd[PF ? RPW8 : 1][USTEPS];
    if constexpr (PF) {
#pragma unroll
        for (int qq = 0; qq < RPW8; ++qq) {
            const int r = warp + qq * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < USTEPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    pq[qq][s] = q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16;
                    pd[qq][s] = q8_half(q8_ld16(blk));
                } else {
                    pq[qq][s] = 0u; pd[qq][s] = 0.0f;
                }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll(PF ? RPW8 : 2)
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[USTEPS];
#pragma unroll
        for (int s = 0; s < USTEPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (PF) {
                w[s] = v < LR ? q8_four(pq[PF ? qq : 0][s], pd[PF ? qq : 0][s]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
#pragma unroll
            for (int s = 0; s < USTEPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w[s].x, x.x, acc[k]); acc[k] = fmaf(w[s].y, x.y, acc[k]);
                    acc[k] = fmaf(w[s].z, x.z, acc[k]); acc[k] = fmaf(w[s].w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[tk].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            g[tk][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

constexpr int UP8_COLS = 8;

// Reduce down partial sums & sums-of-squares once across T blocks (used at T>=2 for up_v2, T>=5 for up8, or
// STRATA_GR_Q8_MID=1 so 256/320 up CTAs read only T*LR floats of lo instead of T*16*PR floats of part). 0-ULP bit-exact.
template <int N, int LR, int T>
__global__ void __launch_bounds__(((LR + HC + 31) & ~31)) gr_mid_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                                           const float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    const int t = threadIdx.x, k = blockIdx.x;
    __shared__ float rsS[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    if (t < PR) {
        const int r = t;
        if (r >= LR && (m.a[k].inject_out == nullptr || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) return;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

// 0-ULP bit-exact coalesced Q8_0 up projection (UP8_COLS=8 -> 256 CTAs for N=2048, 320 CTAs for N=2560):
// streams all 4 streams x 8 rows of q8_up via 16-byte cp.async.cg.shared.global into smem at cycle 0 overlapped
// with rsS + part->lo reduction, computes exact FP32 tsum<P> dot products from smem, runs a coalesced R/w_norm/R_out
// epilogue, and optionally fuses q8_1 quantization via gr_q8_tail_n<4> (STRATA_QFUSE=1).
template <int N, int LR, int T, bool USE_MID = false>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : ((T <= 6) ? 3 : 2))
gr_up_q8_fast_u8_kernel(GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int NB_UP = LR / 32;                              // 10 (LR=320) or 8 (LR=256)
    constexpr int USTEPS = (LR + 127) / 128;                    // 3 (LR=320) or 2 (LR=256)
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;        // 2,720 B (320) or 2,176 B (256), both % 16 == 0
    constexpr int STREAM_U4 = STREAM_BYTES / 16;                // 170 (320) or 136 (256)
    constexpr int P = pow2_ceil(T);
    static_assert(STREAM_BYTES % 16 == 0 && (N % UP8_COLS) == 0 && (32 % UP8_COLS) == 0 &&
                      UP8_COLS == WARPS && (LR % 4) == 0 && (LR / 4) <= THREADS && (T * HC * UP8_COLS) <= THREADS,
                  "gr_up_q8_fast_u8 geometry");
    __shared__ __align__(16) uint4 s_w[HC][STREAM_U4];          // 8.7 KB (2048/256) or 10.9 KB (2560/320)
    __shared__ __align__(16) float lo[T][LR];                   // T * 1.0 KB or T * 1.25 KB
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UP8_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // 1. Issue 100% coalesced 16-byte async HBM weight loads for all 4 streams immediately at cycle 0.
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) {
            cp_async16(&s_w[lc][u], src4 + u);
        }
    }
    cp_async_commit();

    // 2. While HBM DMA fills s_w in the background, build rsS and lo.
    if constexpr (USE_MID) {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            rsS[k][c] = m.a[k].rs[c];
        }
        if (t < LR / 4) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                *reinterpret_cast<float4*>(&lo[k][4 * t]) = *reinterpret_cast<const float4*>(m.a[k].lo + 4 * t);
            }
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(ss / (float) N + m.a[k].eps);
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int i = t; i < T * PR; i += THREADS) {
            const int k = i / PR, r = i - k * PR;
            if (r >= LR && (blockIdx.x != 0 || m.a[k].inject_out == nullptr ||
                            (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr)))
                continue;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            if (r < LR) {
                const float x = sum / (float) HC;
                lo[k][r] = x / (1.0f + __expf(-x));
            } else {
                m.a[k].inject_out[r - LR] = sum;
            }
        }
    }
    cp_async_wait0();
    __syncthreads();

    // 3. Exact FP32 dot products from smem (warp owns column dd = warp across all HC streams).
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const uint8_t* row = reinterpret_cast<const uint8_t*>(s_w[c]) + (size_t) warp * NB_UP * Q8B;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < USTEPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                const uint32_t q32 = q8_smem_ld16(blk + 2 + (v & 31)) | (q8_smem_ld16(blk + 4 + (v & 31)) << 16);
                const float4 w = q8_four(q32, q8_half(q8_smem_ld16(blk)));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) g[tk][c][warp] = sigmoidf_(mine);
    }
    __syncthreads();

    // 4. Coalesced epilogue across dd=0..7 (exact non-contracted mul/add rounding for 0-ULP parity).
    if (t < T * HC * UP8_COLS) {
        const int k = t >> 5;
        const int sc = (t >> 3) & 3;
        const int dd = t & 7;
        const int r_idx = sc * N + d0 + dd;
        const FusedGrArgs& a = m.a[k];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float x = __fmul_rn(__fmul_rn(rv, a.w_norm[r_idx]), rsS[k][sc]);
        g[k][sc][dd] = __fmul_rn(x, g[k][sc][dd]);
    }
    __syncthreads();

    if (t < T * UP8_COLS) {
        const int k = t >> 3;
        const int col = t & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum = __fadd_rn(sum, g[k][sc][col]);
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);   // S26 STRATA_QFUSE (4 blocks per 32-col group)
}

#if !defined(__HIPCC__)
static void set_max_smem_carveout_impl(const void* fn, std::atomic<uint64_t>& done_mask) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    const uint64_t bit = 1ull << (unsigned) dev;
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0) return;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    done_mask.fetch_or(bit, std::memory_order_relaxed);
}

// W5-A: 0-ULP bit-exact Q8_0 down projection with per-warp double-buffered 16-byte cp.async.cg, zero-I2F
// q8_four_fast, hoisted-w_norm PFS (B=min(T,2), warp-broadcast gw), branch-free Q8 hot loop (early inj return),
// and 2-row-per-warp xs reuse for T<=4 (1-row ping-pong for T>=5).
template <int N, int LR, int T, int WARPS_D, int RPW>
__global__ void __launch_bounds__(WARPS_D * 32, (WARPS_D == 4) ? ((T <= 4) ? 8 : 6) : ((T <= 4) ? 4 : 3))
gr_down_q8_v2_kernel(GrMulti m, float* part_, float* ssg_) {
    float* STRATA_PDL_RESTRICT part = part_;
    float* STRATA_PDL_RESTRICT ssg = ssg_;
    constexpr int THREADS_D = WARPS_D * 32;
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC, Q8_SPB = Q8_KC / 128;
    constexpr int NB_CHUNK = Q8_KC / 32;                    // 16 (N=2048) or 20 (N=2560)
    constexpr int ROW_BYTES = NB_CHUNK * Q8B;               // 544 B (N=2048) or 680 B (N=2560)
    constexpr int ROW_STRIDE = (D / 32) * Q8B;              // 8704 B (N=2048) or 10880 B (N=2560), both % 16 == 0
    constexpr int ROW_U4 = (ROW_BYTES + 15) / 16;           // 34 (N=2048) or 43 (N=2560)
    constexpr bool NEED_ALIGN8 = (ROW_BYTES % 16) != 0;     // false (N=2048), true (N=2560: odd kc aligns down 8 B)
    constexpr int N4 = Q8_KC / 4;                           // 128 (N=2048) or 160 (N=2560)
    constexpr int STAGE_W = N4 / 32;                        // 4 (N=2048) or 5 (N=2560)
    constexpr int RG_ = LR / (WARPS_D * RPW);
    constexpr int P = pow2_ceil(T);
    constexpr int WSLOTS = (RPW >= 2) ? 2 : 1;
    constexpr bool PAIR_ROWS = (T <= 4 && RPW >= 2 && (RPW % 2) == 0);
    static_assert((ROW_STRIDE % 16) == 0 && (ROW_BYTES % 8) == 0 && ROW_U4 > 32 && ROW_U4 <= 64 &&
                      (LR % (WARPS_D * RPW)) == 0 && WARPS_D >= HC && (N4 % 32) == 0 && N4 <= THREADS_D + 32,
                  "gr_down_q8_v2 geometry");

    __shared__ __align__(16) uint4 s_w[WSLOTS][WARPS_D][ROW_U4];
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[STAGE_W][T];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = (rg == RG_);
    const int row0 = (rg * WARPS_D + warp) * RPW;
    const int byte_off = NEED_ALIGN8 ? ((kc & 1) ? 8 : 0) : 0;

    auto preload_row = [&](int r_local, int slot) {
        const uint8_t* row_ptr = m.a[0].q8_down + (size_t) (row0 + r_local) * ROW_STRIDE + (size_t) kc * ROW_BYTES;
        const uint4* src4 = reinterpret_cast<const uint4*>(row_ptr - byte_off);
        cp_async16(&s_w[slot][warp][lane], src4 + lane);
        if (lane < ROW_U4 - 32) {
            cp_async16(&s_w[slot][warp][32 + lane], src4 + 32 + lane);
        }
    };

    // 1. Issue Cycle-0 16-byte async weight preloads overlapped with PFS activation staging (and predecessor via PDL).
    if (!inj) {
        if constexpr (PAIR_ROWS) {
            preload_row(0, 0);
            preload_row(1, 1);
            cp_async_commit();
        } else {
            preload_row(0, 0);
            cp_async_commit();
            if constexpr (RPW >= 2) {
                preload_row(1, 1);
                cp_async_commit();
            }
        }
    }
    pdl_wait();
    pdl_trigger();

    // 2. Hoisted-w_norm PFS staging (B=min(T,2), warp-broadcast gw). Exact 0-ULP ssg reduction order.
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    float gw_lane = 0.0f;
    if (lane < T && m.a[lane].apply) {
        gw_lane = 2.0f * sigmoidf_(m.a[lane].inj_prev[c] / (float) HC);
    }
    auto stage_vec4 = [&](int idx, float (&ssp)[P]) {
        const int col = kc * Q8_KC + 4 * idx;
        const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
        constexpr int B = (T <= 2) ? T : 2;
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += B) {
            float4 rr[B], bb[B];
            float gwk[B];
#pragma unroll
            for (int j = 0; j < B; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    const FusedGrArgs& a = m.a[k];
                    rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                    gwk[j] = __shfl_sync(0xffffffffu, gw_lane, k);
                    if (a.apply) bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                }
            }
#pragma unroll
            for (int j = 0; j < B; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    float4 r = rr[j];
                    if (m.a[k].apply) {
                        const float4 b = bb[j];
                        r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                        r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                    }
                    if (rg == 0) ssp[k] += q8_ss4(r);
                    *reinterpret_cast<float4*>(&xs[k][4 * idx]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                }
            }
        }
    };

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if (t < N4) {
        stage_vec4(t, ssp);
    }
    if (rg == 0 && warp < STAGE_W) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    if constexpr (N4 > THREADS_D) {
        // N=2560 (N4=160) with WARPS_D=4 (THREADS_D=128): warp 0 stages tail 128..159 into red[4] for exact ssg order.
        if (warp == 0) {
            float ssp1[P];
#pragma unroll
            for (int k = 0; k < P; ++k) ssp1[k] = 0.0f;
            stage_vec4(THREADS_D + lane, ssp1);
            if (rg == 0) {
                const float v = tsum<P>(ssp1, lane);
                if (owner) red[WARPS_D][tk] = v;
            }
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < STAGE_W; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }

    const int sub = lane & 7, bl = lane >> 3;

    // 3. Separate inject path + early return (keeps Q8 hot loop completely branch-free).
    if (inj) {
        const bool have_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
        if (!have_inj || warp >= HC) return;
        const bool inj_bf16 = (m.a[0].q8_inject == nullptr);
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        if (inj_bf16) {
            const uint16_t* wr = m.a[0].w_inject + (size_t) warp * D + (size_t) kc * Q8_KC;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int v = 32 * (4 * s + bl) + 4 * sub;
                const uint2 b = *reinterpret_cast<const uint2*>(wr + v);
                const float4 w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                             __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        } else {
            const uint8_t* wr = m.a[0].q8_inject + (size_t) warp * ROW_STRIDE + (size_t) kc * ROW_BYTES;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int v = 32 * (4 * s + bl) + 4 * sub;
                const uint8_t* blk = wr + (4 * s + bl) * Q8B;
                const uint32_t q32 = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                const float4 w = q8_four_fast(q32, q8_half(q8_ld16(blk)));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        }
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + LR + warp] = v;
        return;
    }

    // 4. Branch-free Q8 hot loop from per-warp smem.
    if constexpr (PAIR_ROWS) {
#pragma unroll 1
        for (int r0 = 0; r0 < RPW; r0 += 2) {
            cp_async_wait0();
            __syncwarp();
            const uint8_t* wptr0 = reinterpret_cast<const uint8_t*>(s_w[0][warp]) + byte_off;
            const uint8_t* wptr1 = reinterpret_cast<const uint8_t*>(s_w[1][warp]) + byte_off;
            float acc0[P], acc1[P];
#pragma unroll
            for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int v = 32 * (4 * s + bl) + 4 * sub;
                const uint8_t* blk0 = wptr0 + (4 * s + bl) * Q8B;
                const uint8_t* blk1 = wptr1 + (4 * s + bl) * Q8B;
                const uint32_t q0 = q8_smem_ld16(blk0 + 2 + 4 * sub) | (q8_smem_ld16(blk0 + 4 + 4 * sub) << 16);
                const float4 w0 = q8_four_fast(q0, q8_half(q8_smem_ld16(blk0)));
                const uint32_t q1 = q8_smem_ld16(blk1 + 2 + 4 * sub) | (q8_smem_ld16(blk1 + 4 + 4 * sub) << 16);
                const float4 w1 = q8_four_fast(q1, q8_half(q8_smem_ld16(blk1)));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                    acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                    acc1[k] = fmaf(w1.x, x.x, acc1[k]); acc1[k] = fmaf(w1.y, x.y, acc1[k]);
                    acc1[k] = fmaf(w1.z, x.z, acc1[k]); acc1[k] = fmaf(w1.w, x.w, acc1[k]);
                }
            }
            __syncwarp();
            if (r0 + 2 < RPW) {
                preload_row(r0 + 2, 0);
                preload_row(r0 + 3, 1);
                cp_async_commit();
            }
            const float v0 = tsum<P>(acc0, lane);
            const float v1 = tsum<P>(acc1, lane);
            if (owner) {
                const size_t base_out = ((size_t) tk * Q8_NKC + kc) * PR + row0 + r0;
                part[base_out] = v0;
                part[base_out + 1] = v1;
            }
        }
    } else {
#pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            const int cur = (WSLOTS == 2) ? (r & 1) : 0;
            if (r + 1 < RPW) cp_async_wait1();
            else cp_async_wait0();
            __syncwarp();
            const uint8_t* wptr = reinterpret_cast<const uint8_t*>(s_w[cur][warp]) + byte_off;
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int v = 32 * (4 * s + bl) + 4 * sub;
                const uint8_t* blk = wptr + (4 * s + bl) * Q8B;
                const uint32_t q32 = q8_smem_ld16(blk + 2 + 4 * sub) | (q8_smem_ld16(blk + 4 + 4 * sub) << 16);
                const float4 w = q8_four_fast(q32, q8_half(q8_smem_ld16(blk)));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
            __syncwarp();
            if constexpr (RPW > 2) {
                if (r + 2 < RPW) {
                    preload_row(r + 2, cur);
                    cp_async_commit();
                }
            }
            const float v = tsum<P>(acc, lane);
            if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + row0 + r] = v;
        }
    }
}

// W5-A: 0-ULP bit-exact Q8_0 up projection (UP8_COLS=8, THREADS=128 = 4 warps, 256/320 CTAs):
// 2-stream ping-pong s_w[2][STREAM_U4] (half SMEM -> 8 CTAs/SM with Carveout=100), unrolled branch-free
// cp.async.cg.16 overlapped with rsS + lo float4 load, 2 cols/warp loading lo[k][v] once + q8_four_fast,
// 100%-active coalesced epilogue at T=4 + fixed gr_q8_tail_n<4>.
template <int N, int LR, int T, bool USE_MID = true>
__global__ void __launch_bounds__(128, 8)
gr_up_q8_v2_kernel(GrMulti m, const float* part_, const float* ssg_) {
    const float* STRATA_PDL_RESTRICT part = part_;
    const float* STRATA_PDL_RESTRICT ssg = ssg_;
    constexpr int THREADS_U = 128;
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int NB_UP = LR / 32;                              // 10 (LR=320) or 8 (LR=256)
    constexpr int USTEPS = (LR + 127) / 128;                    // 3 (LR=320) or 2 (LR=256)
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;        // 2,720 B (320) or 2,176 B (256), both % 16 == 0
    constexpr int STREAM_U4 = STREAM_BYTES / 16;                // 170 (320) or 136 (256)
    constexpr int P = pow2_ceil(T);
    static_assert((STREAM_BYTES % 16) == 0 && STREAM_U4 > THREADS_U && STREAM_U4 <= 2 * THREADS_U &&
                      (N % UP8_COLS) == 0 && (32 % UP8_COLS) == 0 && (LR % 4) == 0 && (LR / 4) <= THREADS_U,
                  "gr_up_q8_v2 geometry");

    __shared__ __align__(16) uint4 s_w[2][STREAM_U4];           // 4.25 KB (2048/256) or 5.31 KB (2560/320)
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UP8_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    auto preload_stream = [&](int sc, int slot) {
        const uint4* src4 = reinterpret_cast<const uint4*>(
            m.a[0].q8_up + (size_t) (sc * N + d0) * NB_UP * Q8B);
        cp_async16(&s_w[slot][t], src4 + t);
        if (t < STREAM_U4 - THREADS_U) {
            cp_async16(&s_w[slot][THREADS_U + t], src4 + THREADS_U + t);
        }
        cp_async_commit();
    };

    // 1. Cycle-0 async preload of streams c=0 and c=1 overlapped with gr_down via PDL + rsS/lo staging.
    preload_stream(0, 0);
    preload_stream(1, 1);
    pdl_wait();
    pdl_trigger();

    if constexpr (USE_MID) {
        if (t < T * HC) {
            const int k = t / HC, sc = t - k * HC;
            rsS[k][sc] = m.a[k].rs[sc];
        }
        if (t < LR / 4) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                *reinterpret_cast<float4*>(&lo[k][4 * t]) = *reinterpret_cast<const float4*>(m.a[k].lo + 4 * t);
            }
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, sc = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + sc * Q8_CPS + j];
            const float r = rsqrtf(ss / (float) N + m.a[k].eps);
            rsS[k][sc] = r;
            if (blockIdx.x == 0) m.a[k].rs[sc] = r;
        }
        __syncthreads();
        for (int i = t; i < T * PR; i += THREADS_U) {
            const int k = i / PR, r = i - k * PR;
            if (r >= LR && (blockIdx.x != 0 || m.a[k].inject_out == nullptr ||
                            (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr)))
                continue;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + sc * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][sc], p, sum);
            }
            if (r < LR) {
                const float x = sum / (float) HC;
                lo[k][r] = x / (1.0f + __expf(-x));
            } else {
                m.a[k].inject_out[r - LR] = sum;
            }
        }
    }

    // 2. 2-stream ping-pong loop over c=0..3: 2 columns per warp, loading lo[k][v] once for both rows.
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    const int dd0 = 2 * warp;
    const int dd1 = dd0 + 1;

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int cur = c & 1;
        if (c + 1 < HC) cp_async_wait1();
        else cp_async_wait0();
        __syncthreads();

        const uint8_t* row0 = reinterpret_cast<const uint8_t*>(s_w[cur]) + (size_t) dd0 * NB_UP * Q8B;
        const uint8_t* row1 = reinterpret_cast<const uint8_t*>(s_w[cur]) + (size_t) dd1 * NB_UP * Q8B;
        float acc0[P], acc1[P];
#pragma unroll
        for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
        for (int s = 0; s < USTEPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk0 = row0 + (v >> 5) * Q8B;
                const uint8_t* blk1 = row1 + (v >> 5) * Q8B;
                const uint32_t q0 = q8_smem_ld16(blk0 + 2 + (v & 31)) | (q8_smem_ld16(blk0 + 4 + (v & 31)) << 16);
                const float4 w0 = q8_four_fast(q0, q8_half(q8_smem_ld16(blk0)));
                const uint32_t q1 = q8_smem_ld16(blk1 + 2 + (v & 31)) | (q8_smem_ld16(blk1 + 4 + (v & 31)) << 16);
                const float4 w1 = q8_four_fast(q1, q8_half(q8_smem_ld16(blk1)));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                    acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                    acc1[k] = fmaf(w1.x, x.x, acc1[k]); acc1[k] = fmaf(w1.y, x.y, acc1[k]);
                    acc1[k] = fmaf(w1.z, x.z, acc1[k]); acc1[k] = fmaf(w1.w, x.w, acc1[k]);
                }
            }
        }
        if (c + 2 < HC) {
            __syncthreads();
            preload_stream(c + 2, cur);
        }
        const float mine0 = tsum<P>(acc0, lane);
        const float mine1 = tsum<P>(acc1, lane);
        if (owner) {
            g[tk][c][dd0] = sigmoidf_(mine0);
            g[tk][c][dd1] = sigmoidf_(mine1);
        }
    }
    __syncthreads();

    // 3. Coalesced epilogue (100% active at T=4: T*HC*8 == 128) with exact non-contracted mul/add rounding.
#pragma unroll
    for (int idx = t; idx < T * HC * UP8_COLS; idx += THREADS_U) {
        const int k = idx >> 5;
        const int sc = (idx >> 3) & 3;
        const int dd = idx & 7;
        const int r_idx = sc * N + d0 + dd;
        const FusedGrArgs& a = m.a[k];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float x = __fmul_rn(__fmul_rn(rv, a.w_norm[r_idx]), rsS[k][sc]);
        g[k][sc][dd] = __fmul_rn(x, g[k][sc][dd]);
    }
    __syncthreads();

    if (t < T * UP8_COLS) {
        const int k = t >> 3;
        const int col = t & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum = __fadd_rn(sum, g[k][sc][col]);
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);   // S26 STRATA_QFUSE (4 blocks per 32-col group)
}
#endif

// Clean-room MIT sm_80+ INT8 Tensor Core Q8_0 hyper-connection read (opt-in STRATA_HC_Q8_TC=1|2 on sm_80+ CUDA;
// default 0 keeps the 0-ULP bit-exact coalesced FP32 path above).
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_GR_Q8_TC_SM80 1
#else
#define STRATA_GR_Q8_TC_SM80 0
#endif

#if STRATA_GR_Q8_TC_SM80
__device__ __forceinline__ void gr_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

template <int N, int LR, int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_tc_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int NB = Q8_KC / 32;            // 20 (N=2560) or 16 (N=2048)
    constexpr int ROW_BYTES = NB * Q8B;       // 680 B (2560) or 544 B (2048), both % 8 == 0
    constexpr int ROW_U2 = ROW_BYTES / 8;     // 85 or 68 uint2s per row chunk
    constexpr int TC_RG = LR / 16;            // 20 (320) or 16 (256) row groups (+1 inject)
    static_assert(ROW_BYTES % 8 == 0 && (LR % 16) == 0, "gr_down_q8_tc geometry");
    __shared__ alignas(16) int8_t xs_q[8][Q8_KC];
    __shared__ float xs_d[8][NB];
    __shared__ float red_b[8][NB];
    __shared__ alignas(16) uint2 s_w[16][ROW_U2];
    __shared__ float p_acc[WARPS][8][16];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = (rg == TC_RG);

    for (int kb = warp; kb < T * NB; kb += WARPS) {
        const int k = kb / NB;
        const int b = kb - k * NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * Q8_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        xs_q[k][b * 32 + lane] = (int8_t) qv;
        if (lane == 0) xs_d[k][b] = dx;
    }

    const size_t row_stride = (size_t) (D / 32) * Q8B;
    const uint8_t* base_w = m.a[0].q8_down + (size_t) kc * ROW_BYTES;
    const int r_base = rg * 16;

    if (!inj) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            const uint2* src2 = reinterpret_cast<const uint2*>(base_w + (size_t) (r_base + lr) * row_stride);
            for (int u = lane; u < ROW_U2; u += 32) s_w[lr][u] = __ldg(src2 + u);
        }
    }
    __syncthreads();

    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) s += red_b[t][b];
        ssg[t * Q8_NKC + kc] = s;
    }

    if (inj) {
        const bool have_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
        if (!have_inj || warp >= HC) return;
        const bool inj_bf16 = (m.a[0].q8_inject == nullptr);
        const int r = warp;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        if (inj_bf16) {
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * Q8_KC;
            for (int b = 0; b < NB; ++b) {
                const float wv = __uint_as_float((uint32_t) wr[b * 32 + lane] << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = fmaf(wv * xs_d[k][b], (float) xs_q[k][b * 32 + lane], acc[k]);
            }
        } else {
            const uint8_t* wr = m.a[0].q8_inject + (size_t) r * (D / 32) * Q8B + (size_t) kc * ROW_BYTES;
            for (int b = 0; b < NB; ++b) {
                const uint8_t* blk = wr + b * Q8B;
                const float dw = q8_half(q8_ld16(blk));
                const int wq = (int) (int8_t) blk[2 + lane];
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = fmaf(dw * xs_d[k][b], (float) (wq * (int) xs_q[k][b * 32 + lane]), acc[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + LR + r] = v;
        }
        return;
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int b_start = (warp * NB) / WARPS;
    const int b_end = ((warp + 1) * NB) / WARPS;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = xs_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = xs_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
    if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
    __syncthreads();

    if (t < T * 16) {
        const int tk = t >> 4;
        const int lr = t & 15;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
        part[((size_t) tk * Q8_NKC + kc) * PR + r_base + lr] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int N, int LR, int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_kernel(GrMulti m, const float* __restrict__ part,
                                                              const float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int NB_UP = LR / 32;                              // 10 (LR=320) or 8 (LR=256)
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;        // 2,720 B or 2,176 B (% 16 == 0)
    constexpr int STREAM_U4 = STREAM_BYTES / 16;                // 170 or 136
    static_assert(STREAM_BYTES % 16 == 0 && (N % UP8_COLS) == 0, "gr_up_q8_tc geometry");
    __shared__ alignas(16) int8_t lo_q[8][LR];
    __shared__ float lo_d[8][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float g_out[T][HC][UP8_COLS];
    __shared__ float p_acc[4][HC][8][UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // Issue 100% coalesced 16-byte async HBM weight loads overlapped with rsS + part->lo_q/lo_d.
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) cp_async16(&s_w[lc][u], src4 + u);
    }
    cp_async_commit();

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();

    for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
        const int k = kb / NB_UP;
        const int b = kb - k * NB_UP;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        lo_q[k][r] = (int8_t) qv;
        if (lane == 0) lo_d[k][b] = dx;
    }
    if (blockIdx.x == 0 && m.a[0].inject_out != nullptr &&
        (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
        const int k = t / HC, ir = t - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
            sum = fmaf(rsS[k][c], p, sum);
        }
        m.a[k].inject_out[ir] = sum;
    }
    cp_async_wait0();
    __syncthreads();

    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4;
    const int b_end = ((kh + 1) * NB_UP) / 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    if (t < T * HC * UP8_COLS) {
        const int tk = t >> 5;
        const int sc = (t >> 3) & 3;
        const int dd = t & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        g_out[tk][sc][dd] = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
    }
    __syncthreads();

    if (t < T * UP8_COLS) {
        const int k = t >> 3;
        const int col = t & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);   // S26 STRATA_QFUSE (4 blocks per 32-col group)
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// =================================================================================================
// Wave E2 Batch 2B (SLENDER_HC_Q8_UP_FAST=auto|0|1|2; legacy STRATA_HC_Q8_FAST also accepted):
// 0-ULP bit-exact fast INT8 TC Q8_0 HC mid/up path matching gr_up_q8_tc_kernel:
//   - gr_mid_q8_tc_q4_fast_kernel<N, LR, T>: pdl_trigger() at entry so gr_up's CTAs launch early
//     and hide gr_mid behind cp.async.cg weight DMA.
//   - gr_up_q8_tc_q4_fast_kernel<N, LR, T, FROM_MID, CLUSTER_Q8>: cp.async.cg weight prefetch
//     BEFORE pdl_wait(), 32-bit aligned SMEM + __funnelshift_r INT8 TC MMA (zero funnelshift on
//     odd blocks), warp-shuffle 4-stream reduction (eliminates g_out SMEM & 1 barrier), and
//     optional 4-CTA DSM cluster Q8_1 epilogue on sm_90+ (mode 1; mode 2 skips cluster on sm_80..89).
//   - 0-ULP bitwise identical to gr_up_q8_tc_kernel across N=2048/LR=256 and N=2560/LR=320.
// =================================================================================================
#if !defined(__HIPCC__)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void gr_cl_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void gr_cl_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ unsigned gr_cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename U>
__device__ __forceinline__ U* gr_cl_map(U* p, unsigned rank) {
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<U*>(o);
}
#endif

template <int N, int LR, int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_fast_kernel(GrMulti m, const float* part, float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    pdl_trigger();
    pdl_wait();
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    for (int b = warp; b < NB_UP; b += WARPS) {
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if (m.a[0].inject_out != nullptr && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int N, int LR, int T, bool FROM_MID, bool CLUSTER_Q8>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_q4_fast_kernel(GrMulti m, const float* part, const float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC;
    constexpr int NB_UP = LR / 32;                       // 8 (LR=256) or 10 (LR=320)
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B; // 2176 or 2720 (% 16 == 0)
    constexpr int STREAM_U4 = STREAM_BYTES / 16;         // 136 or 170
    static_assert(STREAM_BYTES % 16 == 0 && (N % UP8_COLS) == 0 && (LR % 32) == 0, "gr_up_q8_tc_q4_fast geometry");
    union SwMix {
        uint4 w[HC][STREAM_U4];
        float mix[T][UP8_COLS];
    };
    __shared__ alignas(16) int8_t lo_q[T][LR];
    __shared__ float lo_d[T][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float p_acc[4][HC][T][UP8_COLS];
    __shared__ alignas(16) SwMix sw;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // 1. Issue async 16-byte weight DMA BEFORE pdl_wait() (hides gr_mid behind weight DMA!).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
#pragma unroll
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) {
            cp_async16(&sw.w[lc][u], src4 + u);
        }
        cp_async_commit();
    }

    if constexpr (FROM_MID) pdl_wait();

    // 2. Load mid_* (or compute for T<=2) in parallel with in-flight cp.async weight DMA.
    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(ss / (float) N + m.a[k].eps);
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && m.a[0].inject_out != nullptr &&
            (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    cp_async_wait0();
    __syncthreads();

    // 3. 32-bit aligned SMEM loads + __funnelshift_r (even blocks) / naturally aligned (odd blocks) INT8 TC MMA.
    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw.w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw.w[c1]) + (size_t) g * NB_UP * Q8B;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto mma_even_block = [&](int b) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * Q8B);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * Q8B);
        const float dw0 = q8_half(p0[0] & 0xffffu);
        const float dw1 = q8_half(p1[0] & 0xffffu);
        const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
        const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
        const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
        const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    };
    auto mma_odd_block = [&](int b) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * Q8B - 2);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * Q8B - 2);
        const float dw0 = q8_half(p0[0] >> 16);
        const float dw1 = q8_half(p1[0] >> 16);
        const uint32_t a0 = p0[1 + tig];
        const uint32_t a2 = p0[5 + tig];
        const uint32_t a1 = p1[1 + tig];
        const uint32_t a3 = p1[5 + tig];
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    };

    if constexpr (NB_UP == 8) {
        const int b0 = kh * 2;
        mma_even_block(b0);
        mma_odd_block(b0 + 1);
    } else {
        const int b_start = (kh * NB_UP) / 4;
        const int b_end = ((kh + 1) * NB_UP) / 4;
        for (int b = b_start; b < b_end; ++b) {
            if ((b & 1) == 0) mma_even_block(b);
            else mma_odd_block(b);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    // 4. Epilogue (sw.w is now dead -> sw.mix reuses bytes 0..255 with 0 extra SMEM!)
    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float wn = a.w_norm[r_idx];
        const float g0 = (rv * wn * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            const float mv = sum / (float) HC;
            a.mixed[d0 + dd] = mv;
            if constexpr (CLUSTER_Q8) sw.mix[tk][dd] = mv;
        }
    }

    // 5. Q8_1 epilogue: 4-CTA DSM cluster (zero __threadfence, zero atomics, zero DRAM readback).
    if constexpr (CLUSTER_Q8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        gr_cl_arrive();
        gr_cl_wait();
        const unsigned rank = gr_cl_rank();
        float xi = 0.0f;
        if (rank == 0u && warp < T) {
            const unsigned sr = (unsigned) (lane >> 3);
            const int dd = lane & 7;
            const float* pm = (sr == 0u) ? &sw.mix[warp][0] : gr_cl_map(&sw.mix[warp][0], sr);
            xi = pm[dd];
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == 0u && warp < T) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + (d0 / 32);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
#else
        __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
    } else {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int N, int LR, int T, bool FROM_MID>
static bool gr_up_q4_cluster_ok() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    constexpr int UP8_BLOCKS = N / UP8_COLS;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_relaxed);
    if (cur == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(THREADS, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<N, LR, T, FROM_MID, true>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_q8_tc_q4_fast_kernel<N, LR, T, FROM_MID, true>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_relaxed);
    }
    return cur > 0;
#else
    return false;
#endif
}

template <int N, int LR, int T, bool FROM_MID>
static void launch_gr_up_q4_fast(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st,
                                 bool use_cluster) {
    constexpr int UP8_BLOCKS = N / UP8_COLS;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        gr_up_q4_cluster_ok<N, LR, T, FROM_MID>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (FROM_MID) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_q8_tc_q4_fast_kernel<N, LR, T, FROM_MID, true>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(THREADS, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        (void) cudaLaunchKernelEx(&cfg, gr_up_q8_tc_q4_fast_kernel<N, LR, T, FROM_MID, true>, m, part, ssg);
        return;
    }
#else
    (void) use_cluster;
#endif
    if constexpr (FROM_MID) {
        launch_pdl(gr_up_q8_tc_q4_fast_kernel<N, LR, T, FROM_MID, false>, dim3(UP8_BLOCKS), dim3(THREADS), 0, st, m,
                   part, ssg);
    } else {
        gr_up_q8_tc_q4_fast_kernel<N, LR, T, FROM_MID, false><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
    }
}

static int hc_q8_up_fast_mode() {
    const char* v = slender::env_get("HC_Q8_UP_FAST");
    if (v == nullptr || v[0] == '\0') v = slender::env_get("HC_Q8_FAST");
    if (v != nullptr && v[0] != '\0') return std::atoi(v);
    static std::atomic<int> per_dev[64]{};   // 0 = unknown, 1 = sm_90+ (DSM cluster), 2 = sm_80..89 (no cluster), -1 = off
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    int cur = per_dev[dev].load(std::memory_order_relaxed);
    if (cur == 0) {
        int ma = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        const int eff = ok ? strata::cc_major_of(ma) : 0;
        cur = eff >= 9 ? 1 : (eff >= 8 ? 2 : -1);
        per_dev[dev].store(cur, std::memory_order_relaxed);
    }
    return cur > 0 ? cur : 0;
}
#endif

static bool hc_q8_sm80_fast() {
#if defined(__HIPCC__)
    return false;
#else
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int ma = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && ma >= 8;
        if (!good) (void) cudaGetLastError();
        ok[dev] = good ? 1 : -1;
    }
    return ok[dev] > 0;
#endif
}

static int hc_q8_tc_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_TC");
        if (v == nullptr || v[0] == '\0') return 0;
        return std::atoi(v);
    }();
    if (env <= 0 || !hc_q8_sm80_fast()) return 0;
    return env;
#endif
}

#if !defined(__HIPCC__)
// P07 hc_v3 (SLENDER_HC_V2=1 default on sm_80+ CUDA for N=2048, HC=4, LR=256, T=1..8):
// Upgrades hc_v2's 1-kernel 64-CTA double-buffered cp.async pipeline with:
//   - 128-bit LDGSTS.E.BYPASS.128 + L2::evict_first cache hint (cp_async16_evict) on all w_down/w_up DMAs
//     so 4.46 MB of single-use HC weights never thrash L2 (keeps R, w_norm, part, and GDN state pinned in L2).
//   - Cycle-0 cp.async.cg.L2::evict_first preload of rows 0..3 BEFORE pdl_wait() + pdl_trigger() on all 80 HC reads.
//   - Aligned 32-bit ld.shared.u32 on odd Q8_0 blocks (halves SMEM weight load instructions on 50% of blocks).
//   - Counter-free, fence-free 32-col Up block == 1 complete q8_1 block (100% 0-ULP bit-exact with hc_v2).
namespace hc_v2 {
constexpr int N = 2048;
constexpr int LR = 256;
constexpr int D = N * HC;                           // 8192
constexpr int PR = LR + HC;                         // 260
constexpr int SL = 512;                             // N / 4 = 512 columns per slice (matches Q8_KC)
constexpr int NS = D / SL;                          // 16 slices (matches Q8_NKC)
constexpr int SPS = N / SL;                         // 4 slices per stream (matches Q8_CPS)
constexpr int SPB = SL / 128;                       // 4 steps of 4 Q8_0 blocks (matches Q8_SPB)
constexpr int RG = HC;                              // 4 row groups
constexpr int RPG = LR / RG;                        // 64 rows per group
constexpr int DT = 256;                             // 8 warps per block
constexpr int WARPS_V2 = DT / 32;                   // 8
constexpr int RPW = RPG / WARPS_V2;                 // 8 rows per warp (4 pairs of 2)
constexpr int BLOCKS = NS * RG;                     // 64 virtual blocks
constexpr int UPC = N / BLOCKS;                     // 32 columns per up block (== 1 q8_1 block)
constexpr int NB_DN = SL / 32;                      // 16 Q8_0 blocks per down slice
constexpr int DN_ROW_BYTES = NB_DN * Q8B;           // 544 B (% 16 == 0)
constexpr int DN_ROW_STRIDE = (D / 32) * Q8B;       // 8704 B (% 16 == 0)
constexpr int DN_ROW_U4 = DN_ROW_BYTES / 16;        // 34
constexpr int NB_UP = LR / 32;                      // 8 Q8_0 blocks per up row
constexpr int UP_ROW_BYTES = NB_UP * Q8B;           // 272 B (% 16 == 0)
constexpr int UP_STREAM_BYTES = UPC * UP_ROW_BYTES; // 8704 B (% 16 == 0)
constexpr int UP_STREAM_U4 = UP_STREAM_BYTES / 16;  // 544
constexpr int USTEPS = LR / 128;                    // 2
constexpr int N4 = SL / 4;                          // 128
constexpr int STAGE_W = N4 / 32;                    // 4

static_assert(NS * SL == D && RG * RPG == LR && BLOCKS * UPC == N && UPC == 32 &&
                  DN_ROW_BYTES % 16 == 0 && DN_ROW_STRIDE % 16 == 0 && DN_ROW_U4 > 32 && DN_ROW_U4 <= 64 &&
                  UP_ROW_BYTES % 16 == 0 && UP_STREAM_BYTES % 16 == 0 && UP_STREAM_U4 == 2 * DT + 32 &&
                  RPW == 8 && (RPW % 2) == 0 && N4 == 128 && STAGE_W == 4 && LR == DT,
              "hc_v3 geometry");

__device__ unsigned g_bar = 0u;
__device__ unsigned g_err = 0u;

__host__ __device__ constexpr unsigned bar_mod(unsigned g) { return (0xffffffffu / g) * g; }

__device__ __forceinline__ void grid_sync(unsigned g) {
    __syncthreads();
    if (threadIdx.x == DT - 1) {
        __threadfence();
        const unsigned mod = bar_mod(g);
        const unsigned old = atomicInc(&g_bar, mod - 1u);
        const unsigned base = old - (old % g);
        const long long t0 = clock64();
        int spin = 0;
        for (;;) {
            const unsigned cur = *reinterpret_cast<const volatile unsigned*>(&g_bar);
            if ((cur >= base ? cur - base : cur + (mod - base)) >= g) break;
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(&g_err, 1u);
                break;
            }
            if (++spin > 64) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
            }
        }
        __threadfence();
    }
    __syncthreads();
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void cp_async16_evict(void* smem, const void* gmem, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 ::"r"(sa), "l"(gmem), "l"(policy) : "memory");
#else
    (void) policy;
    cp_async16(smem, gmem);
#endif
}

__device__ __forceinline__ uint32_t q8_smem_ld32(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// Fast 0-ULP Q8_0 4-byte weight load from 16-byte-aligned SMEM row: odd blocks have qs at 4-byte-aligned offsets!
__device__ __forceinline__ uint32_t q8_smem_ld_qs(const uint8_t* blk, int off, int bl) {
    if (bl & 1) return q8_smem_ld32(blk + 2 + off);
    return q8_smem_ld16(blk + 2 + off) | (q8_smem_ld16(blk + 4 + off) << 16);
}

template <int T> struct DownSmem {
    uint4 s_w[2][2][WARPS_V2][DN_ROW_U4];  // 17,408 B: 2 ping-pong pair slots x 2 rows x 8 warps x 34 uint4
    float xs[T][SL];                        // T * 2,048 B: FP32 unscaled R' * w_norm
    float red[STAGE_W][T];                  // 16 * T B: exact ssg reduction scratch
};

template <int T> struct UpSmem {
    uint4 s_w[2][UP_STREAM_U4];             // 17,408 B: 2 ping-pong stream slots x 32 rows x 17 uint4
    float lo[T][LR];                        // T * 1,024 B: FP32 silu(lo)
    float rs[T][HC];                        // T * 16 B: per-stream rsqrt
    float gs[T][HC][UPC];                   // T * 512 B: gated stream terms
};

template <int T> union Smem {
    DownSmem<T> dn;
    UpSmem<T> up;
};

template <int T, bool WALK>
__global__ void __launch_bounds__(DT, 2)
gr_hc_q8_v3_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr bool ONE = (T <= 2);
    constexpr int P = pow2_ceil(T);
    __shared__ __align__(16) Smem<T> smem;
    auto& dn = smem.dn;
    auto& up = smem.up;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = (lane == tsum_lane<P>(tk)) && (tk < T);
    const unsigned grid = WALK ? gridDim.x : (unsigned) BLOCKS;
    const bool have_inj = (m.a[0].inject_out != nullptr) &&
                          (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
    const uint64_t l2_ef = l2_evict_first_policy();

    // ======================== Phase 1: Down (16 slices x 4 row groups = 64 virtual blocks) ========================
    int vb = (int) blockIdx.x;
    do {
        if constexpr (WALK) {
            if (vb != (int) blockIdx.x) __syncthreads();
        }
        const int s = vb / RG;
        const int grp = vb - s * RG;
        const int c = s / SPS;
        const int row0 = (grp * WARPS_V2 + warp) * RPW;

        auto preload_dn_row = [&](int r_local, int slot, int pair_idx) {
            const uint8_t* row_ptr =
                m.a[0].q8_down + (size_t) (row0 + r_local) * DN_ROW_STRIDE + (size_t) s * DN_ROW_BYTES;
            const uint4* src4 = reinterpret_cast<const uint4*>(row_ptr);
            cp_async16_evict(&dn.s_w[slot][pair_idx][warp][lane], src4 + lane, l2_ef);
            if (lane < DN_ROW_U4 - 32) {
                cp_async16_evict(&dn.s_w[slot][pair_idx][warp][32 + lane], src4 + 32 + lane, l2_ef);
            }
        };
        auto preload_dn_pair = [&](int r_base, int slot) {
            preload_dn_row(r_base, slot, 0);
            preload_dn_row(r_base + 1, slot, 1);
            cp_async_commit();
        };

        // 1a. Cycle-0 L2::evict_first 128-bit async preload of rows 0..3.
        preload_dn_pair(0, 0);
        preload_dn_pair(2, 1);

        // 1b. Hoisted-w_norm PFS staging (exact 0-ULP ssg reduction order matching gr_down_q8_v2).
        if (t < N4) {
            float gw_lane = 0.0f;
            if (lane < T && m.a[lane].apply) {
                gw_lane = 2.0f * sigmoidf_(m.a[lane].inj_prev[c] / (float) HC);
            }
            float ssp[P];
#pragma unroll
            for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
            const int col = s * SL + 4 * t;
            const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
            constexpr int B = (T <= 2) ? T : 2;
#pragma unroll
            for (int k0 = 0; k0 < T; k0 += B) {
                float4 rr[B], bb[B];
                float gwk[B];
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                        gwk[j] = __shfl_sync(0xffffffffu, gw_lane, k);
                        if (a.apply) bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                    }
                }
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.a[k].apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        if (grp == 0) ssp[k] += q8_ss4(r);
                        *reinterpret_cast<float4*>(&dn.xs[k][4 * t]) =
                            make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
            if (grp == 0) {
                const float v = tsum<P>(ssp, lane);
                if (owner) dn.red[warp][tk] = v;
            }
        }
        __syncthreads();
        if (grp == 0 && t < T) {
            float ss = 0.0f;
#pragma unroll
            for (int w = 0; w < STAGE_W; ++w) ss += dn.red[w][t];
            ssg[t * NS + s] = ss;
        }

        // 1c. Paired-row Q8_0 FP32 down projection (2-stage L2::evict_first cp.async pipeline + 32-bit odd-block LDS).
        {
#pragma unroll 1
            for (int p = 0; p < RPW / 2; ++p) {
                const int cur = p & 1;
                if (p + 1 < RPW / 2) cp_async_wait1();
                else cp_async_wait0();
                __syncwarp();
                const uint8_t* wptr0 = reinterpret_cast<const uint8_t*>(dn.s_w[cur][0][warp]);
                const uint8_t* wptr1 = reinterpret_cast<const uint8_t*>(dn.s_w[cur][1][warp]);
                float acc0[P], acc1[P];
#pragma unroll
                for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
                for (int st = 0; st < SPB; ++st) {
                    const int v = 32 * (4 * st + bl) + 4 * sub;
                    const uint8_t* blk0 = wptr0 + (4 * st + bl) * Q8B;
                    const uint8_t* blk1 = wptr1 + (4 * st + bl) * Q8B;
                    const uint32_t q0 = q8_smem_ld_qs(blk0, 4 * sub, bl);
                    const float4 w0 = q8_four_fast(q0, q8_half(q8_smem_ld16(blk0)));
                    const uint32_t q1 = q8_smem_ld_qs(blk1, 4 * sub, bl);
                    const float4 w1 = q8_four_fast(q1, q8_half(q8_smem_ld16(blk1)));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                        acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                        acc1[k] = fmaf(w1.x, x.x, acc1[k]); acc1[k] = fmaf(w1.y, x.y, acc1[k]);
                        acc1[k] = fmaf(w1.z, x.z, acc1[k]); acc1[k] = fmaf(w1.w, x.w, acc1[k]);
                    }
                }
                __syncwarp();
                if (p + 2 < RPW / 2) {
                    preload_dn_pair(2 * (p + 2), cur);
                }
                const float v0 = tsum<P>(acc0, lane);
                const float v1 = tsum<P>(acc1, lane);
                if (owner) {
                    part[((size_t) tk * NS + s) * PR + row0 + 2 * p] = v0;
                    part[((size_t) tk * NS + s) * PR + row0 + 2 * p + 1] = v1;
                }
            }
        }

        // 1d. Inject row grp of slice s on warp 0 (exact 0-ULP order).
        if (have_inj && warp == 0) {
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
            if (m.a[0].q8_inject == nullptr) {
                const uint16_t* wr = m.a[0].w_inject + (size_t) grp * D + (size_t) s * SL;
#pragma unroll
                for (int st = 0; st < SPB; ++st) {
                    const int v = 32 * (4 * st + bl) + 4 * sub;
                    const uint2 b = __ldg(reinterpret_cast<const uint2*>(wr + v));
                    const float4 w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                                 __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                        acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                    }
                }
            } else {
                const uint8_t* wr = m.a[0].q8_inject + (size_t) grp * DN_ROW_STRIDE + (size_t) s * DN_ROW_BYTES;
#pragma unroll
                for (int st = 0; st < SPB; ++st) {
                    const int v = 32 * (4 * st + bl) + 4 * sub;
                    const uint8_t* blk = wr + (4 * st + bl) * Q8B;
                    const uint32_t q32 = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                    const float4 w = q8_four_fast(q32, q8_half(q8_ld16(blk)));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                        acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                    }
                }
            }
            const float v = tsum<P>(acc, lane);
            if (owner) part[((size_t) tk * NS + s) * PR + LR + grp] = v;
        }
    } while (WALK && (vb += (int) grid) < BLOCKS);

    grid_sync(grid);

    auto preload_up_stream = [&](int d0_arg, int sc, int slot) {
        const uint4* src4 = reinterpret_cast<const uint4*>(
            m.a[0].q8_up + (size_t) (sc * N + d0_arg) * UP_ROW_BYTES);
        cp_async16_evict(&up.s_w[slot][t], src4 + t, l2_ef);
        cp_async16_evict(&up.s_w[slot][DT + t], src4 + DT + t, l2_ef);
        if (t < UP_STREAM_U4 - 2 * DT) {
            cp_async16_evict(&up.s_w[slot][2 * DT + t], src4 + 2 * DT + t, l2_ef);
        }
        cp_async_commit();
    };

    // ======================== Phase 2: Reduce (rs, lo, inject_out) ========================
    if (t < T * HC) {
        const int k = t / HC, sc = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < SPS; ++j) ss += __ldcg(ssg + k * NS + sc * SPS + j);
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        up.rs[k][sc] = r;
        if (blockIdx.x == 0) m.a[k].rs[sc] = r;
    }

    if constexpr (ONE) {
        // Overlap stream 0 & 1 L2::evict_first up-weight DMA for vb = blockIdx.x with L2 part -> lo reduction.
        preload_up_stream((int) blockIdx.x * UPC, 0, 0);
        preload_up_stream((int) blockIdx.x * UPC, 1, 1);
        __syncthreads();
        for (int i = t; i < T * PR; i += DT) {
            const int k = i / PR, r = i - k * PR;
            if (r >= LR && (blockIdx.x != 0 || !have_inj || m.a[k].inject_out == nullptr)) continue;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS; ++j)
                    p += __ldcg(part + ((size_t) k * NS + sc * SPS + j) * PR + r);
                sum = fmaf(up.rs[k][sc], p, sum);
            }
            if (r < LR) {
                const float x = sum / (float) HC;
                const float lv = x / (1.0f + __expf(-x));
                up.lo[k][r] = lv;
                if (blockIdx.x == 0) m.a[k].lo[r] = lv;
            } else {
                m.a[k].inject_out[r - LR] = sum;
            }
        }
    } else {
        __syncthreads();
        constexpr int TOTAL_CHUNKS = (T * PR + 31) / 32;
        if (warp == 0) {
            for (int ch = (int) blockIdx.x; ch < TOTAL_CHUNKS; ch += (int) grid) {
                const int idx = ch * 32 + lane;
                if (idx < T * PR) {
                    const int k = idx / PR, r = idx - k * PR;
                    if (r < LR || (have_inj && m.a[k].inject_out != nullptr)) {
                        float sum = 0.0f;
#pragma unroll
                        for (int sc = 0; sc < HC; ++sc) {
                            float p = 0.0f;
#pragma unroll
                            for (int j = 0; j < SPS; ++j)
                                p += __ldcg(part + ((size_t) k * NS + sc * SPS + j) * PR + r);
                            sum = fmaf(up.rs[k][sc], p, sum);
                        }
                        if (r < LR) {
                            const float x = sum / (float) HC;
                            m.a[k].lo[r] = x / (1.0f + __expf(-x));
                        } else {
                            m.a[k].inject_out[r - LR] = sum;
                        }
                    }
                }
            }
        }
        grid_sync(grid);
        preload_up_stream((int) blockIdx.x * UPC, 0, 0);
        preload_up_stream((int) blockIdx.x * UPC, 1, 1);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            up.lo[k][t] = __ldcg(m.a[k].lo + t);
        }
    }

    // ======================== Phase 3: Up + Epilogue + Fused Q8_1 (64 virtual blocks x 32 cols) ========================
    vb = (int) blockIdx.x;
    do {
        const int d0 = vb * UPC;
        if constexpr (WALK) {
            if (vb != (int) blockIdx.x) {
                __syncthreads();
                preload_up_stream(d0, 0, 0);
                preload_up_stream(d0, 1, 1);
            }
        }
        {
#pragma unroll 1
            for (int c = 0; c < HC; ++c) {
                const int cur = c & 1;
                if (c + 1 < HC) cp_async_wait1();
                else cp_async_wait0();
                __syncthreads();

                const uint8_t* base_s = reinterpret_cast<const uint8_t*>(up.s_w[cur]);
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int dd0 = 4 * warp + 2 * pair;
                    const int dd1 = dd0 + 1;
                    const uint8_t* row0 = base_s + (size_t) dd0 * UP_ROW_BYTES;
                    const uint8_t* row1 = base_s + (size_t) dd1 * UP_ROW_BYTES;
                    float acc0[P], acc1[P];
#pragma unroll
                    for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
                    for (int st = 0; st < USTEPS; ++st) {
                        const int v = 4 * lane + 128 * st;
                        const int blk_idx = v >> 5;
                        const uint8_t* blk0 = row0 + blk_idx * Q8B;
                        const uint8_t* blk1 = row1 + blk_idx * Q8B;
                        const uint32_t q0 = q8_smem_ld_qs(blk0, v & 31, blk_idx);
                        const float4 w0 = q8_four_fast(q0, q8_half(q8_smem_ld16(blk0)));
                        const uint32_t q1 = q8_smem_ld_qs(blk1, v & 31, blk_idx);
                        const float4 w1 = q8_four_fast(q1, q8_half(q8_smem_ld16(blk1)));
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float4 x = *reinterpret_cast<const float4*>(&up.lo[k][v]);
                            acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                            acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                            acc1[k] = fmaf(w1.x, x.x, acc1[k]); acc1[k] = fmaf(w1.y, x.y, acc1[k]);
                            acc1[k] = fmaf(w1.z, x.z, acc1[k]); acc1[k] = fmaf(w1.w, x.w, acc1[k]);
                        }
                    }
                    if (pair == 1 && c + 2 < HC) {
                        __syncthreads();
                        preload_up_stream(d0, c + 2, cur);
                    }
                    const float mine0 = tsum<P>(acc0, lane);
                    const float mine1 = tsum<P>(acc1, lane);
                    if (owner) {
                        up.gs[tk][c][dd0] = sigmoidf_(mine0);
                        up.gs[tk][c][dd1] = sigmoidf_(mine1);
                    }
                }
            }
        }
        __syncthreads();

        // Coalesced 128B epilogue across dd = 0..31 with exact non-contracted mul/add rounding.
        for (int idx = t; idx < T * HC * UPC; idx += DT) {
            const int k = idx >> 7;
            const int sc = (idx >> 5) & 3;
            const int dd = idx & 31;
            const int r_idx = sc * N + d0 + dd;
            const FusedGrArgs& a = m.a[k];
            float rv = a.R[r_idx];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
                a.R_out[r_idx] = rv;
            }
            const float x = __fmul_rn(__fmul_rn(rv, __ldg(a.w_norm + r_idx)), up.rs[k][sc]);
            up.gs[k][sc][dd] = __fmul_rn(x, up.gs[k][sc][dd]);
        }
        __syncthreads();

        // Stream mean -> mixed + counter-free 0-ULP bit-exact fused q8_1 quantization (warp k owns all 32 cols).
        if (t < T * UPC) {
            const int k = warp;
            const int col = lane;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum = __fadd_rn(sum, up.gs[k][sc][col]);
            const float mv = sum / (float) HC;
            m.a[k].mixed[d0 + col] = mv;
            if (m.a[0].q8_mixed != nullptr) {
                float amax = fabsf(mv), qsum = mv;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(mv, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + vb;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, qsum);
            }
        }
    } while (WALK && (vb += (int) grid) < BLOCKS);
}

static int env_mode() {
    static const int mode = [] {
        const char* v = slender::env_get("HC_V2");
        if (v == nullptr) return 1;
        if (!slender::env_truthy(v)) return 0;
        return std::atoi(v) == 2 ? 2 : 1;
    }();
    return mode;
}

static bool env_on() {
    return env_mode() > 0;
}

template <typename ProbeFn>
static void probe_all(ProbeFn&& probe, int& min_full, int& min_walk) {
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<1, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<2, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<3, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<4, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<5, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<6, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<7, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<8, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<1, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<2, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<3, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<4, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<5, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<6, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<7, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8_v3_kernel<8, true>), min_walk);
}

static int grid_for_dev(int dev) {
    static std::mutex mu;
    static std::atomic<int> grid_per_dev[64]{};   // 0 = unknown, -1 = fallback, >0 = resident grid (16..64)
    if (dev < 0 || dev >= 64) return 0;
    int cached = grid_per_dev[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0 ? cached : 0;
    std::lock_guard<std::mutex> lk(mu);
    cached = grid_per_dev[dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached > 0 ? cached : 0;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void) cudaGetLastError();
        grid_per_dev[dev].store(-1, std::memory_order_release);
        return 0;
    }
    int min_full = 1024;
    int min_walk = 1024;
    auto probe = [&](const void* fn, int& acc_min) {
        (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        int b = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, fn, DT, 0) != cudaSuccess || b <= 0) {
            (void) cudaGetLastError();
            acc_min = 0;
        } else {
            acc_min = (std::min)(acc_min, b);
        }
    };
    probe_all(probe, min_full, min_walk);
    (void) cudaGetLastError();
    int g = 0;
    if (min_full > 0 && sms * min_full >= BLOCKS) {
        g = BLOCKS;
    } else if (min_walk > 0 && sms * min_walk >= 16) {
        g = (std::min)(sms * min_walk, BLOCKS - 1);
    }
    grid_per_dev[dev].store(g > 0 ? g : -1, std::memory_order_release);
    return g;
}

static bool can_run(int n_tok, int& grid_out) {
    (void) n_tok;
    grid_out = 0;
    if (!hc_q8_sm80_fast() || !env_on() || hc_q8_tc_mode() != 0) return false;
    // S05: Removed t1_tail_gpu() lockout that disabled single-launch persistent HC on 60-SM RTX 4070 Ti!
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    grid_out = grid_for_dev(dev);
    return grid_out > 0;
}

template <int T>
static void launch_t(const GrMulti& m, float* part, float* ssg, int grid, cudaStream_t st) {
    if (grid == BLOCKS) {
        gr_hc_q8_v3_kernel<T, false><<<BLOCKS, DT, 0, st>>>(m, part, ssg);
    } else {
        gr_hc_q8_v3_kernel<T, true><<<(unsigned) grid, DT, 0, st>>>(m, part, ssg);
    }
}

static void launch_multi(const GrMulti& m, float* scratch, int grid, cudaStream_t st,
                         unsigned long long* stamp_buf, int stamp_i0) {
    float* part = scratch;
    float* ssg = scratch + (size_t) m.T * NS * PR;
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    switch (m.T) {
        case 1: launch_t<1>(m, part, ssg, grid, st); break;
        case 2: launch_t<2>(m, part, ssg, grid, st); break;
        case 3: launch_t<3>(m, part, ssg, grid, st); break;
        case 4: launch_t<4>(m, part, ssg, grid, st); break;
        case 5: launch_t<5>(m, part, ssg, grid, st); break;
        case 6: launch_t<6>(m, part, ssg, grid, st); break;
        case 7: launch_t<7>(m, part, ssg, grid, st); break;
        default: launch_t<8>(m, part, ssg, grid, st); break;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
}
}  // namespace hc_v2

// =============================================================================================================
// S05 hc_v4: Universal sm_80+ Zero-Spill Strictly FP32-Exact Single-Launch Persistent SoA Q8S HC Read
//   - Direct 100%-coalesced L2::evict_first SoA Q8S loads with 2-stage register software prefetching:
//     eliminates 34.8 KiB s_w SMEM (2.08 KiB @ T=1, 16.6 KiB @ T=8), all cp.async SMEM traffic, all odd-block
//     unaligned LDS decode, and all 6 Up-loop __syncthreads()!
//   - Strictly FP32-exact activations in SMEM (NEVER quantizes HC activations to Q8: 100% 0-ULP bit-exact with hc_v3!).
//   - L2::evict_last cache policy on 32 KiB residual R and w_norm so R stays L2-pinned across all 81 HC reads.
//   - 100% coalesced 128B Phase-3 epilogue + fused warp-register Q8_1 quantization with ONLY 1 grid barrier (T<=2).
//   - High residency (>=2..4 CTAs/SM across T=1..8) keeps all 64 CTAs 1-wave resident on BOTH 36-SM 5060 Ti
//     and 60-SM 4070 Ti (fixing the 60-SM RTX 4070 Ti lockout completely!).
//   - Optional sm_90+ PDL weight prefetching before pdl_wait() + zero-spill STACK:0 LOCAL:0 across T=1..8.
// =============================================================================================================
namespace hc_v4 {
using s26ts::pow2_ceil;
using s26ts::tsum;
using s26ts::tsum_lane;
using s26ts::tsum_token;

constexpr int N = 2048;
constexpr int LR = 256;
constexpr int D = N * HC;         // 8192
constexpr int PR = LR + HC;       // 260
constexpr int SL = 512;           // 16 slices x 512 cols
constexpr int NS = D / SL;        // 16
constexpr int SPS = N / SL;       // 4 slices per stream
constexpr int GRP_PER_SLICE = 4;  // 4 row groups x 64 rows = 256
constexpr int BLOCKS = NS * GRP_PER_SLICE;  // 64 virtual blocks
constexpr int DT = 256;           // 8 warps per CTA
constexpr int STAGE_W = DT / 32;  // 8 warps
constexpr int RPW = (LR / GRP_PER_SLICE) / STAGE_W;  // 8 rows/warp
constexpr int UPC = N / BLOCKS;   // 32 cols/block = 1 full Q8_1 block

__device__ unsigned g_bar_v4 = 0u;
__device__ unsigned g_err_v4 = 0u;

__device__ __forceinline__ void grid_sync_v4(unsigned g) {
    __syncthreads();
    if (threadIdx.x == DT - 1) {
        __threadfence();
        const unsigned mod = hc_v2::bar_mod(g);
        const unsigned old = atomicInc(&g_bar_v4, mod - 1u);
        const unsigned base = old - (old % g);
        const long long t0 = clock64();
        int spin = 0;
        for (;;) {
            const unsigned cur = *reinterpret_cast<const volatile unsigned*>(&g_bar_v4);
            if ((cur >= base ? cur - base : cur + (mod - base)) >= g) break;
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(&g_err_v4, 1u);
                break;
            }
            if (++spin > 64) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
            }
        }
        __threadfence();
    }
    __syncthreads();
}

__device__ __forceinline__ uint64_t l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint32_t ld_u32_evict_first(const void* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

__device__ __forceinline__ uint16_t ld_u16_evict_first(const uint16_t* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}

__device__ __forceinline__ float4 ld_f4_evict_last(const float4* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 v;
    asm("ld.global.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return *p;
#endif
}

__device__ __forceinline__ float ld_f32_evict_last(const float* p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float v;
    asm("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return *p;
#endif
}

struct GrQ8SWeights {
    const int8_t* dn_q;
    const uint16_t* dn_d;
    const int8_t* up_q;
    const uint16_t* up_d;
    const int8_t* inj_q;      // non-null when q8_inject is SoA Q8S
    const uint16_t* inj_d;
};

template <int T> struct V4Smem {
    union {
        struct {
            float xs[T][SL];       // T * 2,048 B: strictly FP32-exact activations
            float red[STAGE_W][T]; // T * 32 B: per-warp ssg reduction
        } dn;
        struct {
            float lo[T][LR];       // T * 1,024 B: strictly FP32-exact silu(lo)
            float rs[T][HC];       // T * 16 B: per-stream rsqrt
            float gs[T][HC][UPC];  // T * 512 B: coalesced 32-col gate * x buffer
        } up;
    };
};

template <int T, bool WALK>
__global__ void __launch_bounds__(DT, 2)
gr_hc_q8s_v4_kernel(GrMulti m, GrQ8SWeights sw, float* part_, float* ssg_) {
    constexpr bool ONE = (T <= 2);
    constexpr bool PAIRED = (T <= 4);
    constexpr bool PREFETCH = (T <= 5);
    constexpr int P = pow2_ceil(T);
    __shared__ __align__(16) V4Smem<T> smem;
    auto& dn = smem.dn;
    auto& up = smem.up;

    float* STRATA_PDL_RESTRICT part = part_;
    float* STRATA_PDL_RESTRICT ssg = ssg_;

    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int bl = lane >> 3;        // 0..3
    const int tk = tsum_token<P>(lane);
    const bool owner = (lane == tsum_lane<P>(tk)) && (tk < T);
    const unsigned grid = gridDim.x;
    const bool have_inj = (m.a[0].inject_out != nullptr) &&
                          (sw.inj_q != nullptr || m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
    const uint64_t l2_ef = hc_v2::l2_evict_first_policy();
    const uint64_t l2_el = l2_evict_last_policy();
    bool pdl_waited = false;

    auto load_dn_row = [&](int s, int row, uint32_t (&q)[4], uint16_t (&d)[4]) {
        const int8_t* qp = sw.dn_q + (size_t) row * D + (size_t) s * SL + 4 * lane;
        const uint16_t* dp = sw.dn_d + (size_t) row * (D / 32) + s * 16 + bl;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            q[st] = ld_u32_evict_first(qp + 128 * st, l2_ef);
            d[st] = ld_u16_evict_first(dp + 4 * st, l2_ef);
        }
    };

    auto load_up_row = [&](int sc, int col, uint32_t (&q)[2], uint16_t (&d)[2]) {
        const int up_row = sc * N + col;
        const int8_t* qp = sw.up_q + (size_t) up_row * LR + 4 * lane;
        const uint16_t* dp = sw.up_d + (size_t) up_row * (LR / 32) + bl;
        q[0] = ld_u32_evict_first(qp, l2_ef);
        d[0] = ld_u16_evict_first(dp, l2_ef);
        q[1] = ld_u32_evict_first(qp + 128, l2_ef);
        d[1] = ld_u16_evict_first(dp + 4, l2_ef);
    };

    // ======================== Phase 1: Down (64 virtual blocks = 16 slices x 4 row groups) ========================
    int vb = (int) blockIdx.x;
    do {
        const int s = vb >> 2;
        const int grp = vb & 3;
        const int c = s >> 2;
        const int row0 = grp * (LR / GRP_PER_SLICE) + warp * RPW;

        if constexpr (WALK) {
            if (vb != (int) blockIdx.x) __syncthreads();
        }

        // 1a. Prefetch first Down weight row(s) BEFORE pdl_wait() & BEFORE R/w_norm SMEM staging!
        uint32_t cur_q0[4], cur_q1[4];
        uint16_t cur_d0[4], cur_d1[4];
        if constexpr (PREFETCH) {
            load_dn_row(s, row0, cur_q0, cur_d0);
            if constexpr (PAIRED) {
                load_dn_row(s, row0 + 1, cur_q1, cur_d1);
            }
        }
        if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

        // 1b. Stage strictly FP32-exact activations into dn.xs[k][0..511] (L2::evict_last on R & w_norm) + ssg.
        if (t < SL / 4) {
            float gw_lane = 0.0f;
            if (lane < T && m.a[lane].apply) {
                gw_lane = 2.0f * sigmoidf_(m.a[lane].inj_prev[c] / (float) HC);
            }
            float ssp[P];
#pragma unroll
            for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
            const int col = s * SL + 4 * t;
            const float4 g = ld_f4_evict_last(reinterpret_cast<const float4*>(m.a[0].w_norm + col), l2_el);
            constexpr int B = (T <= 2) ? T : 2;
#pragma unroll
            for (int k0 = 0; k0 < T; k0 += B) {
                float4 rr[B], bb[B];
                float gwk[B];
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        rr[j] = ld_f4_evict_last(reinterpret_cast<const float4*>(a.R + col), l2_el);
                        gwk[j] = __shfl_sync(0xffffffffu, gw_lane, k);
                        if (a.apply) bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                    }
                }
#pragma unroll
                for (int j = 0; j < B; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.a[k].apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        if (grp == 0) ssp[k] += q8_ss4(r);
                        *reinterpret_cast<float4*>(&dn.xs[k][4 * t]) =
                            make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
            if (grp == 0) {
                const float v = tsum<P>(ssp, lane);
                if (owner) dn.red[warp][tk] = v;
            }
        } else if (grp == 0 && owner) {
            dn.red[warp][tk] = 0.0f;
        }
        __syncthreads();
        if (grp == 0 && t < T) {
            float ss = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) ss += dn.red[w][t];
            ssg[t * NS + s] = ss;
        }

        // 1c. 2-stage register-pipelined SoA Q8S FP32 down projection (0 s_w SMEM, 0-ULP bit-exact with hc_v3!).
        if constexpr (PAIRED) {
#pragma unroll 1
            for (int p = 0; p < RPW / 2; ++p) {
                uint32_t nxt_q0[4], nxt_q1[4];
                uint16_t nxt_d0[4], nxt_d1[4];
                if (p + 1 < RPW / 2) {
                    load_dn_row(s, row0 + 2 * (p + 1), nxt_q0, nxt_d0);
                    load_dn_row(s, row0 + 2 * (p + 1) + 1, nxt_q1, nxt_d1);
                }
                float acc0[P], acc1[P];
#pragma unroll
                for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const int v = 128 * st + 4 * lane;
                    const float4 w0 = q8_four_fast(cur_q0[st], q8_half(cur_d0[st]));
                    const float4 w1 = q8_four_fast(cur_q1[st], q8_half(cur_d1[st]));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                        acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                        acc1[k] = fmaf(w1.x, x.x, acc1[k]); acc1[k] = fmaf(w1.y, x.y, acc1[k]);
                        acc1[k] = fmaf(w1.z, x.z, acc1[k]); acc1[k] = fmaf(w1.w, x.w, acc1[k]);
                    }
                }
                const float v0 = tsum<P>(acc0, lane);
                const float v1 = tsum<P>(acc1, lane);
                if (owner) {
                    part[((size_t) tk * NS + s) * PR + row0 + 2 * p] = v0;
                    part[((size_t) tk * NS + s) * PR + row0 + 2 * p + 1] = v1;
                }
                if (p + 1 < RPW / 2) {
#pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        cur_q0[st] = nxt_q0[st]; cur_d0[st] = nxt_d0[st];
                        cur_q1[st] = nxt_q1[st]; cur_d1[st] = nxt_d1[st];
                    }
                }
            }
        } else if constexpr (PREFETCH) {
            (void) cur_q1; (void) cur_d1;
#pragma unroll 1
            for (int r = 0; r < RPW; ++r) {
                uint32_t nxt_q0[4];
                uint16_t nxt_d0[4];
                if (r + 1 < RPW) {
                    load_dn_row(s, row0 + r + 1, nxt_q0, nxt_d0);
                }
                float acc0[P];
#pragma unroll
                for (int k = 0; k < P; ++k) acc0[k] = 0.0f;
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const int v = 128 * st + 4 * lane;
                    const float4 w0 = q8_four_fast(cur_q0[st], q8_half(cur_d0[st]));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                        acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                    }
                }
                const float v0 = tsum<P>(acc0, lane);
                if (owner) part[((size_t) tk * NS + s) * PR + row0 + r] = v0;
                if (r + 1 < RPW) {
#pragma unroll
                    for (int st = 0; st < 4; ++st) { cur_q0[st] = nxt_q0[st]; cur_d0[st] = nxt_d0[st]; }
                }
            }
        } else {
            // T = 6..8: reuse across 6..8 tokens hides load latency; inline load keeps REG <= 128 and STACK:0!
            (void) cur_q0; (void) cur_d0; (void) cur_q1; (void) cur_d1;
#pragma unroll 1
            for (int r = 0; r < RPW; ++r) {
                const int row = row0 + r;
                const int8_t* qp = sw.dn_q + (size_t) row * D + (size_t) s * SL + 4 * lane;
                const uint16_t* dp = sw.dn_d + (size_t) row * (D / 32) + s * 16 + bl;
                float acc0[P];
#pragma unroll
                for (int k = 0; k < P; ++k) acc0[k] = 0.0f;
#pragma unroll 1
                for (int st = 0; st < 4; ++st) {
                    const int v = 128 * st + 4 * lane;
                    const uint32_t q32 = ld_u32_evict_first(qp + 128 * st, l2_ef);
                    const float4 w0 = q8_four_fast(q32, q8_half(ld_u16_evict_first(dp + 4 * st, l2_ef)));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                        acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                    }
                }
                const float v0 = tsum<P>(acc0, lane);
                if (owner) part[((size_t) tk * NS + s) * PR + row] = v0;
            }
        }

        // 1d. Inject row grp of slice s on warp 0 (exact 0-ULP order with hc_v3!).
        if (have_inj && warp == 0) {
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
            if (sw.inj_q != nullptr) {
                const int8_t* qp = sw.inj_q + (size_t) grp * D + (size_t) s * SL + 4 * lane;
                const uint16_t* dp = sw.inj_d + (size_t) grp * (D / 32) + s * 16 + bl;
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const int v = 128 * st + 4 * lane;
                    const uint32_t q32 = ld_u32_evict_first(qp + 128 * st, l2_ef);
                    const float4 w = q8_four_fast(q32, q8_half(ld_u16_evict_first(dp + 4 * st, l2_ef)));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                        acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                    }
                }
            } else if (m.a[0].q8_inject == nullptr) {
                const uint16_t* wr = m.a[0].w_inject + (size_t) grp * D + (size_t) s * SL;
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const int v = 128 * st + 4 * lane;
                    const uint2 b = __ldg(reinterpret_cast<const uint2*>(wr + v));
                    const float4 w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                                 __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                        acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                    }
                }
            } else {
                const uint8_t* wr = m.a[0].q8_inject + (size_t) grp * hc_v2::DN_ROW_STRIDE + (size_t) s * hc_v2::DN_ROW_BYTES;
                const int sub = lane & 7;
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const int v = 128 * st + 4 * lane;
                    const uint8_t* blk = wr + (4 * st + bl) * Q8B;
                    const uint32_t q32 = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                    const float4 w = q8_four_fast(q32, q8_half(q8_ld16(blk)));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&dn.xs[k][v]);
                        acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                        acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                    }
                }
            }
            const float v = tsum<P>(acc, lane);
            if (owner) part[((size_t) tk * NS + s) * PR + LR + grp] = v;
        }
    } while (WALK && (vb += (int) grid) < BLOCKS);

    grid_sync_v4(grid);

    // ======================== Phase 2: Reduce (ssg -> rs, part -> lo & inject_out) ========================
    if (t < T * HC) {
        const int k = t / HC, sc = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < SPS; ++j) ss += __ldcg(ssg + k * NS + sc * SPS + j);
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        up.rs[k][sc] = r;
        if (blockIdx.x == 0) m.a[k].rs[sc] = r;
    }

    // Overlap first Up weight pair/row prefetch with Phase 2 reduction!
    uint32_t up_q0[2], up_q1[2];
    uint16_t up_d0[2], up_d1[2];
    const int d0_init = (int) blockIdx.x * UPC;

    if constexpr (ONE) {
        load_up_row(0, d0_init + 4 * warp, up_q0, up_d0);
        if constexpr (PAIRED) load_up_row(0, d0_init + 4 * warp + 1, up_q1, up_d1);
        __syncthreads();
        for (int i = t; i < T * PR; i += DT) {
            const int k = i / PR, r = i - k * PR;
            if (r >= LR && (blockIdx.x != 0 || !have_inj || m.a[k].inject_out == nullptr)) continue;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS; ++j)
                    p += __ldcg(part + ((size_t) k * NS + sc * SPS + j) * PR + r);
                sum = fmaf(up.rs[k][sc], p, sum);
            }
            if (r < LR) {
                const float x = sum / (float) HC;
                const float lv = x / (1.0f + __expf(-x));
                up.lo[k][r] = lv;
                if (blockIdx.x == 0) m.a[k].lo[r] = lv;
            } else {
                m.a[k].inject_out[r - LR] = sum;
            }
        }
        __syncthreads();
    } else {
        __syncthreads();
        constexpr int TOTAL_CHUNKS = (T * PR + 31) / 32;
        if (warp == 0) {
            for (int ch = (int) blockIdx.x; ch < TOTAL_CHUNKS; ch += (int) grid) {
                const int idx = ch * 32 + lane;
                if (idx < T * PR) {
                    const int k = idx / PR, r = idx - k * PR;
                    if (r < LR || (have_inj && m.a[k].inject_out != nullptr)) {
                        float sum = 0.0f;
#pragma unroll
                        for (int sc = 0; sc < HC; ++sc) {
                            float p = 0.0f;
#pragma unroll
                            for (int j = 0; j < SPS; ++j)
                                p += __ldcg(part + ((size_t) k * NS + sc * SPS + j) * PR + r);
                            sum = fmaf(up.rs[k][sc], p, sum);
                        }
                        if (r < LR) {
                            const float x = sum / (float) HC;
                            m.a[k].lo[r] = x / (1.0f + __expf(-x));
                        } else {
                            m.a[k].inject_out[r - LR] = sum;
                        }
                    }
                }
            }
        }
        grid_sync_v4(grid);
        if constexpr (PREFETCH) {
            load_up_row(0, d0_init + 4 * warp, up_q0, up_d0);
            if constexpr (PAIRED) load_up_row(0, d0_init + 4 * warp + 1, up_q1, up_d1);
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            up.lo[k][t] = __ldcg(m.a[k].lo + t);
        }
        __syncthreads();
    }

    // ======================== Phase 3: Up + Coalesced 128B Epilogue + Fused Q8_1 (0 extra grid barrier!) ========================
    vb = (int) blockIdx.x;
    do {
        const int d0 = vb * UPC;
        if constexpr (WALK) {
            if (vb != (int) blockIdx.x) {
                __syncthreads();
                if constexpr (PREFETCH) {
                    load_up_row(0, d0 + 4 * warp, up_q0, up_d0);
                    if constexpr (PAIRED) load_up_row(0, d0 + 4 * warp + 1, up_q1, up_d1);
                }
            }
        }

        // 2-stage register-pipelined SoA Q8S Up across all 4 streams x 4 cols/warp with ZERO __syncthreads() in loop!
        if constexpr (PAIRED) {
#pragma unroll 1
            for (int idx_p = 0; idx_p < 8; ++idx_p) {
                const int sc = idx_p >> 1;
                const int pair = idx_p & 1;
                const int dd0 = 4 * warp + 2 * pair;
                const int dd1 = dd0 + 1;
                uint32_t nxt_q0[2], nxt_q1[2];
                uint16_t nxt_d0[2], nxt_d1[2];
                if (idx_p + 1 < 8) {
                    const int nsc = (idx_p + 1) >> 1;
                    const int ndd0 = 4 * warp + 2 * ((idx_p + 1) & 1);
                    load_up_row(nsc, d0 + ndd0, nxt_q0, nxt_d0);
                    load_up_row(nsc, d0 + ndd0 + 1, nxt_q1, nxt_d1);
                }
                float acc0[P], acc1[P];
#pragma unroll
                for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
                for (int st = 0; st < 2; ++st) {
                    const int v = 4 * lane + 128 * st;
                    const float4 w0 = q8_four_fast(up_q0[st], q8_half(up_d0[st]));
                    const float4 w1 = q8_four_fast(up_q1[st], q8_half(up_d1[st]));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&up.lo[k][v]);
                        acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                        acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                        acc1[k] = fmaf(w1.x, x.x, acc1[k]); acc1[k] = fmaf(w1.y, x.y, acc1[k]);
                        acc1[k] = fmaf(w1.z, x.z, acc1[k]); acc1[k] = fmaf(w1.w, x.w, acc1[k]);
                    }
                }
                const float mine0 = tsum<P>(acc0, lane);
                const float mine1 = tsum<P>(acc1, lane);
                if (owner) {
                    up.gs[tk][sc][dd0] = sigmoidf_(mine0);
                    up.gs[tk][sc][dd1] = sigmoidf_(mine1);
                }
                if (idx_p + 1 < 8) {
                    up_q0[0] = nxt_q0[0]; up_q0[1] = nxt_q0[1]; up_d0[0] = nxt_d0[0]; up_d0[1] = nxt_d0[1];
                    up_q1[0] = nxt_q1[0]; up_q1[1] = nxt_q1[1]; up_d1[0] = nxt_d1[0]; up_d1[1] = nxt_d1[1];
                }
            }
        } else if constexpr (PREFETCH) {
            (void) up_q1; (void) up_d1;
#pragma unroll 1
            for (int idx_r = 0; idx_r < 16; ++idx_r) {
                const int sc = idx_r >> 2;
                const int dd = 4 * warp + (idx_r & 3);
                uint32_t nxt_q0[2];
                uint16_t nxt_d0[2];
                if (idx_r + 1 < 16) {
                    load_up_row((idx_r + 1) >> 2, d0 + 4 * warp + ((idx_r + 1) & 3), nxt_q0, nxt_d0);
                }
                float acc0[P];
#pragma unroll
                for (int k = 0; k < P; ++k) acc0[k] = 0.0f;
#pragma unroll
                for (int st = 0; st < 2; ++st) {
                    const int v = 4 * lane + 128 * st;
                    const float4 w0 = q8_four_fast(up_q0[st], q8_half(up_d0[st]));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&up.lo[k][v]);
                        acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                        acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                    }
                }
                const float mine0 = tsum<P>(acc0, lane);
                if (owner) up.gs[tk][sc][dd] = sigmoidf_(mine0);
                if (idx_r + 1 < 16) {
                    up_q0[0] = nxt_q0[0]; up_q0[1] = nxt_q0[1]; up_d0[0] = nxt_d0[0]; up_d0[1] = nxt_d0[1];
                }
            }
        } else {
            (void) up_q0; (void) up_d0; (void) up_q1; (void) up_d1;
#pragma unroll 1
            for (int idx_r = 0; idx_r < 16; ++idx_r) {
                const int sc = idx_r >> 2;
                const int dd = 4 * warp + (idx_r & 3);
                const int up_row = sc * N + d0 + dd;
                const int8_t* qp = sw.up_q + (size_t) up_row * LR + 4 * lane;
                const uint16_t* dp = sw.up_d + (size_t) up_row * (LR / 32) + bl;
                float acc0[P];
#pragma unroll
                for (int k = 0; k < P; ++k) acc0[k] = 0.0f;
#pragma unroll 1
                for (int st = 0; st < 2; ++st) {
                    const int v = 4 * lane + 128 * st;
                    const uint32_t q32 = ld_u32_evict_first(qp + 128 * st, l2_ef);
                    const float4 w0 = q8_four_fast(q32, q8_half(ld_u16_evict_first(dp + 4 * st, l2_ef)));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&up.lo[k][v]);
                        acc0[k] = fmaf(w0.x, x.x, acc0[k]); acc0[k] = fmaf(w0.y, x.y, acc0[k]);
                        acc0[k] = fmaf(w0.z, x.z, acc0[k]); acc0[k] = fmaf(w0.w, x.w, acc0[k]);
                    }
                }
                const float mine0 = tsum<P>(acc0, lane);
                if (owner) up.gs[tk][sc][dd] = sigmoidf_(mine0);
            }
        }
        __syncthreads();

        // Coalesced 128B epilogue across dd = 0..31 with L2::evict_last on R & w_norm and exact rounding.
        for (int idx = t; idx < T * HC * UPC; idx += DT) {
            const int k = idx >> 7;
            const int sc = (idx >> 5) & 3;
            const int dd = idx & 31;
            const int r_idx = sc * N + d0 + dd;
            const FusedGrArgs& a = m.a[k];
            float rv = ld_f32_evict_last(a.R + r_idx, l2_el);
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
                a.R_out[r_idx] = rv;
            }
            const float wn = ld_f32_evict_last(a.w_norm + r_idx, l2_el);
            const float x = __fmul_rn(__fmul_rn(rv, wn), up.rs[k][sc]);
            up.gs[k][sc][dd] = __fmul_rn(x, up.gs[k][sc][dd]);
        }
        __syncthreads();

        if (!WALK || (vb + (int) grid) >= BLOCKS) pdl_trigger();

        // Stream mean -> mixed + counter-free 0-ULP bit-exact fused q8_1 quantization (warp k owns all 32 cols).
        if (t < T * UPC) {
            const int k = warp;
            const int col = lane;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum = __fadd_rn(sum, up.gs[k][sc][col]);
            const float mv = sum / (float) HC;
            m.a[k].mixed[d0 + col] = mv;
            if (m.a[0].q8_mixed != nullptr) {
                float amax = fabsf(mv), qsum = mv;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(mv, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + vb;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, qsum);
            }
        }
    } while (WALK && (vb += (int) grid) < BLOCKS);
}

template <typename ProbeFn>
static void probe_all(ProbeFn&& probe, int& min_full, int& min_walk) {
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<1, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<2, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<3, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<4, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<5, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<6, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<7, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<8, false>), min_full);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<1, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<2, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<3, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<4, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<5, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<6, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<7, true>), min_walk);
    probe(reinterpret_cast<const void*>(gr_hc_q8s_v4_kernel<8, true>), min_walk);
}

static int grid_for_dev(int dev) {
    static std::mutex mu;
    static std::atomic<int> grid_per_dev[64]{};
    if (dev < 0 || dev >= 64) return 0;
    int cached = grid_per_dev[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0 ? cached : 0;
    std::lock_guard<std::mutex> lk(mu);
    cached = grid_per_dev[dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached > 0 ? cached : 0;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void) cudaGetLastError();
        grid_per_dev[dev].store(-1, std::memory_order_release);
        return 0;
    }
    int min_full = 1024;
    int min_walk = 1024;
    auto probe = [&](const void* fn, int& acc_min) {
        (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        int b = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, fn, DT, 0) != cudaSuccess || b <= 0) {
            (void) cudaGetLastError();
            acc_min = 0;
        } else {
            acc_min = (std::min)(acc_min, b);
        }
    };
    probe_all(probe, min_full, min_walk);
    (void) cudaGetLastError();
    int g = 0;
    if (min_full > 0 && sms * min_full >= BLOCKS) {
        g = BLOCKS;
    } else if (min_walk > 0 && sms * min_walk >= 16) {
        g = (std::min)(sms * min_walk, BLOCKS - 1);
    }
    grid_per_dev[dev].store(g > 0 ? g : -1, std::memory_order_release);
    return g;
}

static bool can_run(const FusedGrArgs& a0, int& grid_out, GrQ8SWeights& sw) {
    grid_out = 0;
    sw = GrQ8SWeights{};
    if (!hc_q8_sm80_fast() || !hc_v2::env_on() || hc_q8_tc_mode() != 0) return false;
    Q8SoaView vd{}, vu{};
    if (!native_q8_0_soa_lookup(a0.q8_down, vd) || !native_q8_0_soa_lookup(a0.q8_up, vu)) return false;
    if (vd.n_in != D || vd.n_out != LR || vu.n_in != LR || vu.n_out != D) return false;
    if (((uintptr_t) vd.qs & 15u) != 0 || ((uintptr_t) vu.qs & 15u) != 0) return false;
    sw.dn_q = vd.qs; sw.dn_d = vd.d;
    sw.up_q = vu.qs; sw.up_d = vu.d;
    if (a0.q8_inject != nullptr) {
        Q8SoaView vi{};
        if (native_q8_0_soa_lookup(a0.q8_inject, vi) && vi.n_in == D && vi.n_out == HC &&
            ((uintptr_t) vi.qs & 15u) == 0) {
            sw.inj_q = vi.qs;
            sw.inj_d = vi.d;
        }
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    grid_out = grid_for_dev(dev);
    return grid_out > 0;
}

template <int T>
static void launch_t(const GrMulti& m, const GrQ8SWeights& sw, float* part, float* ssg, int grid, cudaStream_t st) {
    if (grid == BLOCKS) {
        launch_pdl(gr_hc_q8s_v4_kernel<T, false>, dim3(BLOCKS), dim3(DT), 0, st, m, sw, part, ssg);
    } else {
        launch_pdl(gr_hc_q8s_v4_kernel<T, true>, dim3((unsigned) grid), dim3(DT), 0, st, m, sw, part, ssg);
    }
}

static void launch_multi(const GrMulti& m, const GrQ8SWeights& sw, float* scratch, int grid, cudaStream_t st,
                         unsigned long long* stamp_buf, int stamp_i0) {
    float* part = scratch;
    float* ssg = scratch + (size_t) m.T * NS * PR;
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    switch (m.T) {
        case 1: launch_t<1>(m, sw, part, ssg, grid, st); break;
        case 2: launch_t<2>(m, sw, part, ssg, grid, st); break;
        case 3: launch_t<3>(m, sw, part, ssg, grid, st); break;
        case 4: launch_t<4>(m, sw, part, ssg, grid, st); break;
        case 5: launch_t<5>(m, sw, part, ssg, grid, st); break;
        case 6: launch_t<6>(m, sw, part, ssg, grid, st); break;
        case 7: launch_t<7>(m, sw, part, ssg, grid, st); break;
        default: launch_t<8>(m, sw, part, ssg, grid, st); break;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
}
}  // namespace hc_v4
#endif

static bool gr_down_nospill_on() {
    static const int env = [] {
        const char* v = slender::env_get("GR_DOWN_NOSPILL");
        return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
#if defined(__HIPCC__)
    return env == 1;
#else
    return env != 0;
#endif
}

// STRATA_GR_DOWN_RPW=1|2|4 (default 1 for T=1, 4 for T=2..8; env overrides every T): rows per warp of the coalesced
// Q8_0 down kernel. 0-ULP bit-exact across RPW=1/2/4; RPW=1 saturates T=1 (0.62 ms) and RPW=4 wins T=2..8 (1.01 ms
// vs 1.91 ms for RPW=2 on sm_120, avoiding L2 activation reload amplification).
template <int N, int LR, int T, bool PFS = true>
static void launch_down_fast_rpw(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr int D = N * HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC;
    static const int rpw = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_RPW");
        const int x = v ? std::atoi(v) : (T == 1 ? 1 : 4);
        return (x == 1 || x == 2) ? x : 4;
    }();
    if constexpr (PFS) {
        if (gr_down_nospill_on()) {
            if (rpw == 1) gr_down_q8_nospill_kernel<N, LR, T, 1><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else if (rpw == 2) gr_down_q8_nospill_kernel<N, LR, T, 2><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else gr_down_q8_nospill_kernel<N, LR, T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            return;
        }
    }
    if (rpw == 1) gr_down_q8_fast_kernel<N, LR, T, 1, PFS><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    else if (rpw == 2) gr_down_q8_fast_kernel<N, LR, T, 2, PFS><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    else gr_down_q8_fast_kernel<N, LR, T, 4, PFS><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
}

#if !defined(__HIPCC__)
template <int N, int LR, int T, int WARPS_D, int RPW>
static void launch_down_v2_one(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr int D = N * HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC;
    static std::atomic<uint64_t> carveout_done{0};
    set_max_smem_carveout_impl(reinterpret_cast<const void*>(gr_down_q8_v2_kernel<N, LR, T, WARPS_D, RPW>), carveout_done);
    launch_pdl(gr_down_q8_v2_kernel<N, LR, T, WARPS_D, RPW>,
               dim3(LR / (WARPS_D * RPW) + 1, Q8_NKC), dim3(WARPS_D * 32), 0, st,
               m, part, ssg);
}

template <int N, int LR, int T>
static void launch_down_v2(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    static const int w4_env = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_W4");
        return v ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    const bool w4 = (w4_env >= 0) ? (w4_env != 0) : false;
    if constexpr (T == 1) {
        if (w4) launch_down_v2_one<N, LR, 1, 4, 2>(m, part, ssg, st);
        else launch_down_v2_one<N, LR, 1, 8, 1>(m, part, ssg, st);
    } else {
        if (w4) launch_down_v2_one<N, LR, T, 4, 4>(m, part, ssg, st);
        else launch_down_v2_one<N, LR, T, 8, 4>(m, part, ssg, st);
    }
}

template <int N, int LR, int T, bool USE_MID>
static void launch_up_v2_one(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    constexpr int UP8_BLOCKS = N / UP8_COLS;
    static std::atomic<uint64_t> carveout_done{0};
    set_max_smem_carveout_impl(reinterpret_cast<const void*>(gr_up_q8_v2_kernel<N, LR, T, USE_MID>), carveout_done);
    launch_pdl(gr_up_q8_v2_kernel<N, LR, T, USE_MID>,
               dim3(UP8_BLOCKS), dim3(128), 0, st,
               m, part, ssg);
}
#endif

template <int N, int LR, int T>
void launch_q8_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp_buf,
                 int stamp_i0) {
    constexpr int D = N * HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC;
    constexpr int Q8_RG = LR / (WARPS * Q8_RPW);
    constexpr int UPM_BLOCKS = N / UPM_COLS;
    constexpr int UP8_BLOCKS = N / UP8_COLS;
    constexpr int MID_THREADS = (LR + HC + 31) & ~31;
#if !STRATA_GR_FAST_BUILD
    constexpr int Q32_BLOCKS = N / Q32_COLS;
#endif
    // Opt-in INT8 Tensor Core Q8_0 path (STRATA_HC_Q8_TC=1: exact down + TC up; =2: TC down + TC up).
    const int tc_mode = hc_q8_tc_mode();
    if (tc_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (tc_mode >= 2) {
            gr_down_q8_tc_kernel<N, LR, T><<<dim3(LR / 16 + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            launch_down_fast_rpw<N, LR, T, true>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
#if !defined(__HIPCC__)
        constexpr int PR = LR + HC;
        constexpr bool kFastScratchOk =
            ((Q8_NKC * PR + Q8_NKC + HC + (LR / 32) + LR / 4) <= D) && ((LR % 32) == 0);
        static const bool tc_sm80_bin = [] {
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<N, LR, 1, false, false>) == cudaSuccess &&
                            fa.binaryVersion >= 80;
            if (!ok) (void) cudaGetLastError();
            return ok;
        }();
        const int up_fast = hc_q8_up_fast_mode();
        if constexpr (kFastScratchOk) {
            if (up_fast > 0 && tc_sm80_bin &&
                (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(m.a[0].q8_up) & 15u) == 0) {
                const bool use_cl = (up_fast == 1);
                if constexpr (T <= 2) {
                    launch_gr_up_q4_fast<N, LR, T, false>(m, part, ssg, st, use_cl);
                } else {
                    launch_pdl(gr_mid_q8_tc_q4_fast_kernel<N, LR, T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
                    launch_gr_up_q4_fast<N, LR, T, true>(m, part, ssg, st, use_cl);
                }
                return;
            }
        }
#endif
        gr_up_q8_tc_kernel<N, LR, T><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        return;
    }
    // Default on sm_80+ CUDA: W5-A 0-ULP bit-exact gr_down_q8_v2 + gr_mid_q8 (T>=2) + gr_up_q8_v2.
    // A/B env toggles: STRATA_GR_DOWN_V2=0, STRATA_GR_DOWN_W4=0|1, STRATA_GR_UP_V2=0, STRATA_GR_Q8_MID=0|1,
    // STRATA_GR_Q8_UP8=1, STRATA_TSUM=0.
    static const int ts_env = [] { const char* v = std::getenv("STRATA_TSUM"); return v ? std::atoi(v) : -1; }();
    static const int pfs_env = [] { const char* v = std::getenv("STRATA_GR_Q8_PFS"); return v ? std::atoi(v) : -1; }();
    static const int up8_env = [] { const char* v = std::getenv("STRATA_GR_Q8_UP8"); return v ? std::atoi(v) : -1; }();
    static const int mid_env = [] { const char* v = std::getenv("STRATA_GR_Q8_MID"); return v ? std::atoi(v) : -1; }();
    static const int down_v2_env = [] { const char* v = std::getenv("STRATA_GR_DOWN_V2"); return v ? std::atoi(v) : -1; }();
    static const int up_v2_env = [] { const char* v = std::getenv("STRATA_GR_UP_V2"); return v ? std::atoi(v) : -1; }();
    const bool sm80 = hc_q8_sm80_fast();
    const bool ts = (ts_env >= 0) ? (ts_env != 0) : sm80;
    const bool pfs = (pfs_env >= 0) ? (pfs_env != 0) : sm80;
    const bool up8 = (up8_env >= 0) ? (up8_env != 0) : false;
#if !defined(__HIPCC__)
    const bool down_v2 = (down_v2_env >= 0) ? (down_v2_env != 0) : (sm80 && ts);
    const bool up_v2 = (up_v2_env >= 0) ? (up_v2_env != 0) : (sm80 && ts && !up8);
#else
    (void) down_v2_env;
    (void) up_v2_env;
    const bool down_v2 = false;
    const bool up_v2 = false;
#endif
    const bool use_mid = (mid_env >= 0) ? (mid_env != 0) : (up_v2 ? (T >= 2) : (T >= 5));
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
#if !defined(__HIPCC__)
    if (down_v2) {
        launch_down_v2<N, LR, T>(m, part, ssg, st);
    } else
#endif
    if (ts && pfs) launch_down_fast_rpw<N, LR, T, true>(m, part, ssg, st);
    else if (ts) launch_down_fast_rpw<N, LR, T, false>(m, part, ssg, st);
    else gr_down_q8_kernel<N, LR, T><<<dim3(Q8_RG + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
#if !STRATA_GR_FAST_BUILD
    if (m.a[0].q8_mixed != nullptr && qfuse_hc_local()) {   // HIP (not gfx906): the block owns a q8_1 group
        static const int upg = [] { const char* v = std::getenv("STRATA_GR_Q32_G"); const int g = v ? std::atoi(v) : 1; return g == 2 || g == 4 || g == 8 ? g : 1; }();
        static const bool upl = [] { const char* v = std::getenv("STRATA_GR_Q32_PL"); return v != nullptr && std::atoi(v) != 0; }();
        if (upl && upg == 2) gr_up_q8_q32_kernel<N, LR, T, 2, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upl && upg == 4) gr_up_q8_q32_kernel<N, LR, T, 4, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upl) gr_up_q8_q32_kernel<N, LR, T, 1, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 2) gr_up_q8_q32_kernel<N, LR, T, 2><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 4) gr_up_q8_q32_kernel<N, LR, T, 4><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 8) gr_up_q8_q32_kernel<N, LR, T, 8><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else gr_up_q8_q32_kernel<N, LR, T, 1><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        return;
    }
#endif
#if !defined(__HIPCC__)
    if (up_v2) {
        if (use_mid) {
            gr_mid_q8_kernel<N, LR, T><<<T, MID_THREADS, 0, st>>>(m, part, ssg);
            launch_up_v2_one<N, LR, T, true>(m, part, ssg, st);
        } else {
            launch_up_v2_one<N, LR, T, false>(m, part, ssg, st);
        }
    } else
#endif
    if (ts && up8) {
        if (use_mid) {
            gr_mid_q8_kernel<N, LR, T><<<T, MID_THREADS, 0, st>>>(m, part, ssg);
            gr_up_q8_fast_u8_kernel<N, LR, T, true><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        } else {
            gr_up_q8_fast_u8_kernel<N, LR, T, false><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        }
    } else if (ts) {
        gr_up_q8_fast_kernel<N, LR, T, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
    } else {
        gr_up_q8_kernel<N, LR, T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
    }
}
template <int N, int LR>
void launch_q8(const GrMulti& m, float* scratch, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int D = N * HC;
    constexpr int PR = LR + HC;
    constexpr int Q8_KC = N / 4, Q8_NKC = D / Q8_KC;
    float* part = scratch;
    float* ssg = scratch + (size_t) m.T * Q8_NKC * PR;
    switch (m.T) {
        case 1: launch_q8_t<N, LR, 1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_q8_t<N, LR, 2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_q8_t<N, LR, 3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_q8_t<N, LR, 4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_q8_t<N, LR, 5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_q8_t<N, LR, 6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_q8_t<N, LR, 7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_q8_t<N, LR, 8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

}  // namespace

#if STRATA_GR_FAST_BUILD
int g_gr_fast = -1;   // fused_gr_set_fast (the bench); -1 = STRATA_GR_FAST, else the card's default
static bool gr_fast() {
    static const int env = [] { const char* v = std::getenv("STRATA_GR_FAST"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (g_gr_fast >= 0) return g_gr_fast != 0;
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return true;
#else
    { const char* v = std::getenv("STRATA_SM70_TABLE"); return cur_dev_volta() && v != nullptr && std::atoi(v) != 0; }   // PR 1401: opt-in   // CUDA: on Volta (V100-SXM2: 50.9 -> 46.7 us a read at T 1, bitwise); elsewhere opt-in
#endif
}
#else
int g_gr_fast = -1;
#endif
void fused_gr_set_fast(int on) { g_gr_fast = on; }

// STRATA_GR_V3: the stream-split hyper-connection read (gr_down_v3_kernel / gr_up_v3_kernel).  Another summation order than the default
// read (~1e-7; a greedy tie can flip, so the answers are not byte-identical to 0.2.6's).  0.2.7: ON by default on a compute capability 12.0
// card (RTX 50 / RTX PRO Blackwell: sm120_series.hpp, STRATA_SM120_PERF=0 turns the set off) with more than 13 GiB of memory, discrete;
// measured on the RTX PRO 5000 72 GB with every expert resident: code decode 245.1 -> 248.1 tok/s (+1.2%, identical tokens), a story prompt
// +6.4% (tokens changed, not a claim), held-out document prompt +4.3%, with STRATA_PROMPT_ATTN_IMMA=1 +1.5% decode / +1.6-1.8% prompt together,
// 5 pairs.  NOT a default elsewhere: it measured -3.0% / -5.9% on 2x RTX A4000 (sm_86) and +1.0% / -3.4% on an RTX 3060 (sm_86), and a 12 GB
// sm_120 card (RTX 5070: streams most experts, the read is a small share of its window) is unmeasured.  STRATA_GR_V3=0 / 1 forces it off / on
// on any card; never in a HIP build (gfx12 reports compute capability 12.0 too).  Decided per card, first asked in fused_gr_check (before any
// graph capture).
static bool gr_v3_default_on(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::gr_v3_default(false, p.major, p.minor, p.integrated != 0, (double) p.totalGlobalMem, strata::qwen_defaults_026()) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}


// BW-DENSE STRATA_GR_V3_PF: the v3 read's load-ordering variants, bitwise the kernels without them (gr_v3_screen: 0 differing, T 1-8).
// Bits 0-1 gr_down (1 = the staging's loads of every token in flight together, 2 = weight prefetch), bits 2-3 gr_up (1 = partial sums and
// per-row inputs loaded before use, 2 = weight prefetch), bits 4-5 gr_down rows a warp 2 / 4 (T <= 4).  Measured on the RTX PRO 5000 (cold
// weights, 16 sets, read = down + up): 5 (= down 1, up 1) is 4-8% faster at T 1-8 (T4 26.45 -> 24.90 us); weight prefetch and 2 / 4 rows a
// warp are slower (2 = +17% at T4) and stay off.  Default: 5 on a compute capability 12.0 card, 0 elsewhere (unmeasured there);
// STRATA_GR_V3_PF=0 restores the plain kernels, any value forces that mask.
static int v3_pf_mask() {
    static const int env = [] { const char* e = std::getenv("STRATA_GR_V3_PF"); return e != nullptr ? std::atoi(e) : -1; }();
    if (env >= 0) return env;
#if defined(__HIPCC__)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mask + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? strata::gr_v3_pf_default(ma, mi) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
static int g_v3_pf_force = -1;   // fused_gr_v3_pf (tests, benchmarks): the mask for every read; -1 = STRATA_GR_V3_PF
// A kernel's dynamic shared memory opt-in (and its carveout) belongs to the DEVICE it is set on, not to the process: a layer split or a tensor-parallel run launches the
// same kernel on several cards, and a process-wide `static const bool once` set it on the first card that got there only.  The second card then launched past the
// 48 KB default and failed ("invalid argument", reported inside a graph capture as "operation failed due to a previous error during capture", 0 tokens).
// `done` is one flag per device; the first launch on each device sets the attributes (under a mutex: two cards' threads may arrive together).
template <class F>
static void set_attr_once_per_device(bool (&done)[64], F&& set) {
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); set(); return; }
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        set();
        done[dev] = true;
    }
}
template <int N, int LR, int K, int PF>
static void gr_down_pf_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, K, true, 1, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, K, true, 1, PF>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<N, LR, 1, K, true, 1, PF><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int N, int LR, int PF>
static bool gr_down_pf_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_pf_launch<N, LR, 1, PF>(m, part, ssg, st); return true;
    case 2: gr_down_pf_launch<N, LR, 2, PF>(m, part, ssg, st); return true;
    case 3: gr_down_pf_launch<N, LR, 3, PF>(m, part, ssg, st); return true;
    case 4: gr_down_pf_launch<N, LR, 4, PF>(m, part, ssg, st); return true;
    case 5: gr_down_pf_launch<N, LR, 5, PF>(m, part, ssg, st); return true;
    case 6: gr_down_pf_launch<N, LR, 6, PF>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_pf_launch<N, LR, 7, PF>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_pf_launch<N, LR, 8, PF>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
// the exact-T down kernels of 1..4 tokens with R2V rows a warp (2 or 4: half / a quarter of the blocks, each staging the stream's
// activations once for R2V times the rows; the same dots)
template <int N, int LR, int K, int R2V>
static void gr_down_r2_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    gr_down_v3_kernel<N, LR, 1, K, true, R2V><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
// the same with the register-blocked dot phase (RB, STRATA_GR_V3_PF bit 7): its shared memory opt-in is set on first use
template <int N, int LR, int K, int R2V>
static void gr_down_rb_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, K, true, R2V, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, K, true, R2V, 0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<N, LR, 1, K, true, R2V, 0, true><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int N, int LR, int R2V>
static bool gr_down_rb_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_rb_launch<N, LR, 1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_rb_launch<N, LR, 2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_rb_launch<N, LR, 3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_rb_launch<N, LR, 4, R2V>(m, part, ssg, st); return true;
    case 5: gr_down_rb_launch<N, LR, 5, R2V>(m, part, ssg, st); return true;
    case 6: gr_down_rb_launch<N, LR, 6, R2V>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_rb_launch<N, LR, 7, R2V>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_rb_launch<N, LR, 8, R2V>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
template <int N, int LR, int R2V>
static bool gr_down_r2_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_r2_launch<N, LR, 1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_r2_launch<N, LR, 2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_r2_launch<N, LR, 3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_r2_launch<N, LR, 4, R2V>(m, part, ssg, st); return true;
    default: return false;
    }
}
template <int N, int LR>
static bool gr_down_pf_dispatch(int pf, int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_down_pf_dispatch_k<N, LR, 1>(n_tok, m, part, ssg, st);
    case 2: return gr_down_pf_dispatch_k<N, LR, 2>(n_tok, m, part, ssg, st);
    case 3: return gr_down_pf_dispatch_k<N, LR, 3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}
template <int N, int LR, int PF>
static bool gr_up_pf_dispatch_k(int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    constexpr int UPM_BLOCKS = N / UPM_COLS;
#define GR_UP_PF(K) case K: gr_up_v3_kernel<N, LR, 1, K, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true;
    switch (n_tok) {
    GR_UP_PF(1) GR_UP_PF(2) GR_UP_PF(3) GR_UP_PF(4) GR_UP_PF(5) GR_UP_PF(6)
    case 7: if (kFusedGrMaxT >= 7) { gr_up_v3_kernel<N, LR, 1, 7, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_up_v3_kernel<N, LR, 1, 8, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    default: return false;
    }
#undef GR_UP_PF
}
template <int N, int LR>
static bool gr_up_pf_dispatch(int pf, int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_up_pf_dispatch_k<N, LR, 1>(n_tok, m, part, ssg, st);
    case 2: return gr_up_pf_dispatch_k<N, LR, 2>(n_tok, m, part, ssg, st);
    case 3: return gr_up_pf_dispatch_k<N, LR, 3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}
#if !defined(__HIPCC__)
template <int N, int LR>
static bool gr_up_v3_smallm_dispatch(int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 2: gr_up_v3_smallm_kernel<N, LR, 2, true><<<N, 128, 0, st>>>(m, part, ssg); return true;
    case 3: gr_up_v3_smallm_kernel<N, LR, 3, true><<<N, 128, 0, st>>>(m, part, ssg); return true;
    case 4: gr_up_v3_smallm_kernel<N, LR, 4, true><<<N, 128, 0, st>>>(m, part, ssg); return true;
    case 5: gr_up_v3_smallm_kernel<N, LR, 5, true><<<N, 128, 0, st>>>(m, part, ssg); return true;
    case 6: gr_up_v3_smallm_kernel<N, LR, 6, true><<<N, 128, 0, st>>>(m, part, ssg); return true;
    case 7: if constexpr (kFusedGrMaxT >= 7) { gr_up_v3_smallm_kernel<N, LR, 7, true><<<N, 128, 0, st>>>(m, part, ssg); return true; }
            return false;
    case 8: if constexpr (kFusedGrMaxT >= 8) { gr_up_v3_smallm_kernel<N, LR, 8, true><<<N, 128, 0, st>>>(m, part, ssg); return true; }
            return false;
    default: return false;
    }
}
#endif

// One read of at most kFusedGrMaxT tokens: the kernels below are built for that many (the instantiations, the shared
// memory, the by-value launch argument), whatever the window is.
template <int N, int LR>
static bool fused_gr_read_multi_slice_g(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                        unsigned long long* stamp_buf, int stamp_i0) {
    constexpr int PR = LR + HC;
    constexpr int UPM_BLOCKS = N / UPM_COLS;
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !((x.w_down && x.w_up) || (x.q8_down && x.q8_up)) || !x.lo || !x.rs || !x.mixed || ((x.w_inject || x.q8_inject) && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || x.q8_inject != a[0].q8_inject) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    // S26 STRATA_QFUSE: every token needs its q8_1 destination; gr_up_q32_kernel / gr_up_q8_q32_kernel / hc_v2 own
    // whole 32-col groups and need no atomic counter buffer (q8_cnt is only used when STRATA_QFUSE_HC_LOCAL=0 or
    // STRATA_HC_REQ8 or the 3-launch Q8 path)
    const bool is_q8_read = (a[0].q8_down != nullptr && a[0].q8_up != nullptr);
    bool use_hc_v4 = false;
    bool use_hc_v2 = false;
#if !defined(__HIPCC__)
    int hc_v4_grid = 0;
    hc_v4::GrQ8SWeights hc_v4_sw{};
    int hc_v2_grid = 0;
    if constexpr (N == 2048 && LR == 256) {
        if (is_q8_read) {
            use_hc_v4 = hc_v4::can_run(a[0], hc_v4_grid, hc_v4_sw);
            if (!use_hc_v4) use_hc_v2 = hc_v2::can_run(n_tok, hc_v2_grid);
        }
    }
#endif
#if !STRATA_GR_FAST_BUILD
    const bool q32_no_cnt = qfuse_hc_local() && a[0].s_down == nullptr;
#else
    const bool q32_no_cnt = false;
#endif
    bool q8 = a[0].q8_cnt != nullptr || q32_no_cnt || use_hc_v4 || use_hc_v2;
    for (int t = 0; t < n_tok; ++t) q8 = q8 && a[t].q8_mixed != nullptr;
    if (!q8)
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    m.xn = xn_scratch;
    m.T = n_tok;
    cudaStream_t st = (cudaStream_t) stream;
    if (is_q8_read) {   // inject: Q8_0 copy, or the BF16 rows
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        {
            bool hip_wrote_q8 = false;
            if (hip_hc_q8_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, hip_wrote_q8)) {
                return hip_wrote_q8;
            }
        }
#endif
#if !defined(__HIPCC__)
        if constexpr (N == 2048 && LR == 256) {
            if (use_hc_v4) {
                hc_v4::launch_multi(m, hc_v4_sw, xn_scratch, hc_v4_grid, st, stamp_buf, stamp_i0);
                const cudaError_t eq = cudaGetLastError();
                if (eq != cudaSuccess) {
                    std::fprintf(stderr, "fused_gr_read_multi hc_v4: %s\n", cudaGetErrorString(eq));
                    std::exit(1);
                }
                return q8;
            }
            if (use_hc_v2) {
                hc_v2::launch_multi(m, xn_scratch, hc_v2_grid, st, stamp_buf, stamp_i0);
                const cudaError_t eq = cudaGetLastError();
                if (eq != cudaSuccess) {
                    std::fprintf(stderr, "fused_gr_read_multi hc_v2: %s\n", cudaGetErrorString(eq));
                    std::exit(1);
                }
                return q8;
            }
        }
#endif
        launch_q8<N, LR>(m, xn_scratch, st, stamp_buf, stamp_i0);   // S23 experiment: STRATA_HC_Q8=1
        const cudaError_t eq = cudaGetLastError();
        if (eq != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi q8: %s\n", cudaGetErrorString(eq));
            std::exit(1);
        }
        return q8;
    }
    // the two-kernel read above (another summation order): STRATA_GR_V3=0 / 1, unset = gr_v3_default_on (a 12.0 card with > 13 GiB)
    static const int v3_env = [] { const char* v = std::getenv("STRATA_GR_V3"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    static int split3[64] = {};   // per device: 0 = not decided yet, 1 / 2 = column halves S, -1 = does not fit
    int dev3 = 0;
    cudaGetDevice(&dev3);
    const bool v3 = v3_env >= 0 ? v3_env == 1 : gr_v3_default_on(dev3);
    if (v3) {
        if (dev3 >= 0 && dev3 < 64 && split3[dev3] == 0) {
            int optin = 0;
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev3);
            const int limit = optin > 0 ? optin : 48 * 1024;
            const int need1 = (int) (kFusedGrMaxT * N * sizeof(float)), need6 = (int) (6 * N * sizeof(float)),
                      need5 = (int) (5 * N * sizeof(float)), need2 = need1 / 2;
            int split = -1;
            if (need1 <= limit &&
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, kFusedGrMaxT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, need1) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 6, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5) == cudaSuccess) {
                if (kFusedGrMaxT >= 8) {   // the exact 7- and 8-token instantiations (STRATA_GR_R2: rows per warp 1 / 2 / 4)
                    const int need7 = (int) (7 * N * sizeof(float)), need8 = (int) (8 * N * sizeof(float));
                    cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 5, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5);
                    cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 6, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6);
                    cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 7, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 7, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 7, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 8, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 8, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 8, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                }
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 5, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 6, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<N, LR, 1, kFusedGrMaxT, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                split = 1;
            } else if (need2 <= limit)
                // #375 (kenh0u): the S = 2 split (a 64 KB opt-in card: Turing) disagrees with itself in gr_parity
                // (graph replay vs direct call) - such a card keeps the default read until that split is fixed
                std::fprintf(stderr, "slenderengine: STRATA_GR_V3=1 needs the two-half split on this card, which fails its "
                                     "checks (#375): the default read is used\n");
            cudaGetLastError();   // drop any error the attempts left behind
            split3[dev3] = split;
        }
    }
    const int split = v3 && dev3 >= 0 && dev3 < 64 && a[0].s_down == nullptr && a[0].s_up == nullptr ? split3[dev3] : -1;
    if (split > 0) {   // 2 kernels; scratch = partials + sums of squares
        float* part = xn_scratch;
        float* ssg = xn_scratch + (size_t) n_tok * HC * 2 * PR;   // room for S = 2
        strata::dispatch::kernel(strata::dispatch::kHc, 20 + split, 0, N, LR, n_tok);   // BW-MEASURE: the stream-split (v3) bf16 read; it declines Q8 weights (s_down set)
        const size_t sm = (size_t) n_tok * (N / split) * sizeof(float);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const int pfm = g_v3_pf_force >= 0 ? g_v3_pf_force : v3_pf_mask();
        if (split == 2) gr_down_v3_kernel<N, LR, 2><<<dim3(LR / WARPS + 1, HC * 2), THREADS, sm, st>>>(m, part, ssg);
        else if ((pfm & 128) != 0 && n_tok >= 5 && gr_down_rb_dispatch_k<N, LR, 2>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 256) != 0 && gr_down_rb_dispatch_k<N, LR, 4>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 1 && gr_down_r2_dispatch_k<N, LR, 2>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 2 && gr_down_r2_dispatch_k<N, LR, 4>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 3) != 0 && gr_down_pf_dispatch<N, LR>(pfm & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_down_v3_kernel<N, LR, 1, 1, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_down_v3_kernel<N, LR, 1, 2, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_down_v3_kernel<N, LR, 1, 3, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_down_v3_kernel<N, LR, 1, 4, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5 && gr_r2() == 2) gr_down_v3_kernel<N, LR, 1, 5, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_down_v3_kernel<N, LR, 1, 5, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6 && gr_r2() == 2) gr_down_v3_kernel<N, LR, 1, 6, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_down_v3_kernel<N, LR, 1, 6, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 2) gr_down_v3_kernel<N, LR, 1, 7, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 4) gr_down_v3_kernel<N, LR, 1, 7, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 1) gr_down_v3_kernel<N, LR, 1, 7, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 2) gr_down_v3_kernel<N, LR, 1, 8, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 4) gr_down_v3_kernel<N, LR, 1, 8, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 1) gr_down_v3_kernel<N, LR, 1, 8, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else gr_down_v3_kernel<N, LR, 1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (split == 2) gr_up_v3_kernel<N, LR, 2><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
#if !defined(__HIPCC__)
        else if (split == 1 && g_v3_pf_force < 0 && n_tok >= 2 && n_tok <= kFusedGrMaxT && gr_up_smallm_on() &&
                 gr_up_v3_smallm_dispatch<N, LR>(n_tok, m, part, ssg, st)) {}
#endif
        else if (((pfm >> 2) & 3) != 0 && gr_up_pf_dispatch<N, LR>((pfm >> 2) & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_up_v3_kernel<N, LR, 1, 1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_up_v3_kernel<N, LR, 1, 2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_up_v3_kernel<N, LR, 1, 3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_up_v3_kernel<N, LR, 1, 4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_up_v3_kernel<N, LR, 1, 5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_up_v3_kernel<N, LR, 1, 6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() > 0) gr_up_v3_kernel<N, LR, 1, 7, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() > 0) gr_up_v3_kernel<N, LR, 1, 8, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else gr_up_v3_kernel<N, LR, 1, kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        const cudaError_t e3 = cudaGetLastError();
        if (e3 != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi v3: %s\n", cudaGetErrorString(e3));
            std::exit(1);
        }
        return false;   // the v3 read: no q8_1 (the caller quantizes)
    }
#if defined(STRATA_HIP_GFX906)
    if constexpr (N == 2560 && LR == 320) {
        static const bool split_on = std::getenv("STRATA_GR_SPLIT") && std::string(std::getenv("STRATA_GR_SPLIT")) == "1";
        if (split_on && a[0].s_down == nullptr) {   // its K-split down reads bf16 rows (not STRATA_HC_REQ8)
            const bool fast = gr_fast();
            if (fast) gr_norm_fast_kernel<N><<<n_tok, THREADS, 0, st>>>(m);
            else gr_norm_multi_kernel<N><<<n_tok, THREADS, 0, st>>>(m);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
            gr_down_split_kernel<<<dim3(GS_DOWN_BLOCKS + 1, GS_S), GS_WAVES * 64, (size_t) n_tok * GS_SL * sizeof(float), st>>>(
                m);
            gr_down_finish_kernel<<<(unsigned) ((n_tok * GS_ROWS + 255) / 256), 256, 0, st>>>(m);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            if (fast) gr_up_fast_kernel<N, LR><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
            else gr_up_multi_kernel<N, LR><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return false;   // the gfx906 STRATA_GR_SPLIT read: no q8_1 (the caller quantizes), like the v3 path above
        }
    }
#endif
    // the default read (STRATA_GR_V3 unset): v1, or the bitwise-equal v2 / v3 this card's check accepted
    launch_multi<N, LR>(m, fused_gr_variant(), st, stamp_buf, stamp_i0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return q8;
}

static bool fused_gr_read_multi_slice(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                      unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok < 1 || a == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    int n_embd = 0, hc_lr = 0;
    resolve_gr_geom(a, n_tok, n_embd, hc_lr);
    if (n_embd == 2560 && hc_lr == 320)
        return fused_gr_read_multi_slice_g<2560, 320>(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    if (n_embd == 2048 && hc_lr == 256)
        return fused_gr_read_multi_slice_g<2048, 256>(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    std::fprintf(stderr, "fused_gr_read_multi: unsupported geometry (n_embd=%d, hc_lr=%d)\n", n_embd, hc_lr);
    std::exit(1);
}

// The multi read for a window of up to kFusedGrWideT tokens.  Up to kFusedGrMaxT tokens it is the read above untouched
// (the same kernels, the same bits).  A wider window (9..16 rows: the batch groups of a four-card split) is read in
// slices of at most kFusedGrMaxT tokens, in order on the stream.  Every token's outputs are strictly its own (no value
// crosses tokens), so the slices are bitwise the one wide read; the cost is the hyper-connection weights read once per
// slice.  The STRATA_QFUSE counters belong to token 0: each slice's first token carries them (the kernels zero them
// again for the next launch); the profile stamps are the first slice's.
void fused_gr_v3_pf(int mask) { g_v3_pf_force = mask; }
// The bench only: registers, spills, shared memory and resident blocks a multiprocessor of the v3 kernels (T = 4) on the current card, one line each.
void fused_gr_v3_print_resources() {
#if defined(__HIPCC__)
    std::printf("gr_v3 resources: not printed on HIP\n");
    return;
#else
    auto one = [](const char* name, const void* f, size_t dyn) {
        cudaFuncAttributes a;
        int blocks = 0;
        if (cudaFuncGetAttributes(&a, f) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, THREADS, dyn) == cudaSuccess)
            std::printf("gr_v3 %-22s regs %3d  local %4zu B  static smem %5zu B  dyn smem %6zu B  blocks/SM %d\n", name, a.numRegs, a.localSizeBytes,
                        a.sharedSizeBytes, dyn, blocks);
        else {
            cudaGetLastError();
            std::printf("gr_v3 %-22s (no attributes)\n", name);
        }
    };
    const size_t sm4 = (size_t) 4 * 2560 * sizeof(float);
    one("down T4 plain", (const void*) gr_down_v3_kernel<2560, 320, 1, 4, true, 1, 0>, sm4);
    one("down T4 pf1 (batched)", (const void*) gr_down_v3_kernel<2560, 320, 1, 4, true, 1, 1>, sm4);
    one("down T4 pf2 (weights)", (const void*) gr_down_v3_kernel<2560, 320, 1, 4, true, 1, 2>, sm4);
    one("down T4 pf3", (const void*) gr_down_v3_kernel<2560, 320, 1, 4, true, 1, 3>, sm4);
    one("up T4 plain", (const void*) gr_up_v3_kernel<2560, 320, 1, 4, true, 0>, 0);
    one("up T4 pf1 (batched)", (const void*) gr_up_v3_kernel<2560, 320, 1, 4, true, 1>, 0);
    one("up T4 pf2 (weights)", (const void*) gr_up_v3_kernel<2560, 320, 1, 4, true, 2>, 0);
    one("up T4 pf3", (const void*) gr_up_v3_kernel<2560, 320, 1, 4, true, 3>, 0);
#endif
}
bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    if (n_tok <= kFusedGrMaxT) return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    if (n_tok > kFusedGrWideT || a == nullptr || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments (%d tokens)\n", n_tok);
        std::exit(1);
    }
    int n_embd = 0, hc_lr = 0;
    resolve_gr_geom(a, n_tok, n_embd, hc_lr);
    const size_t D_rt = (size_t) HC * (size_t) n_embd;
    bool q8 = false;
    for (int c0 = 0; c0 < n_tok; c0 += kFusedGrMaxT) {
        const int ct = n_tok - c0 < kFusedGrMaxT ? n_tok - c0 : kFusedGrMaxT;
        FusedGrArgs s[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
        s[0].q8_cnt = a[0].q8_cnt;
        q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D_rt, stream, c0 == 0 ? stamp_buf : nullptr, stamp_i0);
    }
    return q8;
}

// STRATA_HC_Q8 on a bf16 pack: one warp a Q8_0 block, ggml's reference rounding (d = amax / 127 as fp16, q = round(x * (1 / d)))
__global__ void __launch_bounds__(256) gr_quantize_q8_0_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float v = __uint_as_float((uint32_t) w[b * 32 + lane] << 16);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* o = out + b * 34;
    if (lane == 0) {
        // Avoid nvcc/ptxas lowering __half_as_ushort(__float2half_rn(d)) + u8 byte store to F2I.U8.F16.TRUNC (see f16_bits.hpp).
        const uint16_t h = strata::kernels::f16_from_f32(d);
        o[0] = (uint8_t) (h & 255u);
        o[1] = (uint8_t) (h >> 8);
    }
    o[2 + lane] = (uint8_t) (int8_t) lrintf(roundf(v * id));
}

__global__ void __launch_bounds__(256) gr_dequant_q8_0_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = q8 + b * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    out[b * 32 + lane] = bf16_from_f32(d * (float) (int8_t) p[2 + lane]);
}

__global__ void __launch_bounds__(256) gr_dequant_q8s_kernel(const int8_t* __restrict__ qs, const uint16_t* __restrict__ d_plane,
                                                             uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float d = __half2float(__ushort_as_half(d_plane[b]));
    out[b * 32 + lane] = bf16_from_f32(d * (float) qs[b * 32 + lane]);
}

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
    Q8SoaView soa{};
    if (native_q8_0_soa_lookup(q8, soa) && (int64_t) (soa.n_in / 32) * (int64_t) soa.n_out == n_blocks) {
        gr_dequant_q8s_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            soa.qs, soa.d, bf16, n_blocks);
        return;
    }
    gr_dequant_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
}

bool fused_gr_hc_v4_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    if (!hc_q8_sm80_fast() || !hc_v2::env_on() || hc_q8_tc_mode() != 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    return hc_v4::grid_for_dev(dev) > 0;
#endif
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
    gr_quantize_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(bf16, out, n_blocks);
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return hc == HC && ((n_embd == 2560 && hc_lr == 320) || (n_embd == 2048 && hc_lr == 256));
}

template <int N, int LR>
static void fused_gr_read_g(const FusedGrArgs& a, cudaStream_t st) {
    constexpr int DOWN_BLOCKS = LR / WARPS;
    constexpr int UP_BLOCKS = N / UP_COLS;
    if (a.s_down != nullptr) {   // STRATA_HC_REQ8
        gr_down_kernel<N, LR, true><<<DOWN_BLOCKS + 1, THREADS, 0, st>>>(a);
        gr_up_kernel<N, LR, true><<<UP_BLOCKS, THREADS, 0, st>>>(a);
    } else {
        gr_down_kernel<N, LR><<<DOWN_BLOCKS + 1, THREADS, 0, st>>>(a);
        gr_up_kernel<N, LR><<<UP_BLOCKS, THREADS, 0, st>>>(a);
    }
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    int n_embd = 0, hc_lr = 0;
    resolve_gr_geom(&a, 1, n_embd, hc_lr);
    cudaStream_t st = (cudaStream_t) stream;
    if (n_embd == 2560 && hc_lr == 320) fused_gr_read_g<2560, 320>(a, st);
    else if (n_embd == 2048 && hc_lr == 256) fused_gr_read_g<2048, 256>(a, st);
    else {
        std::fprintf(stderr, "fused_gr_read: unsupported geometry (n_embd=%d, hc_lr=%d)\n", n_embd, hc_lr);
        std::exit(1);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}


namespace {

/// The plain read, split, staged and (for one token) the single-token read on random bf16 weights and random inputs,
/// 1..8 tokens, with and without the pending write; every output of split and staged compared with the plain read's
/// bit for bit (and the plain read's with the single-token read's).  `why[v]` gets the first difference of variant
/// v; false if the check itself could not run.
template <int N, int LR>
bool fused_gr_selftest_g(bool ok_variant[4], std::string why[4]) {
    constexpr int D = N * HC;
    constexpr int TM = kFusedGrMaxT;
    constexpr int NV = 4;                             // sets: 0 = plain, 1 = split, 2 = staged, 3 = single-token
    std::mt19937 rng(20260930u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);
    for (int v = 0; v < 4; ++v) { ok_variant[v] = v == 1; why[v].clear(); }

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + NV * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) {
        cudaGetLastError();
        why[0] = "no room for the check (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[NV];
    for (Set& x : set) {
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    cudaStream_t st = nullptr;
    bool ok = off <= bytes && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMemcpyAsync(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    if (!ok) why[0] = "setting up the check failed";
    std::vector<float> h1, h2;
    // true when equal; false with the first difference in `w` (or a read-back failure in `ok`)
    auto same = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, std::string& w) {
        h1.resize(n);
        h2.resize(n);
        if (cudaMemcpyAsync(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            why[0] = "reading back the check failed";
            ok = false;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t u1, u2;
            std::memcpy(&u1, &h1[i], 4);
            std::memcpy(&u2, &h2[i], 4);
            if (u1 != u2) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%08x, not %08x)", what, T,
                              apply ? " with the pending write" : "", i, u2, u1);
                w = buf;
                return false;
            }
        }
        return true;
    };
    auto all_same = [&](const Set& s1, const Set& s2, int T, int apply, std::string& w) {
        return same(s1.lo, s2.lo, (size_t) T * LR, "lo", T, apply, w) &&
               same(s1.rs, s2.rs, (size_t) T * HC, "rs", T, apply, w) &&
               same(s1.inj, s2.inj, (size_t) T * HC, "inject", T, apply, w) &&
               same(s1.mixed, s2.mixed, (size_t) T * N, "mixed", T, apply, w) &&
               same(s1.R_out, s2.R_out, (size_t) T * D, "R", T, apply, w);
    };
    ok_variant[2] = ok_variant[3] = ok;
    bool single_ok = ok;
    for (int apply = 0; apply < 2 && ok; ++apply) {
        for (int T = 1; T <= TM && ok; ++T) {
            FusedGrArgs a[NV][TM];
            for (int v = 0; v < NV; ++v) {
                const size_t span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                ok = ok && cudaMemsetAsync(set[v].R_out, 0xFF, span, st) == cudaSuccess;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                    x.n_embd = N; x.hc_lr = LR;
                }
            }
            for (int v = 0; v < 3; ++v) {
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi<N, LR>(m, v + 1, st, nullptr, 0);
            }
            if (T == 1) fused_gr_read(a[3][0], st);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                why[0] = "a kernel of the check failed";
                ok = false;
                break;
            }
            if (ok_variant[2] && !all_same(set[0], set[1], T, apply, why[2])) ok_variant[2] = false;
            if (ok && ok_variant[3] && !all_same(set[0], set[2], T, apply, why[3])) ok_variant[3] = false;
            if (ok && T == 1 && single_ok && !all_same(set[3], set[0], T, apply, why[1])) single_ok = false;
        }
    }
    if (!single_ok && ok) {                            // the plain read itself disagrees with the single-token read
        why[2] = why[3] = "the plain read differs from the single-token read: " + why[1];
        ok_variant[2] = ok_variant[3] = false;
    }
    if (st != nullptr) {
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
    }
    cudaFree(base);
    cudaGetLastError();
    if (!ok) ok_variant[2] = ok_variant[3] = false;
    return ok;
}

}  // namespace

int fused_gr_variant() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    const char* e = std::getenv("STRATA_HC_SPLIT");
    return e != nullptr && (e[0] == '1' || e[0] == '2') ? env_variant() : kHcPlain;
}

void fused_gr_check() {
    int dev = 0;
    cudaGetDevice(&dev);
    (void) gr_v3_default_on(dev);   // decided here, before any graph capture asks
#if !defined(__HIPCC__)
    if (hc_q8_sm80_fast() && hc_v2::env_on()) {
        (void) hc_v2::grid_for_dev(dev);
    }
#endif
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    const int want = env_variant();
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
        return;
    }
#if !defined(__HIPCC__)
    const char* hc_chk = std::getenv("STRATA_HC_CHECK");
    const bool force_chk = (hc_chk != nullptr && std::atoi(hc_chk) != 0);
    if (!force_chk) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            const int cc = strata::cc_major_of(maj) * 10 + strata::cc_minor_of(min);
            if (cc == 75 || cc == 80 || cc == 86 || cc == 89 || cc == 90 || cc == 120) {
                g_variant[dev].store(want);
                return;
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest_g<2560, 320>(okv, why);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
}


namespace {
__global__ void hc_q8_bf16_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, uint16_t* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = sc[i / 32] * (float) q[i];
    uint32_t b = __float_as_uint(v);
    b += 0x7fffu + ((b >> 16) & 1u);                  // round to nearest even (the values are finite)
    out[i] = (uint16_t) (b >> 16);
}
}  // namespace

void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
    hc_q8_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const int8_t*) codes, scales, out, n);
}

// ================================== the read as ONE persistent kernel (opt-in STRATA_HC_PERSIST=1, CUDA + HIP) ==============
// 80 blocks that must all be resident (a start-up run per T decides; larger T keep the default read) and two grid
// barriers on an atomic counter.  Block b: (A) stages R' * w_norm for columns [128 b, 128 b + 128) (one stream) and writes
// that slice's sum of squares and the UNSCALED partial dots of the 320 down + 4 inject rows (the v3 identity
// w . xn = sum_c rs[c] (w[:, c] . x'[c])); barrier; (B) rs per stream, then rows (k, r) = b + 80 j reduced to lo / inject;
// barrier; (C) the up projection read straight from VRAM, a thread pair per row, the epilogue as gr_up_kernel.
// ANOTHER SUMMATION ORDER than the default read (not bitwise; the init check bounds the difference).  Only the verifier's hyper-connection reads use it: they run on one stream per card (both pipeline
// verifiers share it), so two of these kernels never wait on each other; the drafter's reads keep the default kernels.
#if defined(__HIPCC__) || defined(__CUDACC__)
namespace {
namespace hcp {
// CUDA spells the shuffle with an explicit mask; HIP without.  One helper so the kernel body below stays portable.
template <typename T>
__device__ __forceinline__ T shfl_xor_persist(T v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, mask);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask);
#endif
}
// Measured on gfx1030 (bench/results/2026-10-12-hc-persist-gfx1030): the gain over the three-kernel read is (1) the down
// projection split by column slices over all 80 blocks (the default read runs 41 blocks staging the activations through
// LDS) and (2) one launch with two grid barriers instead of three launches and the gaps between them.  Prefetching the
// up weights (into registers or by touching them into L2 / Infinity Cache) and the epilogue inputs measured no gain on
// gfx1030 and is gone: the 13 MB are read once from VRAM whichever way.
constexpr int N = 2560, D = N * HC, LR = 320;
constexpr int NB = 80, SL = D / NB, SPS = N / SL, UPC = N / NB, NR = LR + HC;
static_assert(UPC * HC * 2 == THREADS, "a thread pair per up row");
struct PArgs {
    FusedGrArgs a[kFusedGrMaxT];
    float* part;        // [T][NR][NB]
    float* ssp;         // [T][NB]
    unsigned* bar;      // [0] count, [32] generation, [48] abort (a barrier that timed out)
    unsigned long long timeout_ticks;   // s_memrealtime ticks (100 MHz) a barrier waits before it aborts the read
    double* partd;      // STRATA_HC_PERSIST=3 (a reference only): the partial dots and sums of squares in double
    double* sspd;
};
// Returns false when the read was aborted: a block waited longer than `ticks` (the 80 blocks were not all resident - the
// start-up check finds that out by running every T with a short timeout) or another block aborted.  Then every block
// leaves the kernel; the outputs are not written completely and bar[48] stays set until the host clears the words.
__device__ __forceinline__ bool grid_sync(unsigned* bar, unsigned long long ticks) {
#if defined(__GFX11__) || defined(__GFX12__)
    // gfx11 and gfx12 have no s_memrealtime (clang: "needs target feature s-memrealtime"), so no barrier clock: this read is not
    // offered there (fused_gr_persist_init refuses it; an R9700 measured it neutral to 1% slower in #2226), and a launch that gets
    // here anyway aborts at once instead of waiting for a barrier it cannot time.
    (void) ticks;
    if (threadIdx.x == 0) __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return false;
#elif defined(__CUDACC__)
    // CUDA: the same generation barrier.  clock64() counts SM clocks (~2 GHz), so the tick constants below are scaled;
    // the timeout turns a card that cannot hold all NB blocks resident into a wrong-but-slow read rather than a hang.
    __shared__ int s_abort;
    volatile unsigned* vb = bar;
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        const unsigned gen = vb[32];
        __threadfence();
        const unsigned arrived = atomicAdd(&bar[0], 1u);
        if (arrived == NB - 1) {
            atomicExch(&bar[0], 0u);
            __threadfence();
            atomicAdd(&bar[32], 1u);
        } else {
            const long long t0 = clock64();
            while (vb[32] == gen) {
                if (vb[48] != 0u) { ab = 1; break; }
                if (clock64() - t0 > (long long) ticks) { atomicExch(&bar[48], 1u); ab = 1; break; }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(64);   // (sm_60 has no nanosleep: the barrier spins)
#endif
            }
        }
        if (vb[48] != 0u) ab = 1;
        s_abort = ab;
    }
    __syncthreads();
    __threadfence();
    return s_abort == 0;
#else
    __shared__ int s_abort;
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        const unsigned gen = __hip_atomic_load(&bar[32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        const unsigned arrived = __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == NB - 1) {
            __hip_atomic_store(&bar[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(&bar[32], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
            while (__hip_atomic_load(&bar[32], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) { ab = 1; break; }
                if (__builtin_amdgcn_s_memrealtime() - t0 > ticks) {
                    __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    ab = 1;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ab = 1;
        s_abort = ab;
    }
    __syncthreads();
    __threadfence();
    return s_abort == 0;
#endif
}
// STRATA_HC_PERSIST=3 (a reference only, slow): every dot and sum accumulated in double
__device__ __forceinline__ double dot8d(const uint4 w, const float* x) {
    double acc = 0.0;
    const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc += (double) __uint_as_float(u[q] << 16) * (double) x[2 * q];
        acc += (double) __uint_as_float(u[q] & 0xffff0000u) * (double) x[2 * q + 1];
    }
    return acc;
}
template <int T, bool DP = false>
__global__ void __launch_bounds__(THREADS) persist_kernel(PArgs f) {
    using A = typename std::conditional<DP, double, float>::type;
    __shared__ __align__(16) float xs[T][SL];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float s_rs[T][HC];
    __shared__ float g[T][HC][UPC];
    const int tid = threadIdx.x, lane = tid & 31, b = blockIdx.x;
    const FusedGrArgs& a0 = f.a[0];
    // (A) block b: columns [128 b, 128 b + 128) of D (one stream): R' * w_norm into LDS, the slice's sum of squares, and
    // the UNSCALED partial dots of the 320 down + 4 inject rows (w . xn = sum_c rs[c] (w[:, c] . x'[c]))
    const int c_b = b / SPS, col0 = b * SL;
    if (tid < T * (SL / 4)) {
        const int k = tid / (SL / 4), o4 = tid - k * (SL / 4);
        const FusedGrArgs& a = f.a[k];
        const int i = col0 + o4 * 4, d = i - c_b * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c_b] / (float) HC);
            const float4 bo = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(bo.x, gw, r.x); r.y = fmaf(bo.y, gw, r.y); r.z = fmaf(bo.z, gw, r.z); r.w = fmaf(bo.w, gw, r.w);
        }
        const float4 gn = *reinterpret_cast<const float4*>(a.w_norm + i);
        if constexpr (DP) {
            double ss = (double) r.x * r.x + (double) r.y * r.y + (double) r.z * r.z + (double) r.w * r.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += shfl_xor_persist(ss, o);
            if (lane == 0) f.sspd[k * NB + b] = ss;
        } else {
            const float ss = warp_sum(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);   // warp k = token k
            if (lane == 0) f.ssp[k * NB + b] = ss;
        }
        *reinterpret_cast<float4*>(&xs[k][o4 * 4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
    }
    __syncthreads();
    const int hw = tid >> 4, hl = tid & 15;
    const bool inj = a0.w_inject != nullptr;
    const int nrows = inj ? NR : LR;
#pragma unroll 3
    for (int r = hw; r < nrows; r += 16) {
        const uint16_t* wrow = r < LR ? a0.w_down + (size_t) r * D : a0.w_inject + (size_t) (r - LR) * D;
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(wrow + col0) + hl);
        A acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            A v;
            if constexpr (DP) v = dot8d(w, &xs[k][hl * 8]); else v = dot8(w, &xs[k][hl * 8]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += shfl_xor_persist(v, o);
            acc[k] = v;
        }
#pragma unroll
        for (int k = 0; k < T; ++k)
            if (hl == k) {
                if constexpr (DP) f.partd[((size_t) k * NR + r) * NB + b] = acc[k];
                else f.part[((size_t) k * NR + r) * NB + b] = (float) acc[k];
            }
    }
    if (!grid_sync(f.bar, f.timeout_ticks)) return;
    // (B) rs per stream (every block), then rows (k, r) = b + 80 j reduced to lo / inject by the blocks in turn
    if (tid < T * HC) {
        const int k = tid / HC, c = tid - k * HC;
        float rr;
        if constexpr (DP) {
            double sd = 0.0;
            for (int j = 0; j < SPS; ++j) sd += f.sspd[k * NB + c * SPS + j];
            rr = (float) (1.0 / sqrt(sd / (double) N + (double) f.a[k].eps));
        } else {
            float s = 0.0f;
            for (int j = 0; j < SPS; ++j) s += f.ssp[k * NB + c * SPS + j];
            rr = rsqrtf(s / (float) N + f.a[k].eps);
        }
        s_rs[k][c] = rr;
        if (b == 0) f.a[k].rs[c] = rr;
    }
    __syncthreads();
    for (int idx = b + NB * tid; idx < T * nrows; idx += NB * THREADS) {
        const int k = idx / nrows, r = idx - k * nrows;
        A sum = 0;
        if constexpr (DP) {
            const double* p1 = f.partd + ((size_t) k * NR + r) * NB;
            for (int c = 0; c < HC; ++c) {
                double p = 0.0;
                for (int j = 0; j < SPS; ++j) p += p1[c * SPS + j];
                sum += (double) s_rs[k][c] * p;
            }
        } else {
            const float4* p4 = reinterpret_cast<const float4*>(f.part + ((size_t) k * NR + r) * NB);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS / 4; ++j) {
                    const float4 v = p4[c * (SPS / 4) + j];
                    p += (v.x + v.y) + (v.z + v.w);
                }
                sum = fmaf(s_rs[k][c], p, sum);
            }
        }
        if (r < LR) {
            const A x = sum / (A) HC;
            f.a[k].lo[r] = (float) (x / ((A) 1 + (DP ? (A) exp((double) -x) : (A) __expf((float) -x))));
        } else {
            f.a[k].inject_out[r - LR] = (float) sum;
        }
    }
    if (!grid_sync(f.bar, f.timeout_ticks)) return;
    for (int idx = tid; idx < T * LR; idx += THREADS) {
        const int k = idx / LR, r = idx - k * LR;
        lo[k][r] = f.a[k].lo[r];
    }
    __syncthreads();
    // (C) the up projection, a thread pair per row (block b: columns 32 b .. 32 b + 31 of all four streams), then the
    // epilogue as gr_up_kernel
    {
        const int d0 = b * UPC;
        const int ur = tid >> 1, uh = tid & 1, uc = ur / UPC, udd = ur - uc * UPC, ui = uc * N + d0 + udd;
        const uint4* w4u = reinterpret_cast<const uint4*>(a0.w_up + (size_t) ui * LR) + uh * 20;
        A v[T];
#pragma unroll
        for (int k = 0; k < T; ++k) v[k] = 0;
#pragma unroll 1
        for (int j0 = 0; j0 < 20; j0 += 5) {   // five chunks a batch (all twenty at once costs registers)
            uint4 w[5];
#pragma unroll
            for (int q = 0; q < 5; ++q) w[q] = __ldg(w4u + j0 + q);
#pragma unroll
            for (int q = 0; q < 5; ++q)
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    if constexpr (DP) v[k] += dot8d(w[q], &lo[k][uh * 160] + (j0 + q) * 8);
                    else v[k] += dot8(w[q], &lo[k][uh * 160] + (j0 + q) * 8);
                }
        }
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = (float) (v[k] + shfl_xor_persist(v[k], 1));
        if (uh == 0) {
            const float wn = a0.w_norm[ui];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = f.a[k];
                float rv = a.R[ui];
                if (a.apply) {
                    rv = fmaf(a.bo_prev[d0 + udd], 2.0f * sigmoidf_(a.inj_prev[uc] / (float) HC), rv);
                    a.R_out[ui] = rv;
                }
                g[k][uc][udd] = rv * wn * s_rs[k][uc] * sigmoidf_(acc[k]);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * UPC; idx += THREADS) {
        const int k = idx / UPC, col = idx - k * UPC;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        f.a[k].mixed[b * UPC + col] = s / (float) HC;
    }
}
struct DevState {
    float* part = nullptr;
    float* ssp = nullptr;
    double* partd = nullptr;
    double* sspd = nullptr;
    unsigned* bar = nullptr;
    int max_t = 0;      // 0: off on this card
    bool tried = false;
};
DevState g_dev[64];
using KFn = void (*)(PArgs);
template <bool DP>
KFn kernel_t(int T) {
    switch (T) {
        case 1: return persist_kernel<1, DP>;
        case 2: return persist_kernel<2, DP>;
        case 3: return persist_kernel<3, DP>;
        case 4: return persist_kernel<4, DP>;
        case 5: return persist_kernel<5, DP>;
        case 6: return persist_kernel<6, DP>;
        case 7: return persist_kernel<7, DP>;
        case 8: return persist_kernel<8, DP>;
    }
    return nullptr;
}
bool dp_on() {
    static const bool dp = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) == 3; }();
    return dp;
}
KFn kernel_for(int T) { return dp_on() ? kernel_t<true>(T) : kernel_t<false>(T); }
// s_memrealtime runs at 100 MHz on RDNA: a barrier gives up after 2 s in a read (never in a working run; it only turns a
// hang into a wrong read) and after 50 ms in the start-up check (where a timeout means "not resident here")
#if defined(__CUDACC__)
// clock64() counts SM clocks (~2 GHz on these cards): 2 s a read, 50 ms the start-up check, the same wall times the
// HIP constants give at s_memrealtime's 100 MHz
constexpr unsigned long long kTicksRun = 4000000000ULL, kTicksCheck = 100000000ULL;
#else
constexpr unsigned long long kTicksRun = 200000000ULL, kTicksCheck = 5000000ULL;
#endif
void launch(const FusedGrArgs* a, int n_tok, const DevState& st, cudaStream_t s, unsigned long long ticks) {
    PArgs f;
    for (int t = 0; t < n_tok; ++t) f.a[t] = a[t];
    f.part = st.part; f.ssp = st.ssp; f.bar = st.bar; f.partd = st.partd; f.sspd = st.sspd; f.timeout_ticks = ticks;
    kernel_for(n_tok)<<<NB, THREADS, 0, s>>>(f);
}
bool env_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
}  // namespace hcp
}  // namespace

void fused_gr_persist_init() {
    if (!hcp::env_on()) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || hcp::g_dev[dev].tried) return;
    hcp::DevState& st = hcp::g_dev[dev];
    st.tried = true;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    if (prop.warpSize != 32) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the kernel is written for 32-lane waves "
                             "(this card runs %d)\n", dev, prop.warpSize);
        return;
    }
#if defined(__HIPCC__)
    if (strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: gfx11 / gfx12 have no s_memrealtime for the barrier "
                             "timeout (written and measured for gfx1030; an R9700 saw no gain from it, #2226)\n", dev);
        return;
    }
#endif
    const int mp = prop.multiProcessorCount;   // only for the confirmation line (WGPs on RDNA)
    bool ok = cudaMalloc((void**) &st.part, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &st.ssp, (size_t) kFusedGrMaxT * hcp::NB * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &st.bar, 64 * sizeof(unsigned)) == cudaSuccess &&
              cudaMalloc((void**) &st.partd, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(double)) == cudaSuccess &&
              cudaMalloc((void**) &st.sspd, (size_t) kFusedGrMaxT * hcp::NB * sizeof(double)) == cudaSuccess &&
              cudaMemset(st.bar, 0, 64 * sizeof(unsigned)) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: workspace allocation failed\n", dev);
        return;
    }
    // the check: random weights and inputs with the pending write and the inject rows, against the default read; the
    // persistent read sums in another order, so it is bounded, not bitwise.  Every T is RUN with a 50 ms barrier timeout; a
    // timeout means "not resident here" and larger T keep the default read.  No occupancy API in front of it: it promised
    // more than the card holds on 30 WGPs under HSA_CU_MASK (a hang without the timeout) and less than it holds with
    // the HIP 7.1 runtime (1 block per WGP on 40 WGPs, which turned the read off although it runs resident).
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); };
    const int TM = kFusedGrMaxT;
    constexpr int N = hcp::N, D = hcp::D, LR = hcp::LR;
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf(0.02f * nd(rng));
    for (auto& x : wu) x = bf(0.05f * nd(rng));
    for (auto& x : wi) x = bf(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    cudaMalloc((void**) &dR, R.size() * 4); cudaMalloc((void**) &dbo, bo.size() * 4);
    cudaMalloc((void**) &dinj, inj.size() * 4); cudaMalloc((void**) &dwn, wn.size() * 4);
    cudaMalloc((void**) &dxn, (size_t) TM * D * 4); cudaMalloc((void**) &dlo, (size_t) TM * LR * 4);
    cudaMalloc((void**) &drs, (size_t) TM * HC * 4); cudaMalloc((void**) &dio, (size_t) TM * HC * 4);
    cudaMalloc((void**) &dmix, (size_t) TM * N * 4);
    cudaMalloc((void**) &dwd, wd.size() * 2); cudaMalloc((void**) &dwu, wu.size() * 2); cudaMalloc((void**) &dwi, wi.size() * 2);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    double worst = 0.0;
    int bad_t = 0, timeouts = 0;
    // 0: the read agrees with the default read; 1: a barrier timed out (not resident); 2: wrong or a device error
    auto check = [&](int T) -> int {
        FusedGrArgs a[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            a[t] = FusedGrArgs{};
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi; a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
        }
        std::vector<float> out[2];
        for (int which = 0; which < 2; ++which) {
            cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(dmix, 0xff, (size_t) TM * N * 4);
            cudaMemset(dio, 0xff, (size_t) TM * HC * 4);
            cudaDeviceSynchronize();
            if (which == 0) fused_gr_read_multi(a, T, dxn, nullptr);
            else hcp::launch(a, T, st, nullptr, hcp::kTicksCheck);
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); return 2; }
            if (which == 1) {
                unsigned abort_word = 0;
                cudaMemcpy(&abort_word, st.bar + 48, sizeof abort_word, cudaMemcpyDeviceToHost);
                if (abort_word != 0u) {
                    cudaMemset(st.bar, 0, 64 * sizeof(unsigned));
                    cudaDeviceSynchronize();
                    return 1;
                }
            }
            out[which].resize((size_t) T * (N + HC + D));
            cudaMemcpy(out[which].data(), dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(out[which].data() + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(out[which].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost);
        }
        double mref = 0.0, md = 0.0;
        bool finite = true;
        for (size_t i = 0; i < out[0].size(); ++i) {
            finite = finite && std::isfinite(out[1][i]);
            mref = std::fmax(mref, std::fabs((double) out[0][i]));
            md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
        }
        const double rel = md / (mref > 0 ? mref : 1.0);
        worst = std::fmax(worst, rel);
        return finite && rel < 1e-4 ? 0 : 2;
    };
    int max_t = 0;
    for (int T = 1; T <= kFusedGrMaxT && ok; ++T) {
        const int r = check(T);
        if (r == 1) ++timeouts; else if (r == 2) { bad_t = T; ok = false; }
        if (r != 0) break;
        max_t = T;
    }
    cudaFree(dR); cudaFree(dbo); cudaFree(dinj); cudaFree(dwn); cudaFree(dxn); cudaFree(dlo); cudaFree(drs);
    cudaFree(dio); cudaFree(dmix); cudaFree(dwd); cudaFree(dwu); cudaFree(dwi);
    cudaMemset(st.bar, 0, 64 * sizeof(unsigned));
    cudaDeviceSynchronize();
    cudaGetLastError();
    if (!ok) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the check failed at %d tokens "
                             "(max relative difference %.3g)\n", dev, bad_t, worst);
        return;
    }
    if (max_t == 0) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: 80 blocks are not resident at once on %d "
                             "multiprocessors (the check timed out)\n", dev, mp);
        return;
    }
    st.max_t = max_t;
    std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1: the verifier's hyper-connection read runs as one "
                         "persistent kernel (80 blocks on %d multiprocessors, up to %d tokens; %d token counts timed out in "
                         "the check; checked against the default read, max relative difference %.2g)\n", dev, mp, max_t,
                 timeouts, worst);
}

bool fused_gr_read_persist(const FusedGrArgs* a, int n_tok, void* stream) {
    if (!hcp::env_on() || n_tok < 1) return false;
    int n_embd = 0, hc_lr = 0;
    resolve_gr_geom(a, n_tok, n_embd, hc_lr);
    if (n_embd != hcp::N || hc_lr != hcp::LR) return false;                  // persistent kernel is 2560/320 only
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    const hcp::DevState& st = hcp::g_dev[dev];
    if (n_tok > st.max_t) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;    // STRATA_HC_Q8: the default read
    for (int t = 0; t < n_tok; ++t)
        if (a[t].q8_mixed != nullptr) return false;                         // STRATA_QFUSE: the default read
    hcp::launch(a, n_tok, st, (cudaStream_t) stream, hcp::kTicksRun);
    return true;
}
#else
void fused_gr_persist_init() {}
bool fused_gr_read_persist(const FusedGrArgs*, int, void*) { return false; }
#endif

// ================================ Delayed HC Combine + Gated Shared-Expert Residual Add (6.16) ================
namespace {

__device__ __forceinline__ float gr_rn_mul(float a, float b) {
#if defined(__HIPCC__)
    return a * b;
#else
    return __fmul_rn(a, b);
#endif
}

__device__ __forceinline__ float gr_rn_add(float a, float b) {
#if defined(__HIPCC__)
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

__device__ __forceinline__ float gr_rn_fma(float a, float b, float c) {
#if defined(__HIPCC__)
    return fmaf(a, b, c);
#else
    return __fmaf_rn(a, b, c);
#endif
}

__device__ __forceinline__ float gr_fast_sigmoid_gate(float x) {
#if defined(__HIPCC__)
    return 1.0f / (1.0f + __expf(-x));
#else
    return __fdividef(1.0f, 1.0f + __expf(-x));
#endif
}

template <bool NATIVE_SIG>
__device__ __forceinline__ float gr_inject_weight(float inj, int hc) {
    if constexpr (NATIVE_SIG) {
        const float scaled = gr_rn_fma(1.0f / (float) hc, inj, 0.0f);
        const float sig = 1.0f / (1.0f + expf(-scaled));
        return gr_rn_fma(2.0f, sig, 0.0f);
    } else {
        return 2.0f * sigmoidf_(inj / (float) hc);
    }
}

__device__ __forceinline__ float gr_combine_routed_shared(float r, float sh, float g, bool has_gate) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float term = has_gate ? gr_rn_mul(sh, g) : sh;
    return gr_rn_add(r, term);
}

template <int HC_FIXED, bool HAS_SHARED, bool HAS_GATE, bool GATE_IS_LOGIT, bool NATIVE_SIG, bool STORE_COMBINED>
__global__ void __launch_bounds__(128) fused_gr_write_combine_vec4_kernel(
    const float4* __restrict__ R, float4* __restrict__ R_out,
    const float4* __restrict__ routed, const float* __restrict__ inject,
    const float4* __restrict__ shared_out, const float* __restrict__ shared_gate,
    float4* __restrict__ combined_out, int n4, int64_t r_stride4, int64_t b_stride4,
    int64_t s_stride4, int64_t i_stride) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= n4) return;
    const int64_t t = (int64_t) blockIdx.y;

    float4 y = routed[t * b_stride4 + d4];
    if constexpr (HAS_SHARED) {
        const float4 s = shared_out[t * s_stride4 + d4];
        float g = 1.0f;
        if constexpr (HAS_GATE) {
            const float raw_g = __ldg(shared_gate + t);
            g = GATE_IS_LOGIT ? gr_fast_sigmoid_gate(raw_g) : raw_g;
        }
        y.x = gr_combine_routed_shared(y.x, s.x, g, HAS_GATE);
        y.y = gr_combine_routed_shared(y.y, s.y, g, HAS_GATE);
        y.z = gr_combine_routed_shared(y.z, s.z, g, HAS_GATE);
        y.w = gr_combine_routed_shared(y.w, s.w, g, HAS_GATE);
    }
    if constexpr (STORE_COMBINED) {
        combined_out[t * b_stride4 + d4] = y;
    }

    const float* inj_t = inject + t * i_stride;
    const float4* R_t = R + t * r_stride4;
    float4* Ro_t = R_out + t * r_stride4;
#pragma unroll
    for (int c = 0; c < HC_FIXED; ++c) {
        const float gw = gr_inject_weight<NATIVE_SIG>(__ldg(inj_t + c), HC_FIXED);
        const int64_t off = (int64_t) c * n4 + d4;
        const float4 rv = R_t[off];
        float4 out;
        out.x = gr_rn_fma(y.x, gw, rv.x);
        out.y = gr_rn_fma(y.y, gw, rv.y);
        out.z = gr_rn_fma(y.z, gw, rv.z);
        out.w = gr_rn_fma(y.w, gw, rv.w);
        Ro_t[off] = out;
    }
}

template <bool NATIVE_SIG>
__global__ void __launch_bounds__(256) fused_gr_write_combine_scalar_kernel(
    const float* __restrict__ R, float* __restrict__ R_out,
    const float* __restrict__ routed, const float* __restrict__ inject,
    const float* __restrict__ shared_out, const float* __restrict__ shared_gate,
    float* __restrict__ combined_out, int n_embd, int hc, int64_t r_stride,
    int64_t b_stride, int64_t s_stride, int64_t i_stride, bool gate_is_logit) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    const int64_t t = (int64_t) blockIdx.y;

    float y = routed[t * b_stride + d];
    if (shared_out != nullptr) {
        const float s = shared_out[t * s_stride + d];
        const bool has_gate = shared_gate != nullptr;
        float g = 1.0f;
        if (has_gate) {
            const float raw_g = __ldg(shared_gate + t);
            g = gate_is_logit ? gr_fast_sigmoid_gate(raw_g) : raw_g;
        }
        y = gr_combine_routed_shared(y, s, g, has_gate);
    }
    if (combined_out != nullptr) {
        combined_out[t * b_stride + d] = y;
    }

    const float* inj_t = inject + t * i_stride;
    const float* R_t = R + t * r_stride;
    float* Ro_t = R_out + t * r_stride;
    for (int c = 0; c < hc; ++c) {
        const float gw = gr_inject_weight<NATIVE_SIG>(__ldg(inj_t + c), hc);
        const int64_t off = (int64_t) c * n_embd + d;
        Ro_t[off] = gr_rn_fma(y, gw, R_t[off]);
    }
}

template <bool NATIVE_SIG, bool STORE_COMBINED>
void launch_write_combine_vec4_impl(const FusedGrWriteArgs& a, int n4, int64_t r_s4, int64_t b_s4,
                                    int64_t s_s4, int64_t i_s, cudaStream_t st) {
    const dim3 grid((unsigned) ((n4 + 127) / 128), (unsigned) a.n_tok);
    const auto* R4 = reinterpret_cast<const float4*>(a.R);
    auto* Ro4 = reinterpret_cast<float4*>(a.R_out);
    const auto* ro4 = reinterpret_cast<const float4*>(a.routed);
    const auto* sh4 = reinterpret_cast<const float4*>(a.shared_out);
    auto* co4 = reinterpret_cast<float4*>(a.combined_out);

    if (a.shared_out == nullptr) {
        fused_gr_write_combine_vec4_kernel<HC, false, false, false, NATIVE_SIG, STORE_COMBINED>
            <<<grid, 128, 0, st>>>(R4, Ro4, ro4, a.inject, nullptr, nullptr, co4, n4, r_s4, b_s4, s_s4, i_s);
    } else if (a.shared_gate == nullptr) {
        fused_gr_write_combine_vec4_kernel<HC, true, false, false, NATIVE_SIG, STORE_COMBINED>
            <<<grid, 128, 0, st>>>(R4, Ro4, ro4, a.inject, sh4, nullptr, co4, n4, r_s4, b_s4, s_s4, i_s);
    } else if (a.shared_gate_is_logit) {
        fused_gr_write_combine_vec4_kernel<HC, true, true, true, NATIVE_SIG, STORE_COMBINED>
            <<<grid, 128, 0, st>>>(R4, Ro4, ro4, a.inject, sh4, a.shared_gate, co4, n4, r_s4, b_s4, s_s4, i_s);
    } else {
        fused_gr_write_combine_vec4_kernel<HC, true, true, false, NATIVE_SIG, STORE_COMBINED>
            <<<grid, 128, 0, st>>>(R4, Ro4, ro4, a.inject, sh4, a.shared_gate, co4, n4, r_s4, b_s4, s_s4, i_s);
    }
}

}  // namespace

bool fused_gr_delayed_combine_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DELAYED_HC_COMBINE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void fused_gr_write_combine(const FusedGrWriteArgs& a, void* stream) {
    if (a.n_tok <= 0) return;
    const int n_embd = a.n_embd > 0 ? a.n_embd : 2560;
    const int hc = a.hc > 0 ? a.hc : HC;
    if (!a.R || !a.R_out || !a.routed || !a.inject || n_embd <= 0 || hc <= 0) {
        std::fprintf(stderr, "fused_gr_write_combine: invalid arguments (R/R_out/routed/inject/dims)\n");
        std::exit(1);
    }
    const int64_t r_stride = a.r_stride > 0 ? a.r_stride : (int64_t) hc * n_embd;
    const int64_t b_stride = a.b_stride > 0 ? a.b_stride : (int64_t) n_embd;
    const int64_t s_stride = a.s_stride > 0 ? a.s_stride : (int64_t) n_embd;
    const int64_t i_stride = a.i_stride > 0 ? a.i_stride : (int64_t) hc;

    const bool aligned16 = (((uintptr_t) a.R | (uintptr_t) a.R_out | (uintptr_t) a.routed |
                             (uintptr_t) a.shared_out | (uintptr_t) a.combined_out) & 15u) == 0;
    const bool vec4_ok = (hc == HC) && ((n_embd & 3) == 0) && ((r_stride & 3) == 0) &&
                         ((b_stride & 3) == 0) && ((s_stride & 3) == 0) && aligned16;
    cudaStream_t st = (cudaStream_t) stream;
    if (vec4_ok) {
        const int n4 = n_embd >> 2;
        const int64_t r_s4 = r_stride >> 2, b_s4 = b_stride >> 2, s_s4 = s_stride >> 2;
        if (a.native_inject_sigmoid) {
            if (a.combined_out != nullptr)
                launch_write_combine_vec4_impl<true, true>(a, n4, r_s4, b_s4, s_s4, i_stride, st);
            else
                launch_write_combine_vec4_impl<true, false>(a, n4, r_s4, b_s4, s_s4, i_stride, st);
        } else {
            if (a.combined_out != nullptr)
                launch_write_combine_vec4_impl<false, true>(a, n4, r_s4, b_s4, s_s4, i_stride, st);
            else
                launch_write_combine_vec4_impl<false, false>(a, n4, r_s4, b_s4, s_s4, i_stride, st);
        }
    } else {
        const dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) a.n_tok);
        if (a.native_inject_sigmoid) {
            fused_gr_write_combine_scalar_kernel<true><<<grid, 256, 0, st>>>(
                a.R, a.R_out, a.routed, a.inject, a.shared_out, a.shared_gate, a.combined_out,
                n_embd, hc, r_stride, b_stride, s_stride, i_stride, a.shared_gate_is_logit);
        } else {
            fused_gr_write_combine_scalar_kernel<false><<<grid, 256, 0, st>>>(
                a.R, a.R_out, a.routed, a.inject, a.shared_out, a.shared_gate, a.combined_out,
                n_embd, hc, r_stride, b_stride, s_stride, i_stride, a.shared_gate_is_logit);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_write_combine: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void fused_gr_write_combine(const float* R, const float* routed, const float* inject, float* R_out,
                            int n_embd, int hc, int n_tok, void* stream,
                            const float* shared_out, const float* shared_gate, float* combined_out) {
    FusedGrWriteArgs a;
    a.R = R;
    a.R_out = R_out;
    a.routed = routed;
    a.inject = inject;
    a.shared_out = shared_out;
    a.shared_gate = shared_gate;
    a.combined_out = combined_out;
    a.n_embd = n_embd;
    a.hc = hc;
    a.n_tok = n_tok;
    fused_gr_write_combine(a, stream);
}

}  // namespace strata::kernels




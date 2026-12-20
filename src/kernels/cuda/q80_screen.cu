// src/kernels/cuda/q80_screen.cu - 2-bit proxy head screener for Q8_0 heads (N = 2048 and N = 2560).
//
// Built with --use_fast_math (matching native_mmvq.cu) so Stage 2's exact Q8_0 dot product produces strictly 0-ULP
// bitwise-identical logits to native_q8_0_mmvq.  Written for zero register spills (STACK 0, LOCAL 0) on sm_86, sm_89,
// and sm_120:
//   - Pack kernel uses 1 warp per 32-weight Q8_0 block (1 scalar float per lane, zero per-thread arrays).
//   - Stage 1 streams 1 uint4 weight + 1 uint32_t scale pair at a time with compile-time column indexing.
//   - Stage 2 computes the exact Q8_0 dot product in-place in registers (no Q80Row struct arrays) and performs the
//     64-bit radix select histogram scan directly from shared memory (no local b[8] array).
#include "slender/kernels/q80_screen.hpp"

#include "slender/kernels/dp4a.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/platform/slender_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace slender::kernels {
namespace {

constexpr int kTopPer = 8;      // candidates emitted per 32-row tile and column in Stage 1
constexpr int kS2Splits = 16;   // CTAs per column for parallel Stage 2 exact rescore (16 * ncols CTAs)

inline size_t screen_cand_bytes(int64_t n_rows, int ncols) {
    return (size_t) ((n_rows + 31) / 32) * (size_t) kTopPer * (size_t) ncols * sizeof(float2);
}

inline size_t screen_par_scratch_bytes(int ncols) {
    // Per column: cand_ids[512] (2048 B) + cand_scores[512] (2048 B) + cand_count (padded to 64 B) = 4160 B.
    return (size_t) ncols * ((size_t) kQ80ScreenMaxCand * sizeof(int32_t) +
                             (size_t) kQ80ScreenMaxCand * sizeof(float) + 64u);
}

bool df2_screen_par_on() {
    static const bool on = [] {
        const char* e = slender::env_get("DF2_SCREEN_PAR");
        if (e == nullptr) return true;
        return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' || !slender::env_truthy(e));
    }();
    return on;
}

struct Q80B {
    __half d;
    int8_t qs[32];
};

struct Q81B {
    half2 ds;
    int8_t qs[32];
};

static_assert(sizeof(Q80B) == 34 && sizeof(Q81B) == 36, "GGML Q8_0 / Q8_1 block sizes");

__host__ __device__ inline int64_t screen_tiles(int64_t n_rows) { return (n_rows + 31) / 32; }
__host__ __device__ constexpr int screen_nw4(int n_in) { return n_in / 64; }

inline size_t screen_payload_bytes(int64_t n_rows, int n_in) {
    return (size_t) screen_tiles(n_rows) * (size_t) screen_nw4(n_in) * 32u * 16u;
}

inline size_t screen_total_bytes(int64_t n_rows, int n_in) {
    return (size_t) screen_tiles(n_rows) * (size_t) screen_nw4(n_in) * 32u * (16u + 4u);
}

inline uint16_t* screen_scales(void* screen, int64_t n_rows, int n_in) {
    return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(screen) + screen_payload_bytes(n_rows, n_in));
}

inline const uint32_t* screen_scales_u32(const void* screen, int64_t n_rows, int n_in) {
    return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(screen) + screen_payload_bytes(n_rows, n_in));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

#if defined(__HIPCC__)
template <typename T>
__device__ __forceinline__ T ld_stream(const T* p) { return *p; }
template <typename T>
__device__ __forceinline__ T ld_global(const T* p) { return *p; }
#else
template <typename T>
__device__ __forceinline__ T ld_stream(const T* p) { return __ldcs(p); }
template <typename T>
__device__ __forceinline__ T ld_global(const T* p) { return __ldcg(p); }
#endif

// 2-byte aligned 32-bit load from a GGML Q8_0 block's qs[32].
__device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// Level (0..3) of weight w at uniform 2-bit step sh (centered at -1.5, -0.5, +0.5, +1.5).
__device__ __forceinline__ int q2_level(float w, float sh) {
    return min(3, max(0, (int) floorf(w / sh + 2.0f)));
}

// Bit-exact 4+2+2 in-place bit-plane recombine (matches q80_bitplane_head.cu:recombine_q8x4_422).
__device__ __forceinline__ int q80_recombine_422(uint16_t hp, uint8_t mp, uint8_t lp) {
    const uint32_t h = ((uint32_t) (hp & 0x000Fu) << 4) |
                       ((uint32_t) (hp & 0x00F0u) << 8) |
                       ((uint32_t) (hp & 0x0F00u) << 12) |
                       ((uint32_t) (hp & 0xF000u) << 16);
    const uint32_t m = ((uint32_t) (mp & 0x03u) << 2) |
                       ((uint32_t) (mp & 0x0Cu) << 8) |
                       ((uint32_t) (mp & 0x30u) << 14) |
                       ((uint32_t) (mp & 0xC0u) << 20);
    const uint32_t l = (uint32_t) (lp & 0x03u) |
                       ((uint32_t) (lp & 0x0Cu) << 6) |
                       ((uint32_t) (lp & 0x30u) << 12) |
                       ((uint32_t) (lp & 0xC0u) << 18);
    return (int) (h | m | l);
}

template <int NB>
__device__ __forceinline__ float q80_bp_load_d(const uint8_t* __restrict__ bp, int64_t n_vocab, int wr, int b) {
    const int n_full = (int) (n_vocab >> 4);
    const int tile = wr >> 4;
    const int rit = wr & 15;
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(bp + (size_t) n_vocab * NB * 16u);
    uint16_t db;
    if (tile < n_full) {
        const size_t tb = (size_t) tile * NB + b;
        db = d_base[tb * 16u + (size_t) rit];
    } else {
        const uint16_t* tail_d = d_base + (size_t) n_full * NB * 16u;
        db = tail_d[(size_t) rit * NB + b];
    }
    return __half2float(__ushort_as_half(db));
}

template <int NB>
__device__ __forceinline__ int q80_bp_load_word(const uint8_t* __restrict__ bp, int64_t n_vocab, int wr, int b,
                                                int widx) {
    const int n_full = (int) (n_vocab >> 4);
    const int tile = wr >> 4;
    const int rit = wr & 15;
    const int tig = widx & 3;
    const int hi_half = widx >> 2;
    const uint8_t* mid2_base = bp + (size_t) n_vocab * NB * 18u;
    const uint8_t* lo2_base = bp + (size_t) n_vocab * NB * 26u;
    if (tile < n_full) {
        const size_t tb = (size_t) tile * NB + b;
        const int g = rit & 7;
        const int is_r1 = (rit >> 3) & 1;
        const int lane_bp = (g << 2) | tig;
        const uint2 hp_u2 = reinterpret_cast<const uint2*>(bp)[tb * 32u + (size_t) lane_bp];
        const uint32_t hw = hi_half ? hp_u2.y : hp_u2.x;
        const uint16_t hp = (uint16_t) (is_r1 ? (hw >> 16) : (hw & 0xffffu));
        const int shift = 8 * (2 * hi_half + is_r1);
        const uint32_t mw = reinterpret_cast<const uint32_t*>(mid2_base)[tb * 32u + (size_t) lane_bp];
        const uint32_t lw = reinterpret_cast<const uint32_t*>(lo2_base)[tb * 32u + (size_t) lane_bp];
        return q80_recombine_422(hp, (uint8_t) ((mw >> shift) & 0xffu), (uint8_t) ((lw >> shift) & 0xffu));
    }
    const size_t idx = (size_t) rit * NB + b;
    const uint32_t* tail_hi4 = reinterpret_cast<const uint32_t*>(bp + (size_t) n_full * NB * 256u);
    const uint16_t* tail_mid2 = reinterpret_cast<const uint16_t*>(mid2_base + (size_t) n_full * NB * 128u);
    const uint16_t* tail_lo2 = reinterpret_cast<const uint16_t*>(lo2_base + (size_t) n_full * NB * 128u);
    const uint32_t hw = tail_hi4[idx * 4u + (size_t) tig];
    const uint16_t mw = tail_mid2[idx * 4u + (size_t) tig];
    const uint16_t lw = tail_lo2[idx * 4u + (size_t) tig];
    const uint16_t hp = (uint16_t) (hi_half ? (hw >> 16) : (hw & 0xffffu));
    const uint8_t mp = (uint8_t) (hi_half ? (mw >> 8) : (mw & 0xffu));
    const uint8_t lp = (uint8_t) (hi_half ? (lw >> 8) : (lw & 0xffu));
    return q80_recombine_422(hp, mp, lp);
}

// ---- Pack kernel: 1 warp (32 lanes) per 32-weight Q8_0 block, 4 warps (128 threads) per CTA.
// Supports both standard GGML Q8_0 and 4+2+2 in-place bit-plane heads, plus optional idx_map & partial row range.
// Each lane holds 1 scalar weight in registers -> 0 local arrays, 0 B stack, 0 spills on all sm_*.
template <int N_IN, bool BP_INPLACE>
__global__ void __launch_bounds__(128) q80_screen_pack_kernel(const uint8_t* __restrict__ head_bytes,
                                                              const int32_t* __restrict__ idx_map, int64_t row0,
                                                              int64_t n_pack, int64_t n_vocab, uint4* __restrict__ wq,
                                                              uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    constexpr int kNw4 = screen_nw4(N_IN);
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t blk_id = (int64_t) blockIdx.x * 4 + warp_in_blk;
    if (blk_id >= n_pack * NB) return;

    const int64_t row = row0 + blk_id / NB;
    const int g = (int) (blk_id % NB);
    const int tile = (int) (row >> 5);
    const int rlane = (int) (row & 31);
    const int w4 = g >> 1;
    const int h = g & 1;
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + (((size_t) tile * kNw4 + w4) * 32 + rlane) * 4 + 2 * h;
    uint16_t* sd = sc + (((size_t) tile * kNw4 + w4) * 32 + rlane) * 2 + h;

    const int32_t wr = idx_map != nullptr ? idx_map[row] : (int32_t) row;
    if (wr < 0 || (int64_t) wr >= n_vocab) {
        if (lane == 0) {
            wd[0] = 0u;
            wd[1] = 0u;
            *sd = __half_as_ushort(__float2half(0.0f));
        }
        return;
    }

    float w;
    if constexpr (BP_INPLACE) {
        const float d = q80_bp_load_d<NB>(head_bytes, n_vocab, wr, g);
        const int q4 = q80_bp_load_word<NB>(head_bytes, n_vocab, wr, g, lane >> 2);
        const int8_t qi = (int8_t) ((q4 >> (8 * (lane & 3))) & 0xff);
        w = d * (float) qi;
    } else {
        const Q80B* b = reinterpret_cast<const Q80B*>(head_bytes) + (size_t) wr * NB + g;
        w = __half2float(b->d) * (float) b->qs[lane];
    }

    const float amax_raw = warp_max(fabsf(w));
    if (amax_raw == 0.0f) {
        if (lane == 0) {
            wd[0] = 0u;
            wd[1] = 0u;
            *sd = __half_as_ushort(__float2half(0.0f));
        }
        return;
    }

    const float amax = fmaxf(amax_raw, 1e-9f);
    float best_s = amax / 1.5f;
    float best_e = INFINITY;
#pragma unroll
    for (int t = 0; t < 6; ++t) {
        const float s = (amax / 1.5f) * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        const float r = ((float) q2_level(w, sh) - 1.5f) * sh - w;
        const float e = warp_sum(r * r);
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }

    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    const int lv = q2_level(w, sh);
    const float recon = ((float) lv - 1.5f) * sh;
    const float ww = warp_sum(w * w);
    const float wr_dot = warp_sum(w * recon);
    if (wr_dot > 0.0f) hs = __float2half(sh * sqrtf(ww / wr_dot));

    // Pack 32 two-bit levels into 2 uint32 words (lanes 0..15 -> wd[0], lanes 16..31 -> wd[1]).
    // Within each 16-weight half: lane l1 = 4 * ii + bb goes to bit (8 * bb + 2 * ii).
    const int l1 = lane & 15;
    const int ii = l1 >> 2;
    const int bb = l1 & 3;
    uint32_t word = (uint32_t) lv << (8 * bb + 2 * ii);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) word |= __shfl_xor_sync(0xffffffffu, word, o);
    const uint32_t word1 = __shfl_sync(0xffffffffu, word, 16);
    if (lane == 0) {
        wd[0] = word;
        wd[1] = word1;
        *sd = __half_as_ushort(hs);
    }
}

// ---- Q8S Pack kernel: 1 warp (32 lanes) per 32-weight split Q8_0 block (wq_s[n_rows, N_IN], wd_s[n_rows, N_IN/32]).
// Zero per-thread arrays -> 0 B stack, 0 B local, 0 spills on all sm_*.
template <int N_IN>
__global__ void __launch_bounds__(128) q8s_screen_pack_kernel(const int8_t* __restrict__ wq_s,
                                                              const uint16_t* __restrict__ wd_s, int64_t n_rows,
                                                              uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    constexpr int kNw4 = screen_nw4(N_IN);
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t blk_id = (int64_t) blockIdx.x * 4 + warp_in_blk;
    if (blk_id >= n_rows * NB) return;

    const int64_t row = blk_id / NB;
    const int g = (int) (blk_id % NB);
    const int tile = (int) (row >> 5);
    const int rlane = (int) (row & 31);
    const int w4 = g >> 1;
    const int h = g & 1;
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + (((size_t) tile * kNw4 + w4) * 32 + rlane) * 4 + 2 * h;
    uint16_t* sd = sc + (((size_t) tile * kNw4 + w4) * 32 + rlane) * 2 + h;

    const float d = __half2float(__ushort_as_half(wd_s[(size_t) row * NB + g]));
    const int8_t qi = wq_s[(size_t) row * N_IN + g * 32 + lane];
    const float w = d * (float) qi;

    const float amax_raw = warp_max(fabsf(w));
    if (amax_raw == 0.0f) {
        if (lane == 0) {
            wd[0] = 0u;
            wd[1] = 0u;
            *sd = __half_as_ushort(__float2half(0.0f));
        }
        return;
    }

    const float amax = fmaxf(amax_raw, 1e-9f);
    float best_s = amax / 1.5f;
    float best_e = INFINITY;
#pragma unroll
    for (int t = 0; t < 6; ++t) {
        const float s = (amax / 1.5f) * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        const float r = ((float) q2_level(w, sh) - 1.5f) * sh - w;
        const float e = warp_sum(r * r);
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }

    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    const int lv = q2_level(w, sh);
    const float recon = ((float) lv - 1.5f) * sh;
    const float ww = warp_sum(w * w);
    const float wr_dot = warp_sum(w * recon);
    if (wr_dot > 0.0f) hs = __float2half(sh * sqrtf(ww / wr_dot));

    const int l1 = lane & 15;
    const int ii = l1 >> 2;
    const int bb = l1 & 3;
    uint32_t word = (uint32_t) lv << (8 * bb + 2 * ii);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) word |= __shfl_xor_sync(0xffffffffu, word, o);
    const uint32_t word1 = __shfl_sync(0xffffffffu, word, 16);
    if (lane == 0) {
        wd[0] = word;
        wd[1] = word1;
        *sd = __half_as_ushort(hs);
    }
}

// ---- Stage 1: scan all tiles (32 rows per CTA) across nc (1..NC_MAX) Q8_1 columns in 1 kernel launch.
// Four warps split the N_IN reduction axis; lane = row within the tile.  Streams 1 uint4 + 1 scale pair per step
// to keep register pressure low (~30-44 regs) with 0 B stack/local on sm_86, sm_89, sm_120.
template <int N_IN, int NC_MAX>
__global__ void __launch_bounds__(128) q80_screen_score_cols_kernel(const uint4* __restrict__ wq,
                                                                    const uint32_t* __restrict__ sc,
                                                                    const Q81B* x_, int nc, int n_rows,
                                                                    int64_t n_tiles, const int32_t* __restrict__ idx_map,
                                                                    float2* cand_) {
    constexpr int kNw4 = screen_nw4(N_IN);
    constexpr int NW = kNw4 / 4;
    constexpr int NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128, "N_IN must be a multiple of 256 with NB <= 128");

    const Q81B* SLENDER_PDL_RESTRICT x = x_;
    float2* SLENDER_PDL_RESTRICT cand = cand_;

    __shared__ __align__(16) int xi[NC_MAX][N_IN / 4];
    __shared__ float xs[NC_MAX][NB];
    __shared__ float xdd[NC_MAX][NB];
    __shared__ float red[4][NC_MAX][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = (int) blockIdx.x;
    const size_t base = ((size_t) tile * kNw4 + (size_t) warp * NW) * 32 + lane;

    // Prefetch only step 0 before pdl_wait() (5 regs) so weights overlap the producer on sm_90+ without reg bloat.
    uint4 w_first = ld_stream(wq + base);
    uint32_t s_first = ld_stream(sc + base);
    pdl_wait();

    for (int i = tid; i < nc * (N_IN / 4); i += 128) {
        const int c = i / (N_IN / 4);
        const int e = i % (N_IN / 4);
        xi[c][e] = reinterpret_cast<const int*>(x[(size_t) c * NB + (e >> 3)].qs)[e & 7];
    }
    for (int i = tid; i < nc * NB; i += 128) {
        const int c = i / NB;
        const int b = i % NB;
        const int* q = reinterpret_cast<const int*>(x[(size_t) c * NB + b].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = SLENDER_DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[(size_t) c * NB + b].ds);
        xdd[c][b] = d8;
        xs[c][b] = d8 * (float) sum;
    }
    __syncthreads();

    float acc[NC_MAX];
#pragma unroll
    for (int c = 0; c < NC_MAX; ++c) acc[c] = 0.0f;

#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const uint4 wj = (j == 0) ? w_first : ld_stream(wq + base + (size_t) j * 32);
        const uint32_t sj = (j == 0) ? s_first : ld_stream(sc + base + (size_t) j * 32);
        const int w4 = warp * NW + j;

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            const uint32_t v0 = (h == 0) ? wj.x : wj.z;
            const uint32_t v1 = (h == 0) ? wj.y : wj.w;
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (sj >> 16) : (sj & 0xffffu))));
            const int m00 = (int) (v0 & 0x03030303u);
            const int m01 = (int) ((v0 >> 2) & 0x03030303u);
            const int m02 = (int) ((v0 >> 4) & 0x03030303u);
            const int m03 = (int) ((v0 >> 6) & 0x03030303u);
            const int m10 = (int) (v1 & 0x03030303u);
            const int m11 = (int) ((v1 >> 2) & 0x03030303u);
            const int m12 = (int) ((v1 >> 4) & 0x03030303u);
            const int m13 = (int) ((v1 >> 6) & 0x03030303u);
#pragma unroll
            for (int c = 0; c < NC_MAX; ++c) {
                if (c < nc) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&xi[c][g * 8]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&xi[c][g * 8 + 4]);
                    int P = SLENDER_DP4A(m00, x0.x, 0);
                    P = SLENDER_DP4A(m01, x0.y, P);
                    P = SLENDER_DP4A(m02, x0.z, P);
                    P = SLENDER_DP4A(m03, x0.w, P);
                    P = SLENDER_DP4A(m10, x1.x, P);
                    P = SLENDER_DP4A(m11, x1.y, P);
                    P = SLENDER_DP4A(m12, x1.z, P);
                    P = SLENDER_DP4A(m13, x1.w, P);
                    acc[c] = fmaf(sg, xdd[c][g] * (float) P - 1.5f * xs[c][g], acc[c]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NC_MAX; ++c) red[warp][c][lane] = acc[c];
    __syncthreads();

    const int row = tile * 32 + lane;
    const bool row_valid = row < n_rows && (idx_map == nullptr || idx_map[row] >= 0);
    const float ninf = __int_as_float(0xff800000);
    for (int c = warp; c < nc; c += 4) {
        float v = red[0][c][lane] + red[1][c][lane] + red[2][c][lane] + red[3][c][lane];
        if (!row_valid) v = ninf;
        float2* out = cand + ((size_t) c * n_tiles + tile) * kTopPer;
#pragma unroll
        for (int k = 0; k < kTopPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) out[k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = ninf;
        }
    }
    pdl_trigger();
}

// ---- Exact Q8_0 row dot product matching native_mmvq.cu (native_small_mmvq_kernel<Q80Block, 8, false>) bit-for-bit.
// Supports both standard GGML Q8_0 and 4+2+2 in-place bit-plane layouts (0-ULP bitwise identical).
// Evaluated directly in 4 scalar accumulators -> zero local arrays, zero spills on sm_86, sm_89, sm_120.
template <int NB, bool BP_INPLACE>
__device__ __forceinline__ float q80_row_dot_exact(const uint8_t* __restrict__ head_bytes, int64_t n_vocab, int wr,
                                                   const int4* __restrict__ xe, int lane) {
    constexpr int NP = (NB + 31) / 32;
    const int kqs = 2 * (lane & 3);
    const int ldiv = lane >> 2;
    const int lmod = lane & 3;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    auto block_dot = [&](int b, float& acc) {
        if (b >= NB) return;
        const int4 e = xe[b * 4 + lmod];
        int w0, w1;
        float d;
        if constexpr (BP_INPLACE) {
            d = q80_bp_load_d<NB>(head_bytes, n_vocab, wr, b);
            w0 = q80_bp_load_word<NB>(head_bytes, n_vocab, wr, b, kqs);
            w1 = q80_bp_load_word<NB>(head_bytes, n_vocab, wr, b, kqs + 1);
        } else {
            const Q80B* blk = reinterpret_cast<const Q80B*>(head_bytes) + (size_t) wr * NB + b;
            d = __half2float(blk->d);
            w0 = q80_word(blk->qs, kqs);
            w1 = q80_word(blk->qs, kqs + 1);
        }
        int sumi = SLENDER_DP4A(w0, e.x, 0);
        sumi = SLENDER_DP4A(w1, e.y, sumi);
        acc += d * __int_as_float(e.z) * (float) sumi;
    };
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        block_dot(ldiv + 32 * p, s0);
        block_dot(8 + ldiv + 32 * p, s1);
        block_dot(16 + ldiv + 32 * p, s2);
        block_dot(24 + ldiv + 32 * p, s3);
    }
    const float t = ((s0 + s1) + s2) + s3;
    return warp_sum(t);
}

// ---- Exact aligned Q8S row dot product matching src/split/src/dense.cuh (q8s_block) 0-ULP bit-for-bit.
// Each lane handles 16 columns per step (c = lane*16, lane*16 + 512, ...), accumulating via fmaf(dw * da, (float)s, acc)
// followed by warp_sum(acc). Zero local arrays -> STACK 0 / LOCAL 0.
template <int N_IN>
__device__ __forceinline__ float q8s_row_dot_exact(const int8_t* __restrict__ wq_s, const uint16_t* __restrict__ wd_s,
                                                   int row, const int4* __restrict__ xq16, const float* __restrict__ xd,
                                                   int lane) {
    constexpr int NB = N_IN / 32;
    const int8_t* qr = wq_s + (size_t) row * N_IN;
    const uint16_t* dr = wd_s + (size_t) row * NB;
    float acc = 0.0f;
#pragma unroll
    for (int c = lane * 16; c < N_IN; c += 512) {
        const int b = c >> 5;
        const int h = c >> 4;
#if defined(__HIPCC__)
        const int4 w = *reinterpret_cast<const int4*>(qr + c);
        const float dw = __half2float(__ushort_as_half(dr[b]));
#else
        const int4 w = __ldg(reinterpret_cast<const int4*>(qr + c));
        const float dw = __half2float(__ushort_as_half(__ldg(dr + b)));
#endif
        const int4 a = xq16[h];
        const float da = xd[b];
        int s = SLENDER_DP4A(w.x, a.x, 0);
        s = SLENDER_DP4A(w.y, a.y, s);
        s = SLENDER_DP4A(w.z, a.z, s);
        s = SLENDER_DP4A(w.w, a.w, s);
        acc = fmaf(dw * da, (float) s, acc);
    }
    return warp_sum(acc);
}

// Order-preserving 64-bit key: approximate score descending, tie-breaking to lower row index.
// Distinct rows always produce strictly distinct keys.
__device__ __forceinline__ unsigned long long cand_key(float2 c) {
    const unsigned u = __float_as_uint(c.x);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) __float_as_int(c.y));
}

struct TopShared {
    int list[kQ80ScreenMaxCand];
    float ex[kQ80ScreenMaxCand];
    int hist[256];
    unsigned long long want;
    int cnt;
    int need;
};

// ---- Stage 2: per column (1 block of 512 threads), select the exact top `k_cand` candidates by 2-bit score
// (scale-invariant 64-bit radix select), evaluate the exact Q8_0 dot product on every selected row, and emit
// the exact top-`k` sorted descending (ties to lower row index) into out_tok / out_val.
template <int N_IN, bool BP_INPLACE>
__global__ void __launch_bounds__(512) q80_screen_topk_kernel(const uint8_t* __restrict__ head_bytes, const Q81B* x_,
                                                              int n_rows, int64_t n_tiles, int64_t n_vocab,
                                                              const float2* cand_all_, int k, int k_cand,
                                                              const int32_t* __restrict__ idx_map, int mapped_head,
                                                              float* out_val_, int32_t* out_tok_) {
    constexpr int NB = N_IN / 32;
    const Q81B* SLENDER_PDL_RESTRICT x = x_;
    const float2* SLENDER_PDL_RESTRICT cand_all = cand_all_;
    float* SLENDER_PDL_RESTRICT out_val = out_val_;
    int32_t* SLENDER_PDL_RESTRICT out_tok = out_tok_;

    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ TopShared f;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) col * n_tiles * kTopPer;
    const Q81B* xc = x + (size_t) col * NB;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();

    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += 512) {
        const Q81B* blk = xc + (i >> 2);
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i & 3);
        const half2 ds_val = blk->ds;
        xe[i] = make_int4(q8[0], q8[1], __float_as_int(__low2float(ds_val)), 0);
    }
    __syncthreads();

    const int nc = (int) (n_tiles * kTopPer);
    const int last_rows = n_rows - (int) ((n_tiles - 1) * 32);
    const int valid_total = (int) ((n_tiles - 1) * kTopPer) + (last_rows < kTopPer ? last_rows : kTopPer);

    if (valid_total <= k_cand) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = ld_global(&cand[i]);
            if (c.x > ninf) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < k_cand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    } else {
        // Scale-invariant exact top-k_cand selection via 8-pass MSB-first radix select over 64-bit cand_key.
        if (tid == 0) {
            f.want = 0ull;
            f.need = k_cand;
        }
        unsigned long long mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) f.hist[tid] = 0;
            __syncthreads();
            const unsigned long long want = f.want;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = ld_global(&cand[i]);
                if (!(c.x > ninf)) continue;
                const unsigned long long key = cand_key(c);
                if ((key & mask) == want) atomicAdd(&f.hist[(int) ((key >> shift) & 255u)], 1);
            }
            __syncthreads();
            if (warp == 0) {
                int sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) sum += f.hist[255 - 8 * lane - j];
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += v;
                }
                const int need = f.need;
                const int excl = incl - sum;
                if (excl < need && incl >= need) {
                    int a = excl;
                    int j = 0;
                    for (; j < 7; ++j) {
                        const int cj = f.hist[255 - 8 * lane - j];
                        if (a + cj >= need) break;
                        a += cj;
                    }
                    f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                    f.need = need - a;
                }
            }
            mask |= 255ull << shift;
            __syncthreads();
        }
        const unsigned long long kth = f.want;
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = ld_global(&cand[i]);
            if (c.x > ninf && cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < k_cand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    }

    const int n = f.cnt < k_cand ? f.cnt : k_cand;
    for (int c = warp; c < n; c += 16) {
        const int r = f.list[c];
        const int wr = (mapped_head && idx_map != nullptr) ? idx_map[r] : r;
        float y = ninf;
        if (wr >= 0 && (int64_t) wr < n_vocab) {
            y = q80_row_dot_exact<NB, BP_INPLACE>(head_bytes, n_vocab, wr, xe, lane);
        }
        if (lane == 0) f.ex[c] = y;
    }
    __syncthreads();

    // Parallel exact rank-sort across all n <= 512 rescored candidates (descending; ties to lower row index).
    if (tid < n) {
        const float v = f.ex[tid];
        const int r = f.list[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += (f.ex[j] > v || (f.ex[j] == v && f.list[j] < r)) ? 1 : 0;
        if (rank < k) {
            out_tok[(size_t) col * k + rank] = idx_map ? idx_map[r] : r;
            if (out_val) out_val[(size_t) col * k + rank] = v;
        }
    }
    for (int j = n + tid; j < k; j += 512) {
        out_tok[(size_t) col * k + j] = 0;
        if (out_val) out_val[(size_t) col * k + j] = ninf;
    }
}

struct SelectShared {
    int hist[256];
    unsigned long long want;
    int cnt;
    int need;
};

// ---- Parallel Stage 1B (dim3(ncols), 512 threads): exact 8-pass MSB-first 64-bit radix select per column,
// emitting the exact top `k_cand` candidate row IDs into cand_ids[col * 512 + 0..n-1] and count into cand_counts[col].
__global__ void __launch_bounds__(512) q80_screen_select_kernel(int n_rows, int64_t n_tiles,
                                                                const float2* cand_all_, int k_cand,
                                                                int32_t* cand_ids_, int32_t* cand_counts_) {
    const float2* SLENDER_PDL_RESTRICT cand_all = cand_all_;
    int32_t* SLENDER_PDL_RESTRICT cand_ids = cand_ids_;
    int32_t* SLENDER_PDL_RESTRICT cand_counts = cand_counts_;

    __shared__ SelectShared f;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) col * n_tiles * kTopPer;
    int32_t* out_ids = cand_ids + (size_t) col * kQ80ScreenMaxCand;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();

    if (tid == 0) f.cnt = 0;
    __syncthreads();

    const int nc = (int) (n_tiles * kTopPer);
    const int last_rows = n_rows - (int) ((n_tiles - 1) * 32);
    const int valid_total = (int) ((n_tiles - 1) * kTopPer) + (last_rows < kTopPer ? last_rows : kTopPer);

    if (valid_total <= k_cand) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = ld_global(&cand[i]);
            if (c.x > ninf) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < k_cand) out_ids[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            f.want = 0ull;
            f.need = k_cand;
        }
        unsigned long long mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) f.hist[tid] = 0;
            __syncthreads();
            const unsigned long long want = f.want;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = ld_global(&cand[i]);
                if (!(c.x > ninf)) continue;
                const unsigned long long key = cand_key(c);
                if ((key & mask) == want) atomicAdd(&f.hist[(int) ((key >> shift) & 255u)], 1);
            }
            __syncthreads();
            if (warp == 0) {
                int sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) sum += f.hist[255 - 8 * lane - j];
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += v;
                }
                const int need = f.need;
                const int excl = incl - sum;
                if (excl < need && incl >= need) {
                    int a = excl;
                    int j = 0;
                    for (; j < 7; ++j) {
                        const int cj = f.hist[255 - 8 * lane - j];
                        if (a + cj >= need) break;
                        a += cj;
                    }
                    f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                    f.need = need - a;
                }
            }
            mask |= 255ull << shift;
            __syncthreads();
        }
        const unsigned long long kth = f.want;
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = ld_global(&cand[i]);
            if (c.x > ninf && cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < k_cand) out_ids[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        cand_counts[col] = f.cnt < k_cand ? f.cnt : k_cand;
    }
    pdl_trigger();
}

// ---- Parallel Stage 2 (dim3(kS2Splits, ncols), 512 threads = 16 warps): distributes exact Q8_0 / bitplane rescore
// across 16 * ncols CTAs (48..128 CTAs across GPU SMs instead of 3..8).  Uses the exact same q80_row_dot_exact
// inner loop -> 0-ULP bitwise identical scores, zero local arrays (STACK 0 / LOCAL 0).
template <int N_IN, bool BP_INPLACE>
__global__ void __launch_bounds__(512) q80_screen_rescore_kernel(const uint8_t* __restrict__ head_bytes, const Q81B* x_,
                                                                 int64_t n_vocab, const int32_t* __restrict__ idx_map,
                                                                 int mapped_head, const int32_t* cand_ids_,
                                                                 const int32_t* cand_counts_, float* cand_scores_) {
    constexpr int NB = N_IN / 32;
    const Q81B* SLENDER_PDL_RESTRICT x = x_;
    const int32_t* SLENDER_PDL_RESTRICT cand_ids = cand_ids_;
    const int32_t* SLENDER_PDL_RESTRICT cand_counts = cand_counts_;
    float* SLENDER_PDL_RESTRICT cand_scores = cand_scores_;

    __shared__ __align__(16) int4 xe[NB * 4];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int split = (int) blockIdx.x;
    const int col = (int) blockIdx.y;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();

    const int n = cand_counts[col];
    if (split * 16 >= n) {
        pdl_trigger();
        return;
    }

    const Q81B* xc = x + (size_t) col * NB;
    for (int i = tid; i < NB * 4; i += 512) {
        const Q81B* blk = xc + (i >> 2);
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i & 3);
        const half2 ds_val = blk->ds;
        xe[i] = make_int4(q8[0], q8[1], __float_as_int(__low2float(ds_val)), 0);
    }
    __syncthreads();

    const int32_t* col_ids = cand_ids + (size_t) col * kQ80ScreenMaxCand;
    float* col_scores = cand_scores + (size_t) col * kQ80ScreenMaxCand;

    for (int c = split * 16 + warp; c < n; c += kS2Splits * 16) {
        const int r = col_ids[c];
        const int wr = (mapped_head && idx_map != nullptr) ? idx_map[r] : r;
        float y = ninf;
        if (wr >= 0 && (int64_t) wr < n_vocab) {
            y = q80_row_dot_exact<NB, BP_INPLACE>(head_bytes, n_vocab, wr, xe, lane);
        }
        if (lane == 0) col_scores[c] = y;
    }
    pdl_trigger();
}

// ---- Parallel Stage 2 for Q8S (dim3(kS2Splits, ncols), 512 threads = 16 warps): exact aligned Q8S rescore
// matching q8s_gemv 0-ULP with zero local arrays (STACK 0 / LOCAL 0).
template <int N_IN>
__global__ void __launch_bounds__(512) q8s_screen_rescore_kernel(const int8_t* __restrict__ wq_s,
                                                                 const uint16_t* __restrict__ wd_s, const Q81B* x_,
                                                                 int64_t n_rows, const int32_t* cand_ids_,
                                                                 const int32_t* cand_counts_, float* cand_scores_) {
    constexpr int NB = N_IN / 32;
    const Q81B* SLENDER_PDL_RESTRICT x = x_;
    const int32_t* SLENDER_PDL_RESTRICT cand_ids = cand_ids_;
    const int32_t* SLENDER_PDL_RESTRICT cand_counts = cand_counts_;
    float* SLENDER_PDL_RESTRICT cand_scores = cand_scores_;

    __shared__ __align__(16) int4 xq16[NB * 2];
    __shared__ float xd[NB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int split = (int) blockIdx.x;
    const int col = (int) blockIdx.y;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();

    const int n = cand_counts[col];
    if (split * 16 >= n) {
        pdl_trigger();
        return;
    }

    const Q81B* xc = x + (size_t) col * NB;
    for (int i = tid; i < NB * 2; i += 512) {
        const Q81B* blk = xc + (i >> 1);
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 4 * (i & 1);
        xq16[i] = make_int4(q8[0], q8[1], q8[2], q8[3]);
    }
    for (int b = tid; b < NB; b += 512) {
        xd[b] = __low2float(xc[b].ds);
    }
    __syncthreads();

    const int32_t* col_ids = cand_ids + (size_t) col * kQ80ScreenMaxCand;
    float* col_scores = cand_scores + (size_t) col * kQ80ScreenMaxCand;

    for (int c = split * 16 + warp; c < n; c += kS2Splits * 16) {
        const int r = col_ids[c];
        float y = ninf;
        if (r >= 0 && (int64_t) r < n_rows) {
            y = q8s_row_dot_exact<N_IN>(wq_s, wd_s, r, xq16, xd, lane);
        }
        if (lane == 0) col_scores[c] = y;
    }
    pdl_trigger();
}

// ---- Non-parallel Stage 2 fallback for Q8S (used when DF2_SCREEN_PAR=0).
template <int N_IN>
__global__ void __launch_bounds__(512) q8s_screen_topk_kernel(const int8_t* __restrict__ wq_s,
                                                              const uint16_t* __restrict__ wd_s, const Q81B* x_,
                                                              int n_rows, int64_t n_tiles, const float2* cand_all_,
                                                              int k, int k_cand, int32_t tok_offset, float* out_val_,
                                                              int32_t* out_tok_) {
    constexpr int NB = N_IN / 32;
    const Q81B* SLENDER_PDL_RESTRICT x = x_;
    const float2* SLENDER_PDL_RESTRICT cand_all = cand_all_;
    float* SLENDER_PDL_RESTRICT out_val = out_val_;
    int32_t* SLENDER_PDL_RESTRICT out_tok = out_tok_;

    __shared__ __align__(16) int4 xq16[NB * 2];
    __shared__ float xd[NB];
    __shared__ TopShared f;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) col * n_tiles * kTopPer;
    const Q81B* xc = x + (size_t) col * NB;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();

    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 2; i += 512) {
        const Q81B* blk = xc + (i >> 1);
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 4 * (i & 1);
        xq16[i] = make_int4(q8[0], q8[1], q8[2], q8[3]);
    }
    for (int b = tid; b < NB; b += 512) {
        xd[b] = __low2float(xc[b].ds);
    }
    __syncthreads();

    const int nc = (int) (n_tiles * kTopPer);
    const int last_rows = n_rows - (int) ((n_tiles - 1) * 32);
    const int valid_total = (int) ((n_tiles - 1) * kTopPer) + (last_rows < kTopPer ? last_rows : kTopPer);

    if (valid_total <= k_cand) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = ld_global(&cand[i]);
            if (c.x > ninf) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < k_cand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            f.want = 0ull;
            f.need = k_cand;
        }
        unsigned long long mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) f.hist[tid] = 0;
            __syncthreads();
            const unsigned long long want = f.want;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = ld_global(&cand[i]);
                if (!(c.x > ninf)) continue;
                const unsigned long long key = cand_key(c);
                if ((key & mask) == want) atomicAdd(&f.hist[(int) ((key >> shift) & 255u)], 1);
            }
            __syncthreads();
            if (warp == 0) {
                int sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) sum += f.hist[255 - 8 * lane - j];
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += v;
                }
                const int need = f.need;
                const int excl = incl - sum;
                if (excl < need && incl >= need) {
                    int a = excl;
                    int j = 0;
                    for (; j < 7; ++j) {
                        const int cj = f.hist[255 - 8 * lane - j];
                        if (a + cj >= need) break;
                        a += cj;
                    }
                    f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                    f.need = need - a;
                }
            }
            mask |= 255ull << shift;
            __syncthreads();
        }
        const unsigned long long kth = f.want;
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = ld_global(&cand[i]);
            if (c.x > ninf && cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < k_cand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    }

    const int n = f.cnt < k_cand ? f.cnt : k_cand;
    for (int c = warp; c < n; c += 16) {
        const int r = f.list[c];
        float y = ninf;
        if (r >= 0 && r < n_rows) {
            y = q8s_row_dot_exact<N_IN>(wq_s, wd_s, r, xq16, xd, lane);
        }
        if (lane == 0) f.ex[c] = y;
    }
    __syncthreads();

    if (tid < n) {
        const float v = f.ex[tid];
        const int r = f.list[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += (f.ex[j] > v || (f.ex[j] == v && f.list[j] < r)) ? 1 : 0;
        if (rank < k) {
            out_tok[(size_t) col * k + rank] = r + tok_offset;
            if (out_val) out_val[(size_t) col * k + rank] = v;
        }
    }
    for (int j = n + tid; j < k; j += 512) {
        out_tok[(size_t) col * k + j] = tok_offset;
        if (out_val) out_val[(size_t) col * k + j] = ninf;
    }
}

// ---- Parallel Stage 3 (dim3(ncols), 512 threads): exact rank-sort over all n <= 512 rescored candidates in L2/smem
// (descending; ties to lower row index), emitting bitwise identical out_tok / out_val to q80_screen_topk_kernel.
__global__ void __launch_bounds__(512) q80_screen_finalize_kernel(const int32_t* cand_ids_, const float* cand_scores_,
                                                                  const int32_t* cand_counts_, int k,
                                                                  const int32_t* __restrict__ idx_map,
                                                                  int32_t tok_offset, float* out_val_,
                                                                  int32_t* out_tok_) {
    const int32_t* SLENDER_PDL_RESTRICT cand_ids = cand_ids_;
    const float* SLENDER_PDL_RESTRICT cand_scores = cand_scores_;
    const int32_t* SLENDER_PDL_RESTRICT cand_counts = cand_counts_;
    float* SLENDER_PDL_RESTRICT out_val = out_val_;
    int32_t* SLENDER_PDL_RESTRICT out_tok = out_tok_;

    __shared__ int32_t s_list[kQ80ScreenMaxCand];
    __shared__ float s_ex[kQ80ScreenMaxCand];

    const int tid = threadIdx.x;
    const int col = (int) blockIdx.x;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();

    const int n = cand_counts[col];
    const int32_t* col_ids = cand_ids + (size_t) col * kQ80ScreenMaxCand;
    const float* col_scores = cand_scores + (size_t) col * kQ80ScreenMaxCand;
    if (tid < n) {
        s_list[tid] = col_ids[tid];
        s_ex[tid] = col_scores[tid];
    }
    __syncthreads();

    if (tid < n) {
        const float v = s_ex[tid];
        const int r = s_list[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += (s_ex[j] > v || (s_ex[j] == v && s_list[j] < r)) ? 1 : 0;
        if (rank < k) {
            out_tok[(size_t) col * k + rank] = idx_map ? idx_map[r] : (r + tok_offset);
            if (out_val) out_val[(size_t) col * k + rank] = v;
        }
    }
    for (int j = n + tid; j < k; j += 512) {
        out_tok[(size_t) col * k + j] = idx_map ? 0 : tok_offset;
        if (out_val) out_val[(size_t) col * k + j] = ninf;
    }
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q80_screen %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("q80_screen ") + what + ": " + cudaGetErrorString(e));
    }
}

void check_width(int n_in, const char* what) {
    if (!q80_screen_supported(n_in)) {
        throw std::invalid_argument(std::string(what) + ": unsupported width " + std::to_string(n_in) +
                                    " (supported: 2048, 2560)");
    }
}

template <int N_IN>
void launch_score_cols(const uint4* wq, const uint32_t* sc, const Q81B* x, int nc, int n_rows, int64_t n_tiles,
                       const int32_t* idx_map, float2* cand, cudaStream_t s) {
    if (nc <= 1) {
        launch_pdl(q80_screen_score_cols_kernel<N_IN, 1>, dim3((unsigned) n_tiles), dim3(128), 0, s, wq, sc, x, nc,
                   n_rows, n_tiles, idx_map, cand);
    } else if (nc <= 4) {
        launch_pdl(q80_screen_score_cols_kernel<N_IN, 4>, dim3((unsigned) n_tiles), dim3(128), 0, s, wq, sc, x, nc,
                   n_rows, n_tiles, idx_map, cand);
    } else {
        launch_pdl(q80_screen_score_cols_kernel<N_IN, 8>, dim3((unsigned) n_tiles), dim3(128), 0, s, wq, sc, x, nc,
                   n_rows, n_tiles, idx_map, cand);
    }
}

template <int N_IN, bool BP_INPLACE>
void launch_topk_stage2(const uint8_t* hb, const Q81B* x, int n_rows, int64_t tiles, int64_t n_vocab,
                        const float2* cand, int ncols, int k, int kc, const int32_t* idx_map, int mh,
                        int32_t* cand_ids, float* cand_scores, int32_t* cand_counts, float* out_val, int32_t* out_tok,
                        cudaStream_t s) {
    if (df2_screen_par_on()) {
        launch_pdl(q80_screen_select_kernel, dim3((unsigned) ncols), dim3(512), 0, s,
                   n_rows, tiles, cand, kc, cand_ids, cand_counts);
        launch_pdl(q80_screen_rescore_kernel<N_IN, BP_INPLACE>, dim3((unsigned) kS2Splits, (unsigned) ncols), dim3(512), 0, s,
                   hb, x, n_vocab, idx_map, mh, (const int32_t*) cand_ids, (const int32_t*) cand_counts, cand_scores);
        launch_pdl(q80_screen_finalize_kernel, dim3((unsigned) ncols), dim3(512), 0, s,
                   (const int32_t*) cand_ids, (const float*) cand_scores, (const int32_t*) cand_counts,
                   k, idx_map, int32_t(0), out_val, out_tok);
    } else {
        launch_pdl(q80_screen_topk_kernel<N_IN, BP_INPLACE>, dim3((unsigned) ncols), dim3(512), 0, s,
                   hb, x, n_rows, tiles, n_vocab, cand, k, kc, idx_map, mh, out_val, out_tok);
    }
}

template <int N_IN>
void launch_q8s_stage2(const int8_t* wq_s, const uint16_t* wd_s, const Q81B* x, int n_rows, int64_t tiles,
                       const float2* cand, int ncols, int k, int kc, int32_t tok_offset,
                       int32_t* cand_ids, float* cand_scores, int32_t* cand_counts, float* out_val, int32_t* out_tok,
                       cudaStream_t s) {
    if (df2_screen_par_on()) {
        launch_pdl(q80_screen_select_kernel, dim3((unsigned) ncols), dim3(512), 0, s,
                   n_rows, tiles, cand, kc, cand_ids, cand_counts);
        launch_pdl(q8s_screen_rescore_kernel<N_IN>, dim3((unsigned) kS2Splits, (unsigned) ncols), dim3(512), 0, s,
                   wq_s, wd_s, x, (int64_t) n_rows, (const int32_t*) cand_ids, (const int32_t*) cand_counts, cand_scores);
        launch_pdl(q80_screen_finalize_kernel, dim3((unsigned) ncols), dim3(512), 0, s,
                   (const int32_t*) cand_ids, (const float*) cand_scores, (const int32_t*) cand_counts,
                   k, static_cast<const int32_t*>(nullptr), tok_offset, out_val, out_tok);
    } else {
        launch_pdl(q8s_screen_topk_kernel<N_IN>, dim3((unsigned) ncols), dim3(512), 0, s,
                   wq_s, wd_s, x, n_rows, tiles, cand, k, kc, tok_offset, out_val, out_tok);
    }
}

}  // namespace

bool q80_screen_supported(int n_in) noexcept { return n_in == 2048 || n_in == 2560; }

size_t q80_screen_bytes(int n_in, int64_t n_rows) {
    check_width(n_in, "q80_screen_bytes");
    return screen_total_bytes(n_rows, n_in);
}

size_t q80_screen_topk_scratch_bytes(int64_t n_rows, int ncols) {
    if (n_rows <= 0 || ncols <= 0) return 0;
    return screen_cand_bytes(n_rows, ncols) + screen_par_scratch_bytes(ncols);
}

void q80_screen_pack_mapped(const void* head_weights, const int32_t* idx_map, int64_t row0, int64_t n_pack,
                            int64_t n_rows_total, int n_in, int64_t n_vocab, bool bp_inplace, void* screen,
                            void* stream) {
    check_width(n_in, "q80_screen_pack_mapped");
    if (n_pack <= 0 || n_rows_total <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (row0 == 0 && n_pack == n_rows_total) {
        cudaMemsetAsync(screen, 0, screen_total_bytes(n_rows_total, n_in), s);
    }
    const int64_t total_blocks = n_pack * (n_in / 32);
    const unsigned grid = (unsigned) ((total_blocks + 3) / 4);   // 4 warps (4 Q8_0 blocks) per CTA
    const uint8_t* hb = static_cast<const uint8_t*>(head_weights);
    uint4* wq = static_cast<uint4*>(screen);
    uint16_t* sc = screen_scales(screen, n_rows_total, n_in);
    if (n_in == 2048) {
        if (bp_inplace)
            q80_screen_pack_kernel<2048, true><<<grid, 128, 0, s>>>(hb, idx_map, row0, n_pack, n_vocab, wq, sc);
        else
            q80_screen_pack_kernel<2048, false><<<grid, 128, 0, s>>>(hb, idx_map, row0, n_pack, n_vocab, wq, sc);
    } else {
        if (bp_inplace)
            q80_screen_pack_kernel<2560, true><<<grid, 128, 0, s>>>(hb, idx_map, row0, n_pack, n_vocab, wq, sc);
        else
            q80_screen_pack_kernel<2560, false><<<grid, 128, 0, s>>>(hb, idx_map, row0, n_pack, n_vocab, wq, sc);
    }
    check_cuda("pack");
}

void q80_screen_pack(const void* head_q8_0, int n_in, int64_t n_rows, void* screen, void* stream) {
    q80_screen_pack_mapped(head_q8_0, nullptr, 0, n_rows, n_rows, n_in, n_rows, false, screen, stream);
}

void q80_screen_topk_mapped(const void* screen, const void* head_weights, const void* x_q8_1, int n_in, int64_t n_rows,
                            int64_t n_vocab, int ncols, int k, int k_cand, const int32_t* idx_map, bool bp_inplace,
                            bool mapped_head, void* scratch, float* out_val, int32_t* out_tok, void* stream) {
    check_width(n_in, "q80_screen_topk_mapped");
    if (ncols <= 0 || n_rows <= 0) return;
    if (ncols > kQ80ScreenMaxCols) {
        throw std::invalid_argument("q80_screen_topk: ncols must be in 1..8");
    }
    if (k < 1 || k > kQ80ScreenMaxCand) {
        throw std::invalid_argument("q80_screen_topk: k must be in 1..512");
    }
    const int kc = (std::min)(kQ80ScreenMaxCand, (std::max)(k, (std::max)(kQ80ScreenMinCand, k_cand)));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t tiles = screen_tiles(n_rows);
    const uint4* wq = static_cast<const uint4*>(screen);
    const uint32_t* sc = screen_scales_u32(screen, n_rows, n_in);
    const Q81B* x = static_cast<const Q81B*>(x_q8_1);
    const uint8_t* hb = static_cast<const uint8_t*>(head_weights);
    uint8_t* scr_u8 = static_cast<uint8_t*>(scratch);
    float2* cand = reinterpret_cast<float2*>(scr_u8);
    const size_t cand_off = screen_cand_bytes(n_rows, ncols);
    int32_t* cand_ids = reinterpret_cast<int32_t*>(scr_u8 + cand_off);
    float* cand_scores = reinterpret_cast<float*>(scr_u8 + cand_off + (size_t) ncols * kQ80ScreenMaxCand * sizeof(int32_t));
    int32_t* cand_counts = reinterpret_cast<int32_t*>(scr_u8 + cand_off + (size_t) ncols * kQ80ScreenMaxCand * (sizeof(int32_t) + sizeof(float)));
    const int mh = mapped_head ? 1 : 0;

    if (n_in == 2048) {
        launch_score_cols<2048>(wq, sc, x, ncols, (int) n_rows, tiles, idx_map, cand, s);
        if (bp_inplace) {
            launch_topk_stage2<2048, true>(hb, x, (int) n_rows, tiles, n_vocab, (const float2*) cand, ncols, k, kc,
                                           idx_map, mh, cand_ids, cand_scores, cand_counts, out_val, out_tok, s);
        } else {
            launch_topk_stage2<2048, false>(hb, x, (int) n_rows, tiles, n_vocab, (const float2*) cand, ncols, k, kc,
                                            idx_map, mh, cand_ids, cand_scores, cand_counts, out_val, out_tok, s);
        }
    } else {
        launch_score_cols<2560>(wq, sc, x, ncols, (int) n_rows, tiles, idx_map, cand, s);
        if (bp_inplace) {
            launch_topk_stage2<2560, true>(hb, x, (int) n_rows, tiles, n_vocab, (const float2*) cand, ncols, k, kc,
                                           idx_map, mh, cand_ids, cand_scores, cand_counts, out_val, out_tok, s);
        } else {
            launch_topk_stage2<2560, false>(hb, x, (int) n_rows, tiles, n_vocab, (const float2*) cand, ncols, k, kc,
                                            idx_map, mh, cand_ids, cand_scores, cand_counts, out_val, out_tok, s);
        }
    }
    check_cuda("topk");
}

void q80_screen_topk(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                     int ncols, int k, int k_cand, const int32_t* idx_map, void* scratch, float* out_val,
                     int32_t* out_tok, void* stream) {
    q80_screen_topk_mapped(screen, head_q8_0, x_q8_1, n_in, n_rows, n_rows, ncols, k, k_cand, idx_map, false, false,
                           scratch, out_val, out_tok, stream);
}

void q80_screen_argmax(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                       int ncols, int k_cand, void* scratch, int32_t* out_tok, float* out_val, void* stream) {
    q80_screen_topk(screen, head_q8_0, x_q8_1, n_in, n_rows, ncols, 1, k_cand, nullptr, scratch, out_val, out_tok,
                    stream);
}

void q8s_screen_pack(const int8_t* wq_s, const uint16_t* wd_s, int n_in, int64_t n_rows, void* screen, void* stream) {
    check_width(n_in, "q8s_screen_pack");
    if (n_rows <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(screen, 0, screen_total_bytes(n_rows, n_in), s);
    const int64_t total_blocks = n_rows * (n_in / 32);
    const unsigned grid = (unsigned) ((total_blocks + 3) / 4);
    uint4* wq = static_cast<uint4*>(screen);
    uint16_t* sc = screen_scales(screen, n_rows, n_in);
    if (n_in == 2048) {
        q8s_screen_pack_kernel<2048><<<grid, 128, 0, s>>>(wq_s, wd_s, n_rows, wq, sc);
    } else {
        q8s_screen_pack_kernel<2560><<<grid, 128, 0, s>>>(wq_s, wd_s, n_rows, wq, sc);
    }
    check_cuda("q8s_pack");
}

void q8s_screen_topk(const void* screen, const int8_t* wq_s, const uint16_t* wd_s, const void* x_q8_1, int n_in,
                     int64_t n_rows, int ncols, int k, int k_cand, int32_t tok_offset, void* scratch, float* out_val,
                     int32_t* out_tok, void* stream) {
    check_width(n_in, "q8s_screen_topk");
    if (ncols <= 0 || n_rows <= 0) return;
    if (ncols > kQ80ScreenMaxCols) {
        throw std::invalid_argument("q8s_screen_topk: ncols must be in 1..8");
    }
    if (k < 1 || k > kQ80ScreenMaxCand) {
        throw std::invalid_argument("q8s_screen_topk: k must be in 1..512");
    }
    const int kc = (std::min)(kQ80ScreenMaxCand, (std::max)(k, (std::max)(kQ80ScreenMinCand, k_cand)));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t tiles = screen_tiles(n_rows);
    const uint4* wq = static_cast<const uint4*>(screen);
    const uint32_t* sc = screen_scales_u32(screen, n_rows, n_in);
    const Q81B* x = static_cast<const Q81B*>(x_q8_1);
    uint8_t* scr_u8 = static_cast<uint8_t*>(scratch);
    float2* cand = reinterpret_cast<float2*>(scr_u8);
    const size_t cand_off = screen_cand_bytes(n_rows, ncols);
    int32_t* cand_ids = reinterpret_cast<int32_t*>(scr_u8 + cand_off);
    float* cand_scores = reinterpret_cast<float*>(scr_u8 + cand_off + (size_t) ncols * kQ80ScreenMaxCand * sizeof(int32_t));
    int32_t* cand_counts = reinterpret_cast<int32_t*>(scr_u8 + cand_off + (size_t) ncols * kQ80ScreenMaxCand * (sizeof(int32_t) + sizeof(float)));

    if (n_in == 2048) {
        launch_score_cols<2048>(wq, sc, x, ncols, (int) n_rows, tiles, nullptr, cand, s);
        launch_q8s_stage2<2048>(wq_s, wd_s, x, (int) n_rows, tiles, (const float2*) cand, ncols, k, kc, tok_offset,
                                cand_ids, cand_scores, cand_counts, out_val, out_tok, s);
    } else {
        launch_score_cols<2560>(wq, sc, x, ncols, (int) n_rows, tiles, nullptr, cand, s);
        launch_q8s_stage2<2560>(wq_s, wd_s, x, (int) n_rows, tiles, (const float2*) cand, ncols, k, kc, tok_offset,
                                cand_ids, cand_scores, cand_counts, out_val, out_tok, s);
    }
    check_cuda("q8s_topk");
}

}  // namespace slender::kernels

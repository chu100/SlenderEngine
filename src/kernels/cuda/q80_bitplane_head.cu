// src/kernels/cuda/q80_bitplane_head.cu - see include/strata/kernels/q80_bitplane_head.hpp.
//
// Compile with --use_fast_math (same as native_mmvq.cu) so Stage-2 and full-logits Q8_0 x Q8_1
// dot products match native_q8_0_mmvq / native_mmvq_il bit-for-bit (0-ULP) on sm_86, sm_89, and sm_120.
#include "strata/kernels/q80_bitplane_head.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int WARP = 32;
constexpr int WPB = 8;           // 256 threads/block for screen, exact argmax, and full mmvq
constexpr int kChunkCols = 4;    // max columns per kernel launch (keeps smem <= 22 KB, 0 B spills on sm_86/89/120)
constexpr int kSurvChunk = 256;  // Stage-2 rows checked per CTA chunk (matches blockDim.x, zero overflow possible)

struct Q80Block {
    half d;
    int8_t qs[32];
};

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};

static_assert(sizeof(Q80Block) == 34 && sizeof(Q81Block) == 36);

struct alignas(64) BpScratchHdr {
    uint32_t best_lb_u[kQ80BpMaxCols];
    uint32_t bad_col[kQ80BpMaxCols];
    uint32_t survivors[kQ80BpMaxCols];
    uint32_t done_ctas;
    uint32_t _pad[3];
    unsigned long long best_packed[kQ80BpMaxCols];
};

constexpr std::size_t kHdrPaddedBytes = (sizeof(BpScratchHdr) + 255u) & ~std::size_t(255u);

// 2-byte aligned 32-bit load/store for Q80Block::qs (Q80Block is 34 bytes -> 2-byte aligned).
__device__ __forceinline__ uint32_t load_u32_b2(const void* base, int word_idx) {
    const auto* p = reinterpret_cast<const uint16_t*>(base) + 2 * word_idx;
    return uint32_t(p[0]) | (uint32_t(p[1]) << 16);
}

__device__ __forceinline__ void store_u32_b2(void* base, int word_idx, uint32_t v) {
    auto* p = reinterpret_cast<uint16_t*>(base) + 2 * word_idx;
    p[0] = uint16_t(v & 0xffffu);
    p[1] = uint16_t(v >> 16);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ bool isfinite_bits(float f) {
    return (__float_as_uint(f) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool isnan_bits(float f) {
    const uint32_t u = __float_as_uint(f) & 0x7fffffffu;
    return u > 0x7f800000u;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
    u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned sum_abs_i8x4(int v) {
#if !defined(STRATA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610)
    return __dp4a(static_cast<unsigned>(__vabs4(static_cast<unsigned>(v))), 0x01010101u, 0u);
#else
    unsigned s = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = static_cast<int>(static_cast<int8_t>((v >> (8 * i)) & 0xff));
        s += static_cast<unsigned>(b < 0 ? -b : b);
    }
    return s;
#endif
}

// Unpack 6-bit codes (u >> 2 in [0, 63]) for quarter p (values 8p..8p+3 -> h0, 8p+4..8p+7 -> h1).
__device__ __forceinline__ void bp_hi6(uint32_t nib, uint32_t top, int p, uint32_t& h0, uint32_t& h1) {
    const int s = 4 * (p & 1);
    h0 = (nib & 0x0F0F0F0Fu) | (((top >> s) & 0x03030303u) << 4);
    h1 = ((nib >> 4) & 0x0F0F0F0Fu) | (((top >> (s + 2)) & 0x03030303u) << 4);
}

// Reconstruct exact signed int8 Q8_0 words for quarter p from nib (bits 2..5), top (bits 6..7), low (bits 0..1).
__device__ __forceinline__ void bp_codes(uint32_t nib, uint32_t top, uint32_t low, int p, int& v0, int& v1) {
    uint32_t h0, h1;
    bp_hi6(nib, top, p, h0, h1);
    const int s = 4 * (p & 1);
    v0 = static_cast<int>(((h0 << 2) | ((low >> s) & 0x03030303u)) ^ 0x80808080u);
    v1 = static_cast<int>(((h1 << 2) | ((low >> (s + 2)) & 0x03030303u)) ^ 0x80808080u);
}

// ---- Pack / Unpack kernels ----
// Per-row bit-plane offsets (NB = 64 for N=2048, NB = 80 for N=2560):
//   hi_row: [scales: 2*NB B] [nib: 16*NB B] [top: 8*NB B]   (total 26*NB B, 32B/128B aligned)
//   lo_row: [low: 8*NB B]                                   (total  8*NB B, 128B aligned)
// In-place mode places lo_row immediately after hi_row within each row (row stride = 34*NB B).

template <int NB, int MODE>
__global__ void __launch_bounds__(NB) q80_bp_pack_kernel(const uint8_t* __restrict__ src_q80,
                                                         uint8_t* __restrict__ hi_base, std::size_t hi_stride,
                                                         uint8_t* __restrict__ lo_base, std::size_t lo_stride) {
    // MODE: 0 = split (src -> hi + lo), 1 = hi_only (src -> hi).
    // In-place packing uses q80_bp_pack_inplace_kernel below (single non-restrict pointer) so the
    // compiler can never emit non-coherent LDG.CONSTANT or hoist __syncthreads() across aliased loads/stores.
    static_assert(MODE == 0 || MODE == 1, "q80_bp_pack_kernel is out-of-place only");
    constexpr std::size_t kQ80RowBytes = std::size_t(NB) * 34u;
    constexpr std::size_t kNibOff = std::size_t(NB) * 2u;
    constexpr std::size_t kTopOff = std::size_t(NB) * 18u;

    const int b = int(threadIdx.x);
    const std::size_t row = std::size_t(blockIdx.x);
    const Q80Block* blk = reinterpret_cast<const Q80Block*>(src_q80 + row * kQ80RowBytes) + b;

    const uint16_t dh = *reinterpret_cast<const uint16_t*>(&blk->d);
    uint32_t w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        w[k] = load_u32_b2(blk->qs, k) ^ 0x80808080u;
    }

    uint32_t nib[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t u0 = w[2 * p];
        const uint32_t u1 = w[2 * p + 1];
        nib[p] = ((u0 >> 2) & 0x0F0F0F0Fu) | (((u1 >> 2) & 0x0F0F0F0Fu) << 4);
    }

    uint32_t top[2];
    uint32_t low[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t a = w[4 * h + 0];
        const uint32_t c0 = w[4 * h + 1];
        const uint32_t c1 = w[4 * h + 2];
        const uint32_t d = w[4 * h + 3];
        top[h] = ((a >> 6) & 0x03030303u) |
                 (((c0 >> 6) & 0x03030303u) << 2) |
                 (((c1 >> 6) & 0x03030303u) << 4) |
                 (((d >> 6) & 0x03030303u) << 6);
        if constexpr (MODE != 1) {
            low[h] = (a & 0x03030303u) |
                     ((c0 & 0x03030303u) << 2) |
                     ((c1 & 0x03030303u) << 4) |
                     ((d & 0x03030303u) << 6);
        }
    }

    uint8_t* hi_row = hi_base + row * hi_stride;
    reinterpret_cast<uint16_t*>(hi_row)[b] = dh;
    reinterpret_cast<uint4*>(hi_row + kNibOff)[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
    reinterpret_cast<uint2*>(hi_row + kTopOff)[b] = make_uint2(top[0], top[1]);
    if constexpr (MODE != 1) {
        uint8_t* lo_row = lo_base + row * lo_stride;
        reinterpret_cast<uint2*>(lo_row)[b] = make_uint2(low[0], low[1]);
    }
}

template <int NB>
__global__ void __launch_bounds__(NB) q80_bp_pack_inplace_kernel(uint8_t* buf) {
    constexpr std::size_t kRowBytes = std::size_t(NB) * 34u;
    constexpr std::size_t kNibOff = std::size_t(NB) * 2u;
    constexpr std::size_t kTopOff = std::size_t(NB) * 18u;
    constexpr std::size_t kLowOff = std::size_t(NB) * 26u;

    const int b = int(threadIdx.x);
    uint8_t* row = buf + std::size_t(blockIdx.x) * kRowBytes;
    const Q80Block* blk = reinterpret_cast<const Q80Block*>(row) + b;

    const uint16_t dh = *reinterpret_cast<const uint16_t*>(&blk->d);
    uint32_t w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        w[k] = load_u32_b2(blk->qs, k) ^ 0x80808080u;
    }

    uint32_t nib[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t u0 = w[2 * p];
        const uint32_t u1 = w[2 * p + 1];
        nib[p] = ((u0 >> 2) & 0x0F0F0F0Fu) | (((u1 >> 2) & 0x0F0F0F0Fu) << 4);
    }

    uint32_t top[2];
    uint32_t low[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t a = w[4 * h + 0];
        const uint32_t c0 = w[4 * h + 1];
        const uint32_t c1 = w[4 * h + 2];
        const uint32_t d = w[4 * h + 3];
        top[h] = ((a >> 6) & 0x03030303u) |
                 (((c0 >> 6) & 0x03030303u) << 2) |
                 (((c1 >> 6) & 0x03030303u) << 4) |
                 (((d >> 6) & 0x03030303u) << 6);
        low[h] = (a & 0x03030303u) |
                 ((c0 & 0x03030303u) << 2) |
                 ((c1 & 0x03030303u) << 4) |
                 ((d & 0x03030303u) << 6);
    }

    // All threads in the row must finish loading raw Q8_0 before any thread overwrites `row`.
    __syncthreads();

    reinterpret_cast<uint16_t*>(row)[b] = dh;
    reinterpret_cast<uint4*>(row + kNibOff)[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
    reinterpret_cast<uint2*>(row + kTopOff)[b] = make_uint2(top[0], top[1]);
    reinterpret_cast<uint2*>(row + kLowOff)[b] = make_uint2(low[0], low[1]);
}

template <int NB>
__global__ void __launch_bounds__(NB) q80_bp_unpack_inplace_kernel(uint8_t* buf) {
    constexpr std::size_t kRowBytes = std::size_t(NB) * 34u;
    constexpr std::size_t kNibOff = std::size_t(NB) * 2u;
    constexpr std::size_t kTopOff = std::size_t(NB) * 18u;
    constexpr std::size_t kLowOff = std::size_t(NB) * 26u;

    const int b = int(threadIdx.x);
    uint8_t* row = buf + std::size_t(blockIdx.x) * kRowBytes;

    const uint16_t dh = reinterpret_cast<const uint16_t*>(row)[b];
    const uint4 nb4 = reinterpret_cast<const uint4*>(row + kNibOff)[b];
    const uint2 tp2 = reinterpret_cast<const uint2*>(row + kTopOff)[b];
    const uint2 lw2 = reinterpret_cast<const uint2*>(row + kLowOff)[b];

    const uint32_t nb[4] = {nb4.x, nb4.y, nb4.z, nb4.w};
    const uint32_t tp[2] = {tp2.x, tp2.y};
    const uint32_t lw[2] = {lw2.x, lw2.y};

    int q[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        bp_codes(nb[p], tp[p >> 1], lw[p >> 1], p, q[2 * p], q[2 * p + 1]);
    }

    __syncthreads();

    Q80Block* dst = reinterpret_cast<Q80Block*>(row) + b;
    *reinterpret_cast<uint16_t*>(&dst->d) = dh;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        store_u32_b2(dst->qs, k, static_cast<uint32_t>(q[k]));
    }
}

// ---- Scratch init kernel (CUDA-graph safe, <1 us) ----

__global__ void __launch_bounds__(32) q80_bp_init_kernel(BpScratchHdr* __restrict__ hdr, int ncols) {
    const int tid = int(threadIdx.x);
    if (tid < ncols) {
        hdr->best_lb_u[tid] = float_to_ordered_u32(__int_as_float(0xff800000));
        hdr->bad_col[tid] = 0u;
        hdr->survivors[tid] = 0u;
        hdr->best_packed[tid] = 0ull;
    }
    if (tid == 0) {
        hdr->done_ctas = 0u;
    }
}

// ---- Stage 1: Exact interval screen reading ONLY hi_plane (26 B/block = 76.5% of Q8_0) ----

template <int NB, int NC>
__global__ void __launch_bounds__(WPB * WARP, 2) q80_bp_screen_kernel(
    const uint8_t* __restrict__ hi_base, std::size_t hi_stride,
    const Q81Block* __restrict__ x, int n_out, int col0,
    BpScratchHdr* __restrict__ hdr, float* __restrict__ ub_buf) {

    constexpr std::size_t kNibOff = std::size_t(NB) * 2u;
    constexpr std::size_t kTopOff = std::size_t(NB) * 18u;
    constexpr int ITERS = (NB + 31) / 32;  // 2 for NB=64 (N=2048), 3 for NB=80 (N=2560)

    __shared__ __align__(16) int4 sy[NC][2][NB];
    __shared__ __align__(16) float4 sc[NC][NB];  // {4*dx, -31.625*sum_q, 1.5*|dx|*sum_|q|, 0}
    __shared__ float wmax[WPB][NC];
    __shared__ int bad[NC];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid < NC) bad[tid] = 0;
    __syncthreads();

    for (int i = tid; i < NC * NB; i += WPB * WARP) {
        const int j = i / NB;
        const int b = i - j * NB;
        const Q81Block* blk = x + std::size_t(col0 + j) * NB + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int v[8];
        int sum = 0;
        unsigned sabs = 0u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = __ldg(q + t);
            sum = STRATA_DP4A(v[t], 0x01010101, sum);
            sabs += sum_abs_i8x4(v[t]);
        }
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
        sy[j][0][b] = make_int4(v[0], v[1], v[2], v[3]);
        sy[j][1][b] = make_int4(v[4], v[5], v[6], v[7]);
        sc[j][b] = make_float4(4.0f * dx, -31.625f * float(sum), 1.5f * fabsf(dx) * float(sabs), 0.0f);
        if (!isfinite_bits(dx)) bad[j] = 1;
    }
    __syncthreads();

    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);

    const int row0 = int(blockIdx.x) * WPB + warp;
    const int stride = int(gridDim.x) * WPB;

    for (int row = row0; row < n_out; row += stride) {
        const uint8_t* hi_row = hi_base + std::size_t(row) * hi_stride;
        float vc[NC];
        float vw[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            vc[j] = 0.0f;
            vw[j] = 0.0f;
        }

#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int b = lane + 32 * it;
            if (b < NB) {
                const uint4 nb4 = __ldcs(reinterpret_cast<const uint4*>(hi_row + kNibOff) + b);
                const uint2 tp2 = __ldcs(reinterpret_cast<const uint2*>(hi_row + kTopOff) + b);
                const float dw = __half2float(__ldcs(reinterpret_cast<const half*>(hi_row) + b));
                const float adw = fabsf(dw);

                uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
                bp_hi6(nb4.x, tp2.x, 0, h0, h1);
                bp_hi6(nb4.y, tp2.x, 1, h2, h3);
                bp_hi6(nb4.z, tp2.y, 2, h4, h5);
                bp_hi6(nb4.w, tp2.y, 3, h6, h7);

#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a = sy[j][0][b];
                    const int4 e = sy[j][1][b];
                    int u = 0;
                    u = STRATA_DP4A(static_cast<int>(h0), a.x, u);
                    u = STRATA_DP4A(static_cast<int>(h1), a.y, u);
                    u = STRATA_DP4A(static_cast<int>(h2), a.z, u);
                    u = STRATA_DP4A(static_cast<int>(h3), a.w, u);
                    u = STRATA_DP4A(static_cast<int>(h4), e.x, u);
                    u = STRATA_DP4A(static_cast<int>(h5), e.y, u);
                    u = STRATA_DP4A(static_cast<int>(h6), e.z, u);
                    u = STRATA_DP4A(static_cast<int>(h7), e.w, u);
                    const float4 f = sc[j][b];
                    vc[j] = fmaf(dw * f.x, float(u) + f.y, vc[j]);
                    vw[j] = fmaf(adw, f.z, vw[j]);
                }
            }
        }

#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float cs = warp_sum(vc[j]);
            const float ws = warp_sum(vw[j]);
            if (lane == 0) {
                // 1% multiplicative safety factor + 1e-4f guarantees 0 false prunes under FP32 / fast-math rounding.
                const float margin = fmaf(ws, 1.01f, 1e-4f);
                const float ub = cs + margin;
                const float lb = cs - margin;
                ub_buf[std::size_t(col0 + j) * n_out + row] = ub;
                if (isfinite_bits(lb)) {
                    lmax[j] = fmaxf(lmax[j], lb);
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) wmax[warp][j] = lmax[j];
    }
    __syncthreads();

    if (tid < NC) {
        if (bad[tid]) {
            atomicOr(&hdr->bad_col[col0 + tid], 1u);
        } else {
            float m = wmax[0][tid];
#pragma unroll
            for (int w = 1; w < WPB; ++w) m = fmaxf(m, wmax[w][tid]);
            if (isfinite_bits(m)) {
                atomicMax(&hdr->best_lb_u[col0 + tid], float_to_ordered_u32(m));
            }
        }
    }
}

// ---- Exact native_mmvq Q8_0 x Q8_1 row dot helper (0-ULP bitwise native_small_mmvq_kernel) ----

template <int NB, int NC, bool USE_RAW_Q80>
__device__ __forceinline__ void exact_q80_row_dot(
    const uint8_t* __restrict__ hi_row, const uint8_t* __restrict__ lo_row,
    const Q80Block* __restrict__ raw_row, const int4 (*__restrict__ xe)[NB * 4],
    int lane, float (&out)[NC]) {

    constexpr std::size_t kNibOff = std::size_t(NB) * 2u;
    constexpr std::size_t kTopOff = std::size_t(NB) * 18u;
    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64, 3 for NB=80

    const int p = lane & 3;
    const int b0 = lane >> 2;

#pragma unroll
    for (int c = 0; c < NC; ++c) out[c] = 0.0f;

    // Exact virtual-warp order v = 0..3, iter = 0..NP-1 -> t = (((s0 + s1) + s2) + s3), then warp_sum(t).
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float sv[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) sv[c] = 0.0f;

#pragma unroll
        for (int iter = 0; iter < NP; ++iter) {
            const int kbx = 8 * v + b0 + 32 * iter;
            if (kbx < NB) {
                int v0, v1;
                float d0;
                if constexpr (USE_RAW_Q80) {
                    const Q80Block* blk = raw_row + kbx;
                    v0 = static_cast<int>(load_u32_b2(blk->qs, 2 * p));
                    v1 = static_cast<int>(load_u32_b2(blk->qs, 2 * p + 1));
                    d0 = __half2float(blk->d);
                } else {
                    const uint32_t nib = __ldg(reinterpret_cast<const uint32_t*>(hi_row + kNibOff + std::size_t(kbx) * 16u) + p);
                    const uint32_t top = __ldg(reinterpret_cast<const uint32_t*>(hi_row + kTopOff + std::size_t(kbx) * 8u) + (p >> 1));
                    const uint32_t low = __ldg(reinterpret_cast<const uint32_t*>(lo_row + std::size_t(kbx) * 8u) + (p >> 1));
                    d0 = __half2float(__ldg(reinterpret_cast<const half*>(hi_row) + kbx));
                    bp_codes(nib, top, low, p, v0, v1);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int4 e = xe[c][kbx * 4 + p];
                    int sumi = STRATA_DP4A(v0, e.x, 0);
                    sumi = STRATA_DP4A(v1, e.y, sumi);
                    sv[c] += d0 * __int_as_float(e.z) * float(sumi);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            out[c] = (v == 0) ? sv[c] : (out[c] + sv[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        out[c] = warp_sum(out[c]);
    }
}

template <int NB, int NC>
__device__ __forceinline__ void load_xe_shared(const Q81Block* __restrict__ x, int col0,
                                               int4 (*__restrict__ xe)[NB * 4]) {
    const int tid = int(threadIdx.x);
    for (int i = tid; i < NC * NB * 4; i += WPB * WARP) {
        const int c = i / (NB * 4);
        const int rem = i - c * (NB * 4);
        const int b = rem >> 2;
        const int p = rem & 3;
        const Q81Block* blk = x + std::size_t(col0 + c) * NB + b;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * p;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
        xe[c][rem] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(dx), 0);
    }
}

// ---- Stage 2: Exact scoring of Stage-1 survivors + 0-ULP exact argmax reduction ----

template <int NB, int NC, bool USE_RAW_Q80>
__global__ void __launch_bounds__(WPB * WARP, 2) q80_bp_exact_argmax_kernel(
    const uint8_t* __restrict__ hi_base, std::size_t hi_stride,
    const uint8_t* __restrict__ lo_base, std::size_t lo_stride,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* __restrict__ x, int n_out, int col0, int per_cta,
    BpScratchHdr* __restrict__ hdr, const float* __restrict__ ub_buf,
    int32_t* __restrict__ out_ids, float* __restrict__ out_logits) {

    __shared__ __align__(16) int4 xe[NC][NB * 4];
    __shared__ uint32_t list[kSurvChunk];
    __shared__ int cnt;
    __shared__ float wbest_v[WPB][NC];
    __shared__ int wbest_i[WPB][NC];
    __shared__ bool is_last;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    load_xe_shared<NB, NC>(x, col0, xe);
    __syncthreads();

    float thr[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        thr[c] = hdr->bad_col[col0 + c] ? __int_as_float(0xff800000)
                                        : ordered_u32_to_float(hdr->best_lb_u[col0 + c]);
    }

    float best_v[NC];
    int best_i[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        best_v[c] = __int_as_float(0xff800000);
        best_i[c] = -1;
    }

    const int r0 = int(blockIdx.x) * per_cta;
    const int r1 = min(n_out, r0 + per_cta);

    for (int chunk = r0; chunk < r1; chunk += kSurvChunk) {
        if (tid == 0) cnt = 0;
        __syncthreads();

        const int r = chunk + tid;
        uint32_t mask = 0u;
        if (r < r1) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float ub = __ldcg(ub_buf + std::size_t(col0 + c) * n_out + r);
                if (!(ub < thr[c])) {  // NaN or ub >= thr survives
                    mask |= (1u << c);
                }
            }
            if (mask != 0u) {
                const int pos = atomicAdd(&cnt, 1);
                list[pos] = static_cast<uint32_t>(tid) | (mask << 16);
            }
        }
        __syncthreads();

        const int n_surv = cnt;
        if (n_surv == 0) continue;

        // Track Stage-1 survivor counts per column for diagnostics/tests.
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const unsigned ballot = __ballot_sync(0xffffffffu, (mask & (1u << c)) != 0u);
            if (lane == 0 && ballot != 0u) {
                atomicAdd(&hdr->survivors[col0 + c], static_cast<uint32_t>(__popc(ballot)));
            }
        }

        for (int idx = warp; idx < n_surv; idx += WPB) {
            const uint32_t e = list[idx];
            const int row = chunk + static_cast<int>(e & 0xffffu);
            const uint32_t rmask = e >> 16;

            float vals[NC];
            const uint8_t* hi_row = USE_RAW_Q80 ? nullptr : (hi_base + std::size_t(row) * hi_stride);
            const uint8_t* lo_row = USE_RAW_Q80 ? nullptr : (lo_base + std::size_t(row) * lo_stride);
            const Q80Block* raw_row = USE_RAW_Q80 ? (raw_q80 + std::size_t(row) * NB) : nullptr;
            exact_q80_row_dot<NB, NC, USE_RAW_Q80>(hi_row, lo_row, raw_row, xe, lane, vals);

            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if ((rmask & (1u << c)) && !isnan_bits(vals[c])) {
                        if (best_i[c] < 0 || vals[c] > best_v[c] ||
                            (vals[c] == best_v[c] && row < best_i[c])) {
                            best_v[c] = vals[c];
                            best_i[c] = row;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            wbest_v[warp][c] = best_v[c];
            wbest_i[warp][c] = best_i[c];
        }
    }
    __syncthreads();

    if (tid < NC) {
        float bv = __int_as_float(0xff800000);
        int bi = -1;
#pragma unroll
        for (int w = 0; w < WPB; ++w) {
            const int wi = wbest_i[w][tid];
            if (wi >= 0) {
                const float wv = wbest_v[w][tid];
                if (bi < 0 || wv > bv || (wv == bv && wi < bi)) {
                    bv = wv;
                    bi = wi;
                }
            }
        }
        if (bi >= 0) {
            const unsigned long long packed =
                (static_cast<unsigned long long>(float_to_ordered_u32(bv)) << 32) |
                static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(bi));
            atomicMax(&hdr->best_packed[col0 + tid], packed);
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        is_last = (atomicAdd(&hdr->done_ctas, 1u) == gridDim.x - 1u);
    }
    __syncthreads();

    if (!is_last) return;
    __threadfence();

    if (tid < NC) {
        // Read via atomicAdd(..., 0) so the last CTA bypasses any stale L1 cache line written by prior waves.
        const unsigned long long p = atomicAdd(&hdr->best_packed[col0 + tid], 0ull);
        if (p == 0ull) {
            out_ids[col0 + tid] = 0;
            if (out_logits != nullptr) out_logits[col0 + tid] = __int_as_float(0xff800000);
        } else {
            out_ids[col0 + tid] = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(p & 0xffffffffull));
            if (out_logits != nullptr) {
                out_logits[col0 + tid] = ordered_u32_to_float(static_cast<uint32_t>(p >> 32));
            }
        }
    }
    if (tid == 0) {
        hdr->done_ctas = 0u;
    }
}

// ---- Exact full-logits kernel from bit-planes (0-ULP bitwise native_q8_0_mmvq) ----

template <int NB, int NC>
__global__ void __launch_bounds__(WPB * WARP, 2) q80_bp_mmvq_full_kernel(
    const uint8_t* __restrict__ hi_base, std::size_t hi_stride,
    const uint8_t* __restrict__ lo_base, std::size_t lo_stride,
    const Q81Block* __restrict__ x, float* __restrict__ y,
    int n_out, int col0) {

    __shared__ __align__(16) int4 xe[NC][NB * 4];
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    load_xe_shared<NB, NC>(x, col0, xe);
    __syncthreads();

    const int row0 = int(blockIdx.x) * WPB + warp;
    const int stride = int(gridDim.x) * WPB;

    for (int row = row0; row < n_out; row += stride) {
        float vals[NC];
        exact_q80_row_dot<NB, NC, false>(hi_base + std::size_t(row) * hi_stride,
                                         lo_base + std::size_t(row) * lo_stride,
                                         nullptr, xe, lane, vals);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                y[std::size_t(col0 + c) * n_out + row] = vals[c];
            }
        }
    }
}

// ---- Host launch helpers ----

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

int screen_grid_for(int n_out) {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms <= 0) {
        (void) cudaGetLastError();
        sms = 32;
    }
    const int max_blocks = (n_out + WPB - 1) / WPB;
    return std::max(1, std::min(max_blocks, sms * 4));
}

template <int NB, int NC, bool USE_RAW_Q80>
void launch_argmax_chunk(const uint8_t* hi_base, std::size_t hi_stride,
                         const uint8_t* lo_base, std::size_t lo_stride,
                         const Q80Block* raw_q80, const Q81Block* x,
                         int n_out, int col0, BpScratchHdr* hdr, float* ub_buf,
                         int32_t* out_ids, float* out_logits, cudaStream_t s) {
    const int sgrid = screen_grid_for(n_out);
    q80_bp_screen_kernel<NB, NC><<<unsigned(sgrid), WPB * WARP, 0, s>>>(
        hi_base, hi_stride, x, n_out, col0, hdr, ub_buf);

    const int max_ctas = (n_out + kSurvChunk - 1) / kSurvChunk;
    const int egrid = std::max(1, std::min(256, max_ctas));
    const int per_cta = (n_out + egrid - 1) / egrid;
    const int actual_egrid = (n_out + per_cta - 1) / per_cta;

    q80_bp_exact_argmax_kernel<NB, NC, USE_RAW_Q80><<<unsigned(actual_egrid), WPB * WARP, 0, s>>>(
        hi_base, hi_stride, lo_base, lo_stride, raw_q80, x, n_out, col0, per_cta,
        hdr, ub_buf, out_ids, out_logits);
}

template <int NB, bool USE_RAW_Q80>
void dispatch_argmax_nb(const uint8_t* hi_base, std::size_t hi_stride,
                        const uint8_t* lo_base, std::size_t lo_stride,
                        const Q80Block* raw_q80, const Q81Block* x,
                        int n_out, int ncols, void* scratch,
                        int32_t* out_ids, float* out_logits, cudaStream_t s) {
    auto* hdr = reinterpret_cast<BpScratchHdr*>(scratch);
    auto* ub_buf = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + kHdrPaddedBytes);

    q80_bp_init_kernel<<<1, 32, 0, s>>>(hdr, ncols);

    for (int col0 = 0; col0 < ncols; col0 += kChunkCols) {
        const int nc = std::min(kChunkCols, ncols - col0);
        switch (nc) {
            case 1:
                launch_argmax_chunk<NB, 1, USE_RAW_Q80>(hi_base, hi_stride, lo_base, lo_stride, raw_q80, x,
                                                        n_out, col0, hdr, ub_buf, out_ids, out_logits, s);
                break;
            case 2:
                launch_argmax_chunk<NB, 2, USE_RAW_Q80>(hi_base, hi_stride, lo_base, lo_stride, raw_q80, x,
                                                        n_out, col0, hdr, ub_buf, out_ids, out_logits, s);
                break;
            case 3:
                launch_argmax_chunk<NB, 3, USE_RAW_Q80>(hi_base, hi_stride, lo_base, lo_stride, raw_q80, x,
                                                        n_out, col0, hdr, ub_buf, out_ids, out_logits, s);
                break;
            default:
                launch_argmax_chunk<NB, 4, USE_RAW_Q80>(hi_base, hi_stride, lo_base, lo_stride, raw_q80, x,
                                                        n_out, col0, hdr, ub_buf, out_ids, out_logits, s);
                break;
        }
    }
}

template <int NB>
void dispatch_mmvq_nb(const uint8_t* hi_base, std::size_t hi_stride,
                      const uint8_t* lo_base, std::size_t lo_stride,
                      const Q81Block* x, float* y, int n_out, int ncols, cudaStream_t s) {
    const int grid = screen_grid_for(n_out);
    for (int col0 = 0; col0 < ncols; col0 += kChunkCols) {
        const int nc = std::min(kChunkCols, ncols - col0);
        switch (nc) {
            case 1:
                q80_bp_mmvq_full_kernel<NB, 1><<<unsigned(grid), WPB * WARP, 0, s>>>(
                    hi_base, hi_stride, lo_base, lo_stride, x, y, n_out, col0);
                break;
            case 2:
                q80_bp_mmvq_full_kernel<NB, 2><<<unsigned(grid), WPB * WARP, 0, s>>>(
                    hi_base, hi_stride, lo_base, lo_stride, x, y, n_out, col0);
                break;
            case 3:
                q80_bp_mmvq_full_kernel<NB, 3><<<unsigned(grid), WPB * WARP, 0, s>>>(
                    hi_base, hi_stride, lo_base, lo_stride, x, y, n_out, col0);
                break;
            default:
                q80_bp_mmvq_full_kernel<NB, 4><<<unsigned(grid), WPB * WARP, 0, s>>>(
                    hi_base, hi_stride, lo_base, lo_stride, x, y, n_out, col0);
                break;
        }
    }
}

void validate_args(int n_in, int n_out, int ncols, const char* who) {
    if (!q80_bp_supported(n_in, ncols) || n_out <= 0) {
        throw std::invalid_argument(std::string(who) + ": unsupported shape (n_in=" +
                                    std::to_string(n_in) + ", n_out=" + std::to_string(n_out) +
                                    ", ncols=" + std::to_string(ncols) + ")");
    }
}

}  // namespace

bool q80_bp_supported(int n_in, int ncols) noexcept {
    return (n_in == 2048 || n_in == 2560) && ncols >= 1 && ncols <= kQ80BpMaxCols;
}

std::size_t q80_bp_hi_bytes(int n_in, int n_out) noexcept {
    if ((n_in != 2048 && n_in != 2560) || n_out <= 0) return 0;
    return std::size_t(n_out) * std::size_t(n_in / 32) * 26u;
}

std::size_t q80_bp_lo_bytes(int n_in, int n_out) noexcept {
    if ((n_in != 2048 && n_in != 2560) || n_out <= 0) return 0;
    return std::size_t(n_out) * std::size_t(n_in / 32) * 8u;
}

std::size_t q80_bp_scratch_bytes(int n_out, int max_cols) noexcept {
    if (n_out <= 0 || max_cols <= 0) return 0;
    const int mc = std::min(max_cols, kQ80BpMaxCols);
    return kHdrPaddedBytes + std::size_t(mc) * std::size_t(n_out) * sizeof(float);
}

void q80_bp_pack_split(const void* q80_src, void* hi_plane, void* lo_plane,
                       int n_in, int n_out, void* stream) {
    validate_args(n_in, n_out, 1, "q80_bp_pack_split");
    if (!q80_src || !hi_plane || !lo_plane) throw std::invalid_argument("q80_bp_pack_split: null pointer");
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t nb = std::size_t(n_in / 32);
    if (n_in == 2048) {
        q80_bp_pack_kernel<64, 0><<<unsigned(n_out), 64, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), nb * 26u,
            static_cast<uint8_t*>(lo_plane), nb * 8u);
    } else {
        q80_bp_pack_kernel<80, 0><<<unsigned(n_out), 80, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), nb * 26u,
            static_cast<uint8_t*>(lo_plane), nb * 8u);
    }
    check_cuda("q80_bp_pack_split");
}

void q80_bp_pack_hi(const void* q80_src, void* hi_plane,
                    int n_in, int n_out, void* stream) {
    validate_args(n_in, n_out, 1, "q80_bp_pack_hi");
    if (!q80_src || !hi_plane) throw std::invalid_argument("q80_bp_pack_hi: null pointer");
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t nb = std::size_t(n_in / 32);
    if (n_in == 2048) {
        q80_bp_pack_kernel<64, 1><<<unsigned(n_out), 64, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), nb * 26u,
            nullptr, 0u);
    } else {
        q80_bp_pack_kernel<80, 1><<<unsigned(n_out), 80, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), nb * 26u,
            nullptr, 0u);
    }
    check_cuda("q80_bp_pack_hi");
}

void q80_bp_pack_inplace(void* q80_weights, int n_in, int n_out, void* stream) {
    validate_args(n_in, n_out, 1, "q80_bp_pack_inplace");
    if (!q80_weights) throw std::invalid_argument("q80_bp_pack_inplace: null pointer");
    const auto s = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(q80_weights);
    if (n_in == 2048) {
        q80_bp_pack_inplace_kernel<64><<<unsigned(n_out), 64, 0, s>>>(base);
    } else {
        q80_bp_pack_inplace_kernel<80><<<unsigned(n_out), 80, 0, s>>>(base);
    }
    check_cuda("q80_bp_pack_inplace");
}

void q80_bp_unpack_inplace(void* bp_weights, int n_in, int n_out, void* stream) {
    validate_args(n_in, n_out, 1, "q80_bp_unpack_inplace");
    if (!bp_weights) throw std::invalid_argument("q80_bp_unpack_inplace: null pointer");
    const auto s = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(bp_weights);
    if (n_in == 2048) {
        q80_bp_unpack_inplace_kernel<64><<<unsigned(n_out), 64, 0, s>>>(base);
    } else {
        q80_bp_unpack_inplace_kernel<80><<<unsigned(n_out), 80, 0, s>>>(base);
    }
    check_cuda("q80_bp_unpack_inplace");
}

void q80_bp_argmax_split(const void* hi_plane, const void* lo_plane, const void* x_q8_1,
                         int n_in, int n_out, int ncols, void* scratch,
                         int32_t* out_ids, float* out_logits, void* stream) {
    validate_args(n_in, n_out, ncols, "q80_bp_argmax_split");
    if (!hi_plane || !lo_plane || !x_q8_1 || !scratch || !out_ids) {
        throw std::invalid_argument("q80_bp_argmax_split: null pointer");
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t nb = std::size_t(n_in / 32);
    if (n_in == 2048) {
        dispatch_argmax_nb<64, false>(static_cast<const uint8_t*>(hi_plane), nb * 26u,
                                      static_cast<const uint8_t*>(lo_plane), nb * 8u,
                                      nullptr, static_cast<const Q81Block*>(x_q8_1),
                                      n_out, ncols, scratch, out_ids, out_logits, s);
    } else {
        dispatch_argmax_nb<80, false>(static_cast<const uint8_t*>(hi_plane), nb * 26u,
                                      static_cast<const uint8_t*>(lo_plane), nb * 8u,
                                      nullptr, static_cast<const Q81Block*>(x_q8_1),
                                      n_out, ncols, scratch, out_ids, out_logits, s);
    }
    check_cuda("q80_bp_argmax_split");
}

void q80_bp_argmax_inplace(const void* bp_weights, const void* x_q8_1,
                           int n_in, int n_out, int ncols, void* scratch,
                           int32_t* out_ids, float* out_logits, void* stream) {
    validate_args(n_in, n_out, ncols, "q80_bp_argmax_inplace");
    if (!bp_weights || !x_q8_1 || !scratch || !out_ids) {
        throw std::invalid_argument("q80_bp_argmax_inplace: null pointer");
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t nb = std::size_t(n_in / 32);
    const auto* base = static_cast<const uint8_t*>(bp_weights);
    if (n_in == 2048) {
        dispatch_argmax_nb<64, false>(base, nb * 34u, base + nb * 26u, nb * 34u,
                                      nullptr, static_cast<const Q81Block*>(x_q8_1),
                                      n_out, ncols, scratch, out_ids, out_logits, s);
    } else {
        dispatch_argmax_nb<80, false>(base, nb * 34u, base + nb * 26u, nb * 34u,
                                      nullptr, static_cast<const Q81Block*>(x_q8_1),
                                      n_out, ncols, scratch, out_ids, out_logits, s);
    }
    check_cuda("q80_bp_argmax_inplace");
}

void q80_bp_argmax_with_q80(const void* hi_plane, const void* raw_q80, const void* x_q8_1,
                            int n_in, int n_out, int ncols, void* scratch,
                            int32_t* out_ids, float* out_logits, void* stream) {
    validate_args(n_in, n_out, ncols, "q80_bp_argmax_with_q80");
    if (!hi_plane || !raw_q80 || !x_q8_1 || !scratch || !out_ids) {
        throw std::invalid_argument("q80_bp_argmax_with_q80: null pointer");
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t nb = std::size_t(n_in / 32);
    if (n_in == 2048) {
        dispatch_argmax_nb<64, true>(static_cast<const uint8_t*>(hi_plane), nb * 26u,
                                     nullptr, 0u, static_cast<const Q80Block*>(raw_q80),
                                     static_cast<const Q81Block*>(x_q8_1),
                                     n_out, ncols, scratch, out_ids, out_logits, s);
    } else {
        dispatch_argmax_nb<80, true>(static_cast<const uint8_t*>(hi_plane), nb * 26u,
                                     nullptr, 0u, static_cast<const Q80Block*>(raw_q80),
                                     static_cast<const Q81Block*>(x_q8_1),
                                     n_out, ncols, scratch, out_ids, out_logits, s);
    }
    check_cuda("q80_bp_argmax_with_q80");
}

void q80_bp_mmvq_split(const void* hi_plane, const void* lo_plane, const void* x_q8_1,
                       float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_args(n_in, n_out, ncols, "q80_bp_mmvq_split");
    if (!hi_plane || !lo_plane || !x_q8_1 || !y) {
        throw std::invalid_argument("q80_bp_mmvq_split: null pointer");
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t nb = std::size_t(n_in / 32);
    if (n_in == 2048) {
        dispatch_mmvq_nb<64>(static_cast<const uint8_t*>(hi_plane), nb * 26u,
                             static_cast<const uint8_t*>(lo_plane), nb * 8u,
                             static_cast<const Q81Block*>(x_q8_1), y, n_out, ncols, s);
    } else {
        dispatch_mmvq_nb<80>(static_cast<const uint8_t*>(hi_plane), nb * 26u,
                             static_cast<const uint8_t*>(lo_plane), nb * 8u,
                             static_cast<const Q81Block*>(x_q8_1), y, n_out, ncols, s);
    }
    check_cuda("q80_bp_mmvq_split");
}

void q80_bp_mmvq_inplace(const void* bp_weights, const void* x_q8_1,
                         float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_args(n_in, n_out, ncols, "q80_bp_mmvq_inplace");
    if (!bp_weights || !x_q8_1 || !y) {
        throw std::invalid_argument("q80_bp_mmvq_inplace: null pointer");
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t nb = std::size_t(n_in / 32);
    const auto* base = static_cast<const uint8_t*>(bp_weights);
    if (n_in == 2048) {
        dispatch_mmvq_nb<64>(base, nb * 34u, base + nb * 26u, nb * 34u,
                             static_cast<const Q81Block*>(x_q8_1), y, n_out, ncols, s);
    } else {
        dispatch_mmvq_nb<80>(base, nb * 34u, base + nb * 26u, nb * 34u,
                             static_cast<const Q81Block*>(x_q8_1), y, n_out, ncols, s);
    }
    check_cuda("q80_bp_mmvq_inplace");
}

void q80_bp_get_survivors(const void* scratch, int ncols, uint32_t* out_counts, void* stream) {
    if (!scratch || !out_counts || ncols <= 0) return;
    const int nc = std::min(ncols, kQ80BpMaxCols);
    const auto* hdr = static_cast<const BpScratchHdr*>(scratch);
    const auto s = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(out_counts, hdr->survivors, std::size_t(nc) * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        throw std::runtime_error(std::string("q80_bp_get_survivors: ") +
                                 cudaGetErrorString(cudaGetLastError()));
    }
}

}  // namespace strata::kernels

// src/kernels/cuda/q80_bitplane_head.cu - see include/strata/kernels/q80_bitplane_head.hpp.
//
// Compile with --use_fast_math (same as native_mmvq.cu) so Stage-2 and full-logits Q8_0 x Q8_1
// dot products match native_q8_0_mmvq / native_mmvq_il bit-for-bit (0-ULP) on sm_86, sm_89, and sm_120.
//
// Contiguous 3-plane progressive 4+2+2 bit-plane layout (ZERO extra permanent weight VRAM, ZERO stride holes):
//   hi_plane (n_out * NB * 26 B = 76.47% of Q8_0):
//     Plane 0 (n_out * NB * 18 B = 52.94% of Q8_0):
//       [hi4_tiled : n_full_tiles * NB * 256 B]  (uint2[n_full_tiles * NB * 32], Strata 16-row tile layout)
//       [tail_hi4  : rem          * NB *  16 B]  (uint32_t[rem * NB * 4])
//       [d_tiled   : n_full_tiles * NB *  32 B]  (uint16_t[n_full_tiles * NB * 16])
//       [tail_d    : rem          * NB *   2 B]  (uint16_t[rem * NB])
//     Plane 1 (n_out * NB * 8 B = 23.53% of Q8_0, immediately after Plane 0):
//       [mid2_tiled: n_full_tiles * NB * 128 B]  (uint32_t[n_full_tiles * NB * 32], 4x2-bit per row-half)
//       [tail_mid2 : rem          * NB *   8 B]  (uint16_t[rem * NB * 4])
//   lo_plane (n_out * NB * 8 B = 23.53% of Q8_0, immediately after hi_plane in inplace mode):
//     Plane 2:
//       [lo2_tiled : n_full_tiles * NB * 128 B]  (uint32_t[n_full_tiles * NB * 32], matching mid2_tiled)
//       [tail_lo2  : rem          * NB *   8 B]  (uint16_t[rem * NB * 4])
//   Total = 18 + 8 + 8 = 34 B/block == exact GGUF Q8_0 allocation for EVERY n_out > 0.
#include "strata/core/emulate.hpp"
#include "strata/core/tc_sm75.hpp"
#include "strata/kernels/q80_bitplane_head.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int WARP = 32;
constexpr int WPB_FULL = 8;        // 256 threads/CTA for full exact mmvq
constexpr int kFullChunkCols = 4;  // legacy opt-out chunk size (STRATA_Q80_BP_WIDE_FULL=0)
constexpr int kMaxNb = 80;         // NB=64 (N=2048) or NB=80 (N=2560)
constexpr int kRhoGroups = 8;      // 8-group Cauchy-Schwarz residual bounds (8 or 10 blocks/group)
constexpr std::size_t kMaxStageBytes = std::size_t(16u) << 20;  // <= 16 MiB transient repack staging

#if defined(__HIPCC__)
template <typename T>
__device__ __forceinline__ T ld_stream(const T* p) { return *p; }
#else
template <typename T>
__device__ __forceinline__ T ld_stream(const T* p) { return __ldcs(p); }
#endif

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750)
#define STRATA_Q80_BP_SM80 1
#else
#define STRATA_Q80_BP_SM80 0
#endif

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
    uint32_t best_lb4_u[kQ80BpMaxCols];
    uint32_t best_lb6_u[kQ80BpMaxCols];
    uint32_t bad_col[kQ80BpMaxCols];
    uint32_t nonfinite_col[kQ80BpMaxCols];
    uint32_t survivors[kQ80BpMaxCols];
    uint32_t done_ctas_col[kQ80BpMaxCols];
    uint32_t done_cols;
    uint32_t any_nonfinite;
    uint32_t _pad[2];
    unsigned long long best_packed[kQ80BpMaxCols];
    unsigned long long seed_best[kQ80BpMaxCols];
    float x_norm[kQ80BpMaxCols];
    float x_norm_sb[kQ80BpMaxCols * kRhoGroups];
    float x_sum[kQ80BpMaxCols * kMaxNb];  // dx * sum(xq)
    float x_abs[kQ80BpMaxCols * kMaxNb];  // |dx| * sum(|xq|)
};

constexpr std::size_t align256(std::size_t n) noexcept {
    return (n + 255u) & ~std::size_t(255u);
}

constexpr std::size_t kHdrPaddedBytes = align256(sizeof(BpScratchHdr));

// ---- Per-weight-buffer cached exact Cauchy-Schwarz residual L2 norms ----
// Stores FP32 float2{rho4, rho2} plus 8-group FP16 rounded-UP rho4_sb[n_out * 8] (16 B/row, uint4-aligned).
// Computed ONCE during pack_inplace / pack_split / pack_hi (BEFORE CUDA graph capture) so argmax
// inside CUDA graphs never allocates or synchronizes. Freed on unpack_inplace or process exit.

struct RhoCacheEntry {
    float2* d_rho = nullptr;
    uint16_t* d_rho4_sb = nullptr;
    int n_in = 0;
    int n_out = 0;
    int device = 0;
};

struct RhoCache {
    std::mutex mu;
    std::unordered_map<const void*, RhoCacheEntry> entries;

    ~RhoCache() {
        // Best-effort cleanup at process exit; ignore errors if CUDA runtime already tore down.
        for (auto& kv : entries) {
            if (kv.second.d_rho != nullptr) {
                (void) cudaFree(kv.second.d_rho);
            }
            if (kv.second.d_rho4_sb != nullptr) {
                (void) cudaFree(kv.second.d_rho4_sb);
            }
        }
        entries.clear();
    }

    void acquire(const void* key, int n_in, int n_out, float2*& out_rho, uint16_t*& out_rho4_sb) {
        out_rho = nullptr;
        out_rho4_sb = nullptr;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            dev = 0;
        }
        std::lock_guard<std::mutex> lock(mu);
        auto it = entries.find(key);
        if (it != entries.end()) {
            if (it->second.n_out == n_out && it->second.device == dev && it->second.d_rho != nullptr) {
                it->second.n_in = n_in;
                if (it->second.d_rho4_sb == nullptr) {
                    uint16_t* sb_ptr = nullptr;
                    if (cudaMalloc(&sb_ptr, std::size_t(n_out) * kRhoGroups * sizeof(uint16_t)) == cudaSuccess) {
                        it->second.d_rho4_sb = sb_ptr;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                out_rho = it->second.d_rho;
                out_rho4_sb = it->second.d_rho4_sb;
                return;
            }
            if (it->second.d_rho != nullptr) {
                (void) cudaFree(it->second.d_rho);
            }
            if (it->second.d_rho4_sb != nullptr) {
                (void) cudaFree(it->second.d_rho4_sb);
            }
            entries.erase(it);
        }
        float2* ptr = nullptr;
        if (cudaMalloc(&ptr, std::size_t(n_out) * sizeof(float2)) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        uint16_t* sb_ptr = nullptr;
        if (cudaMalloc(&sb_ptr, std::size_t(n_out) * kRhoGroups * sizeof(uint16_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            sb_ptr = nullptr;
        }
        entries.emplace(key, RhoCacheEntry{ptr, sb_ptr, n_in, n_out, dev});
        out_rho = ptr;
        out_rho4_sb = sb_ptr;
    }

    void lookup(const void* key, int n_in, int n_out, const float2*& out_rho, const uint16_t*& out_rho4_sb) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = entries.find(key);
        if (it != entries.end() && it->second.n_in == n_in && it->second.n_out == n_out) {
            out_rho = it->second.d_rho;
            out_rho4_sb = it->second.d_rho4_sb;
            return;
        }
        out_rho = nullptr;
        out_rho4_sb = nullptr;
    }

    void release(const void* key) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = entries.find(key);
        if (it != entries.end()) {
            if (it->second.d_rho != nullptr) {
                (void) cudaFree(it->second.d_rho);
            }
            if (it->second.d_rho4_sb != nullptr) {
                (void) cudaFree(it->second.d_rho4_sb);
            }
            entries.erase(it);
        }
    }
};

RhoCache& rho_cache() {
    static RhoCache cache;
    return cache;
}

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

__device__ __forceinline__ unsigned long long pack_val_row(float val, int row) {
    return (static_cast<unsigned long long>(float_to_ordered_u32(val)) << 32) |
           static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(row));
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (isnan_bits(v)) return 0x7E00u;
    if (!(v > 0.0f)) return 0u;
    if (!isfinite_bits(v) || v >= 65504.0f) return 0x7C00u;
    uint16_t h = f16_from_f32(v);
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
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

// Pack 4 signed int8 high nibbles (bits 4..7) into 16 bits.
__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = static_cast<uint16_t>((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = static_cast<uint16_t>((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = static_cast<uint16_t>((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = static_cast<uint16_t>((qs[k0 + 3] >> 4) & 0xF);
    return static_cast<uint16_t>(h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

// Pack 4 2-bit mid slices ((qs >> 2) & 3) into 8 bits.
__device__ __forceinline__ uint8_t pack_q8_mid2(const int8_t* qs, int k0) {
    const uint8_t m0 = static_cast<uint8_t>((qs[k0 + 0] >> 2) & 0x3);
    const uint8_t m1 = static_cast<uint8_t>((qs[k0 + 1] >> 2) & 0x3);
    const uint8_t m2 = static_cast<uint8_t>((qs[k0 + 2] >> 2) & 0x3);
    const uint8_t m3 = static_cast<uint8_t>((qs[k0 + 3] >> 2) & 0x3);
    return static_cast<uint8_t>(m0 | (m1 << 2) | (m2 << 4) | (m3 << 6));
}

// Pack 4 2-bit low slices (qs & 3) into 8 bits.
__device__ __forceinline__ uint8_t pack_q8_lo2(const int8_t* qs, int k0) {
    const uint8_t l0 = static_cast<uint8_t>(qs[k0 + 0] & 0x3);
    const uint8_t l1 = static_cast<uint8_t>(qs[k0 + 1] & 0x3);
    const uint8_t l2 = static_cast<uint8_t>(qs[k0 + 2] & 0x3);
    const uint8_t l3 = static_cast<uint8_t>(qs[k0 + 3] & 0x3);
    return static_cast<uint8_t>(l0 | (l1 << 2) | (l2 << 4) | (l3 << 6));
}

// Sign-extend 4 packed 4-bit two's-complement nibbles into 4 packed int8 bytes for s8 MMA / DP4A.
__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = static_cast<uint32_t>(p & 0x000Fu) |
                       (static_cast<uint32_t>(p & 0x00F0u) << 4) |
                       (static_cast<uint32_t>(p & 0x0F00u) << 8) |
                       (static_cast<uint32_t>(p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

// Zero-extend 4 packed 2-bit unsigned values [0..3] into 4 packed int8 bytes for s8 MMA / DP4A.
__device__ __forceinline__ uint32_t unpack_u2x4(uint8_t p) {
    return static_cast<uint32_t>(p & 0x03u) |
           (static_cast<uint32_t>(p & 0x0Cu) << 6) |
           (static_cast<uint32_t>(p & 0x30u) << 12) |
           (static_cast<uint32_t>(p & 0xC0u) << 18);
}

// Losslessly recombine 4 packed hi4 + mid2 + lo2 slices into 4 exact int8 bytes.
__device__ __forceinline__ int recombine_q8x4_422(uint16_t hp, uint8_t mp, uint8_t lp) {
    const uint32_t h = (static_cast<uint32_t>(hp & 0x000Fu) << 4) |
                       (static_cast<uint32_t>(hp & 0x00F0u) << 8) |
                       (static_cast<uint32_t>(hp & 0x0F00u) << 12) |
                       (static_cast<uint32_t>(hp & 0xF000u) << 16);
    const uint32_t m = (static_cast<uint32_t>(mp & 0x03u) << 2) |
                       (static_cast<uint32_t>(mp & 0x0Cu) << 8) |
                       (static_cast<uint32_t>(mp & 0x30u) << 14) |
                       (static_cast<uint32_t>(mp & 0xC0u) << 20);
    const uint32_t l = static_cast<uint32_t>(lp & 0x03u) |
                       (static_cast<uint32_t>(lp & 0x0Cu) << 6) |
                       (static_cast<uint32_t>(lp & 0x30u) << 12) |
                       (static_cast<uint32_t>(lp & 0xC0u) << 18);
    return static_cast<int>(h | m | l);
}

#if STRATA_Q80_BP_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a3), "r"(b1));
#endif
}
#endif

// ---- Contiguous 3-Plane (4+2+2) Pack / Unpack Kernels (with exact double-precision rho4 & rho2) ----

template <int NB, bool WRITE_LO>
__global__ void __launch_bounds__(256) q80_bp_pack_chunk_kernel(
    const uint8_t* __restrict__ src_q80,
    uint8_t* __restrict__ hi_base,
    uint8_t* __restrict__ lo_base,
    float2* __restrict__ rho_out,
    uint16_t* __restrict__ rho4_sb_out,
    int n_out, int tile_start, int n_chunk_tiles) {

    constexpr int kBpg = NB / kRhoGroups;
    static_assert(NB % kRhoGroups == 0, "NB must be divisible by kRhoGroups");

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int local_tile = int(blockIdx.x) * 8 + warp;
    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = tile_start + local_tile;
    if (local_tile >= n_chunk_tiles || tile >= n_tiles) return;

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int local_r0 = local_tile * 16 + g;
    const int local_r1 = local_r0 + 8;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    constexpr std::size_t kQ80RowBytes = std::size_t(NB) * 34u;
    const uint8_t* src0 = src_q80 + std::size_t(v0 ? local_r0 : 0) * kQ80RowBytes;
    const uint8_t* src1 = src_q80 + std::size_t(v1 ? local_r1 : 0) * kQ80RowBytes;

    // Plane 0 (18 B/blk): [hi4_tiled | tail_hi4 | d_tiled | tail_d]
    auto* hi4_tiled = reinterpret_cast<uint2*>(hi_base);
    auto* tail_hi4 = reinterpret_cast<uint32_t*>(hi_base + std::size_t(n_full_tiles) * NB * 256u);
    auto* d_tiled = reinterpret_cast<uint16_t*>(hi_base + std::size_t(n_out) * NB * 16u);
    auto* tail_d = d_tiled + std::size_t(n_full_tiles) * NB * 16u;

    // Plane 1 (8 B/blk, immediately after Plane 0 inside hi_plane): [mid2_tiled | tail_mid2]
    uint8_t* mid2_base = hi_base + std::size_t(n_out) * NB * 18u;
    auto* mid2_tiled = reinterpret_cast<uint32_t*>(mid2_base);
    auto* tail_mid2 = reinterpret_cast<uint16_t*>(mid2_base + std::size_t(n_full_tiles) * NB * 128u);

    // Plane 2 (8 B/blk, in lo_plane): [lo2_tiled | tail_lo2]
    uint32_t* lo2_tiled = WRITE_LO ? reinterpret_cast<uint32_t*>(lo_base) : nullptr;
    uint16_t* tail_lo2 = WRITE_LO ? reinterpret_cast<uint16_t*>(lo_base + std::size_t(n_full_tiles) * NB * 128u) : nullptr;

    const bool want_rho = (rho_out != nullptr || rho4_sb_out != nullptr);
    double err4_sq0 = 0.0, err2_sq0 = 0.0;
    double err4_sq1 = 0.0, err2_sq1 = 0.0;

    if (tile < n_full_tiles) {
        const std::size_t tile_blk0 = std::size_t(tile) * std::size_t(NB);
        for (int grp = 0; grp < kRhoGroups; ++grp) {
            double g_err4_sq0 = 0.0, g_err4_sq1 = 0.0;
            const int b_end = (grp + 1) * kBpg;
            for (int b = grp * kBpg; b < b_end; ++b) {
                const uint8_t* blk0 = src0 + std::size_t(b) * 34u;
                const uint8_t* blk1 = src1 + std::size_t(b) * 34u;
                const uint16_t d0 = static_cast<uint16_t>(blk0[0]) | (static_cast<uint16_t>(blk0[1]) << 8);
                const uint16_t d1 = static_cast<uint16_t>(blk1[0]) | (static_cast<uint16_t>(blk1[1]) << 8);
                const int8_t* qs0 = reinterpret_cast<const int8_t*>(blk0 + 2);
                const int8_t* qs1 = reinterpret_cast<const int8_t*>(blk1 + 2);

                const uint16_t h00 = pack_q8_hi4(qs0, tig * 4);
                const uint16_t h01 = pack_q8_hi4(qs0, 16 + tig * 4);
                const uint16_t h10 = pack_q8_hi4(qs1, tig * 4);
                const uint16_t h11 = pack_q8_hi4(qs1, 16 + tig * 4);

                const uint8_t m00 = pack_q8_mid2(qs0, tig * 4);
                const uint8_t m01 = pack_q8_mid2(qs0, 16 + tig * 4);
                const uint8_t m10 = pack_q8_mid2(qs1, tig * 4);
                const uint8_t m11 = pack_q8_mid2(qs1, 16 + tig * 4);

                const std::size_t tb = tile_blk0 + std::size_t(b);
                hi4_tiled[tb * 32u + std::size_t(lane)] = make_uint2(
                    static_cast<uint32_t>(h00) | (static_cast<uint32_t>(h10) << 16),
                    static_cast<uint32_t>(h01) | (static_cast<uint32_t>(h11) << 16));
                mid2_tiled[tb * 32u + std::size_t(lane)] =
                    static_cast<uint32_t>(m00) |
                    (static_cast<uint32_t>(m10) << 8) |
                    (static_cast<uint32_t>(m01) << 16) |
                    (static_cast<uint32_t>(m11) << 24);
                if (tig == 0) {
                    d_tiled[tb * 16u + std::size_t(g)] = d0;
                    d_tiled[tb * 16u + std::size_t(8 + g)] = d1;
                }
                if constexpr (WRITE_LO) {
                    const uint8_t l00 = pack_q8_lo2(qs0, tig * 4);
                    const uint8_t l01 = pack_q8_lo2(qs0, 16 + tig * 4);
                    const uint8_t l10 = pack_q8_lo2(qs1, tig * 4);
                    const uint8_t l11 = pack_q8_lo2(qs1, 16 + tig * 4);
                    lo2_tiled[tb * 32u + std::size_t(lane)] =
                        static_cast<uint32_t>(l00) |
                        (static_cast<uint32_t>(l10) << 8) |
                        (static_cast<uint32_t>(l01) << 16) |
                        (static_cast<uint32_t>(l11) << 24);
                }

                if (want_rho) {
                    const double df0 = static_cast<double>(__half2float(__ushort_as_half(d0)));
                    const double df1 = static_cast<double>(__half2float(__ushort_as_half(d1)));
                    int s4_0 = 0, s2_0 = 0, s4_1 = 0, s2_1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int a0 = static_cast<int>(qs0[tig * 4 + j]);
                        const int b0 = static_cast<int>(qs0[16 + tig * 4 + j]);
                        const int r4_a0 = 2 * (a0 & 15) - 15;
                        const int r4_b0 = 2 * (b0 & 15) - 15;
                        const int r2_a0 = 2 * (a0 & 3) - 3;
                        const int r2_b0 = 2 * (b0 & 3) - 3;
                        s4_0 += r4_a0 * r4_a0 + r4_b0 * r4_b0;
                        s2_0 += r2_a0 * r2_a0 + r2_b0 * r2_b0;

                        const int a1 = static_cast<int>(qs1[tig * 4 + j]);
                        const int b1 = static_cast<int>(qs1[16 + tig * 4 + j]);
                        const int r4_a1 = 2 * (a1 & 15) - 15;
                        const int r4_b1 = 2 * (b1 & 15) - 15;
                        const int r2_a1 = 2 * (a1 & 3) - 3;
                        const int r2_b1 = 2 * (b1 & 3) - 3;
                        s4_1 += r4_a1 * r4_a1 + r4_b1 * r4_b1;
                        s2_1 += r2_a1 * r2_a1 + r2_b1 * r2_b1;
                    }
                    const double d0_sq = 0.25 * df0 * df0;
                    const double d1_sq = 0.25 * df1 * df1;
                    const double e4_0 = d0_sq * static_cast<double>(s4_0);
                    const double e4_1 = d1_sq * static_cast<double>(s4_1);
                    g_err4_sq0 += e4_0;
                    g_err4_sq1 += e4_1;
                    err4_sq0 += e4_0;
                    err2_sq0 += d0_sq * static_cast<double>(s2_0);
                    err4_sq1 += e4_1;
                    err2_sq1 += d1_sq * static_cast<double>(s2_1);
                }
            }
            if (rho4_sb_out != nullptr) {
                g_err4_sq0 += __shfl_xor_sync(0xffffffffu, g_err4_sq0, 1);
                g_err4_sq0 += __shfl_xor_sync(0xffffffffu, g_err4_sq0, 2);
                g_err4_sq1 += __shfl_xor_sync(0xffffffffu, g_err4_sq1, 1);
                g_err4_sq1 += __shfl_xor_sync(0xffffffffu, g_err4_sq1, 2);
                if (tig == 0) {
                    if (v0) rho4_sb_out[std::size_t(r0) * kRhoGroups + std::size_t(grp)] =
                        f32_to_f16_round_up(static_cast<float>(sqrt(g_err4_sq0) * (1.0 + 1e-6)));
                    if (v1) rho4_sb_out[std::size_t(r1) * kRhoGroups + std::size_t(grp)] =
                        f32_to_f16_round_up(static_cast<float>(sqrt(g_err4_sq1) * (1.0 + 1e-6)));
                }
            }
        }
    } else {
        // Single partial tail tile: pack rem = (n_out & 15) rows compactly at end of each sub-plane.
        for (int grp = 0; grp < kRhoGroups; ++grp) {
            double g_err4_sq0 = 0.0, g_err4_sq1 = 0.0;
            const int b_end = (grp + 1) * kBpg;
            for (int b = grp * kBpg; b < b_end; ++b) {
                if (v0) {
                    const uint8_t* blk0 = src0 + std::size_t(b) * 34u;
                    const uint16_t d0 = static_cast<uint16_t>(blk0[0]) | (static_cast<uint16_t>(blk0[1]) << 8);
                    const int8_t* qs0 = reinterpret_cast<const int8_t*>(blk0 + 2);
                    const uint16_t h00 = pack_q8_hi4(qs0, tig * 4);
                    const uint16_t h01 = pack_q8_hi4(qs0, 16 + tig * 4);
                    const uint8_t m00 = pack_q8_mid2(qs0, tig * 4);
                    const uint8_t m01 = pack_q8_mid2(qs0, 16 + tig * 4);
                    const std::size_t idx = std::size_t(g) * std::size_t(NB) + std::size_t(b);
                    tail_hi4[idx * 4u + std::size_t(tig)] =
                        static_cast<uint32_t>(h00) | (static_cast<uint32_t>(h01) << 16);
                    tail_mid2[idx * 4u + std::size_t(tig)] =
                        static_cast<uint16_t>(m00) | (static_cast<uint16_t>(m01) << 8);
                    if (tig == 0) tail_d[idx] = d0;
                    if constexpr (WRITE_LO) {
                        const uint8_t l00 = pack_q8_lo2(qs0, tig * 4);
                        const uint8_t l01 = pack_q8_lo2(qs0, 16 + tig * 4);
                        tail_lo2[idx * 4u + std::size_t(tig)] =
                            static_cast<uint16_t>(l00) | (static_cast<uint16_t>(l01) << 8);
                    }
                    if (want_rho) {
                        const double df0 = static_cast<double>(__half2float(__ushort_as_half(d0)));
                        int s4_0 = 0, s2_0 = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int a0 = static_cast<int>(qs0[tig * 4 + j]);
                            const int b0 = static_cast<int>(qs0[16 + tig * 4 + j]);
                            const int r4_a0 = 2 * (a0 & 15) - 15;
                            const int r4_b0 = 2 * (b0 & 15) - 15;
                            const int r2_a0 = 2 * (a0 & 3) - 3;
                            const int r2_b0 = 2 * (b0 & 3) - 3;
                            s4_0 += r4_a0 * r4_a0 + r4_b0 * r4_b0;
                            s2_0 += r2_a0 * r2_a0 + r2_b0 * r2_b0;
                        }
                        const double d0_sq = 0.25 * df0 * df0;
                        const double e4_0 = d0_sq * static_cast<double>(s4_0);
                        g_err4_sq0 += e4_0;
                        err4_sq0 += e4_0;
                        err2_sq0 += d0_sq * static_cast<double>(s2_0);
                    }
                }
                if (v1) {
                    const uint8_t* blk1 = src1 + std::size_t(b) * 34u;
                    const uint16_t d1 = static_cast<uint16_t>(blk1[0]) | (static_cast<uint16_t>(blk1[1]) << 8);
                    const int8_t* qs1 = reinterpret_cast<const int8_t*>(blk1 + 2);
                    const uint16_t h10 = pack_q8_hi4(qs1, tig * 4);
                    const uint16_t h11 = pack_q8_hi4(qs1, 16 + tig * 4);
                    const uint8_t m10 = pack_q8_mid2(qs1, tig * 4);
                    const uint8_t m11 = pack_q8_mid2(qs1, 16 + tig * 4);
                    const std::size_t idx = std::size_t(8 + g) * std::size_t(NB) + std::size_t(b);
                    tail_hi4[idx * 4u + std::size_t(tig)] =
                        static_cast<uint32_t>(h10) | (static_cast<uint32_t>(h11) << 16);
                    tail_mid2[idx * 4u + std::size_t(tig)] =
                        static_cast<uint16_t>(m10) | (static_cast<uint16_t>(m11) << 8);
                    if (tig == 0) tail_d[idx] = d1;
                    if constexpr (WRITE_LO) {
                        const uint8_t l10 = pack_q8_lo2(qs1, tig * 4);
                        const uint8_t l11 = pack_q8_lo2(qs1, 16 + tig * 4);
                        tail_lo2[idx * 4u + std::size_t(tig)] =
                            static_cast<uint16_t>(l10) | (static_cast<uint16_t>(l11) << 8);
                    }
                    if (want_rho) {
                        const double df1 = static_cast<double>(__half2float(__ushort_as_half(d1)));
                        int s4_1 = 0, s2_1 = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int a1 = static_cast<int>(qs1[tig * 4 + j]);
                            const int b1 = static_cast<int>(qs1[16 + tig * 4 + j]);
                            const int r4_a1 = 2 * (a1 & 15) - 15;
                            const int r4_b1 = 2 * (b1 & 15) - 15;
                            const int r2_a1 = 2 * (a1 & 3) - 3;
                            const int r2_b1 = 2 * (b1 & 3) - 3;
                            s4_1 += r4_a1 * r4_a1 + r4_b1 * r4_b1;
                            s2_1 += r2_a1 * r2_a1 + r2_b1 * r2_b1;
                        }
                        const double d1_sq = 0.25 * df1 * df1;
                        const double e4_1 = d1_sq * static_cast<double>(s4_1);
                        g_err4_sq1 += e4_1;
                        err4_sq1 += e4_1;
                        err2_sq1 += d1_sq * static_cast<double>(s2_1);
                    }
                }
            }
            if (rho4_sb_out != nullptr) {
                g_err4_sq0 += __shfl_xor_sync(0xffffffffu, g_err4_sq0, 1);
                g_err4_sq0 += __shfl_xor_sync(0xffffffffu, g_err4_sq0, 2);
                g_err4_sq1 += __shfl_xor_sync(0xffffffffu, g_err4_sq1, 1);
                g_err4_sq1 += __shfl_xor_sync(0xffffffffu, g_err4_sq1, 2);
                if (tig == 0) {
                    if (v0) rho4_sb_out[std::size_t(r0) * kRhoGroups + std::size_t(grp)] =
                        f32_to_f16_round_up(static_cast<float>(sqrt(g_err4_sq0) * (1.0 + 1e-6)));
                    if (v1) rho4_sb_out[std::size_t(r1) * kRhoGroups + std::size_t(grp)] =
                        f32_to_f16_round_up(static_cast<float>(sqrt(g_err4_sq1) * (1.0 + 1e-6)));
                }
            }
        }
    }

    if (rho_out != nullptr) {
        err4_sq0 += __shfl_xor_sync(0xffffffffu, err4_sq0, 1);
        err4_sq0 += __shfl_xor_sync(0xffffffffu, err4_sq0, 2);
        err2_sq0 += __shfl_xor_sync(0xffffffffu, err2_sq0, 1);
        err2_sq0 += __shfl_xor_sync(0xffffffffu, err2_sq0, 2);
        err4_sq1 += __shfl_xor_sync(0xffffffffu, err4_sq1, 1);
        err4_sq1 += __shfl_xor_sync(0xffffffffu, err4_sq1, 2);
        err2_sq1 += __shfl_xor_sync(0xffffffffu, err2_sq1, 1);
        err2_sq1 += __shfl_xor_sync(0xffffffffu, err2_sq1, 2);
        if (tig == 0) {
            if (v0) rho_out[r0] = make_float2(static_cast<float>(sqrt(err4_sq0)), static_cast<float>(sqrt(err2_sq0)));
            if (v1) rho_out[r1] = make_float2(static_cast<float>(sqrt(err4_sq1)), static_cast<float>(sqrt(err2_sq1)));
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(256) q80_bp_unpack_full_tiles_kernel(
    const uint2* __restrict__ hi4_tiled_chunk,
    const uint16_t* __restrict__ d_tiled_chunk,
    const uint32_t* __restrict__ mid2_tiled_chunk,
    const uint32_t* __restrict__ lo2_tiled_chunk,
    uint8_t* __restrict__ dst_q80_chunk,
    int n_chunk_tiles) {

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int local_tile = int(blockIdx.x) * 8 + warp;
    if (local_tile >= n_chunk_tiles) return;

    const int g = lane >> 2;
    const int tig = lane & 3;
    constexpr std::size_t kQ80RowBytes = std::size_t(NB) * 34u;
    uint8_t* dst0 = dst_q80_chunk + std::size_t(local_tile * 16 + g) * kQ80RowBytes;
    uint8_t* dst1 = dst_q80_chunk + std::size_t(local_tile * 16 + 8 + g) * kQ80RowBytes;

    const std::size_t tile_blk0 = std::size_t(local_tile) * std::size_t(NB);
    for (int b = 0; b < NB; ++b) {
        const std::size_t tb = tile_blk0 + std::size_t(b);
        const uint2 hp = hi4_tiled_chunk[tb * 32u + std::size_t(lane)];
        const uint32_t mp = mid2_tiled_chunk[tb * 32u + std::size_t(lane)];
        const uint32_t lp = lo2_tiled_chunk[tb * 32u + std::size_t(lane)];

        const int q00 = recombine_q8x4_422(static_cast<uint16_t>(hp.x & 0xFFFFu),
                                           static_cast<uint8_t>(mp & 0xFFu),
                                           static_cast<uint8_t>(lp & 0xFFu));
        const int q01 = recombine_q8x4_422(static_cast<uint16_t>(hp.y & 0xFFFFu),
                                           static_cast<uint8_t>((mp >> 16) & 0xFFu),
                                           static_cast<uint8_t>((lp >> 16) & 0xFFu));
        const int q10 = recombine_q8x4_422(static_cast<uint16_t>(hp.x >> 16),
                                           static_cast<uint8_t>((mp >> 8) & 0xFFu),
                                           static_cast<uint8_t>((lp >> 8) & 0xFFu));
        const int q11 = recombine_q8x4_422(static_cast<uint16_t>(hp.y >> 16),
                                           static_cast<uint8_t>(mp >> 24),
                                           static_cast<uint8_t>(lp >> 24));

        auto* blk0 = reinterpret_cast<Q80Block*>(dst0) + b;
        auto* blk1 = reinterpret_cast<Q80Block*>(dst1) + b;
        store_u32_b2(blk0->qs, tig, static_cast<uint32_t>(q00));
        store_u32_b2(blk0->qs, 4 + tig, static_cast<uint32_t>(q01));
        store_u32_b2(blk1->qs, tig, static_cast<uint32_t>(q10));
        store_u32_b2(blk1->qs, 4 + tig, static_cast<uint32_t>(q11));
        if (tig == 0) {
            *reinterpret_cast<uint16_t*>(&blk0->d) = d_tiled_chunk[tb * 16u + std::size_t(g)];
            *reinterpret_cast<uint16_t*>(&blk1->d) = d_tiled_chunk[tb * 16u + std::size_t(8 + g)];
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(32) q80_bp_unpack_tail_kernel(
    const uint32_t* __restrict__ tail_hi4,
    const uint16_t* __restrict__ tail_d,
    const uint16_t* __restrict__ tail_mid2,
    const uint16_t* __restrict__ tail_lo2,
    uint8_t* __restrict__ dst_q80_tail,
    int rem) {

    const int lane = int(threadIdx.x);
    const int g = lane >> 2;
    const int tig = lane & 3;
    constexpr std::size_t kQ80RowBytes = std::size_t(NB) * 34u;

    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int i = half_idx * 8 + g;
        if (i >= rem) continue;
        uint8_t* dst = dst_q80_tail + std::size_t(i) * kQ80RowBytes;
        for (int b = 0; b < NB; ++b) {
            const std::size_t idx = std::size_t(i) * std::size_t(NB) + std::size_t(b);
            const uint32_t hw = tail_hi4[idx * 4u + std::size_t(tig)];
            const uint16_t mw = tail_mid2[idx * 4u + std::size_t(tig)];
            const uint16_t lw = tail_lo2[idx * 4u + std::size_t(tig)];
            const int q0 = recombine_q8x4_422(static_cast<uint16_t>(hw & 0xFFFFu),
                                              static_cast<uint8_t>(mw & 0xFFu),
                                              static_cast<uint8_t>(lw & 0xFFu));
            const int q1 = recombine_q8x4_422(static_cast<uint16_t>(hw >> 16),
                                              static_cast<uint8_t>(mw >> 8),
                                              static_cast<uint8_t>(lw >> 8));
            auto* blk = reinterpret_cast<Q80Block*>(dst) + b;
            store_u32_b2(blk->qs, tig, static_cast<uint32_t>(q0));
            store_u32_b2(blk->qs, 4 + tig, static_cast<uint32_t>(q1));
            if (tig == 0) {
                *reinterpret_cast<uint16_t*>(&blk->d) = tail_d[idx];
            }
        }
    }
}

// ---- Per-step Prep Kernel (CUDA-graph safe, <3 us) ----
// Resets scratch header and computes exact ||x_q||_2 (total + 8-group double precision),
// x_sum = dx*sum(xq), x_abs = |dx|*sum(|xq|).

template <int NB>
__global__ void __launch_bounds__(128) q80_bp_prep_kernel(
    const Q81Block* x_, int ncols, BpScratchHdr* hdr_) {

    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    pdl_wait();
    pdl_trigger();

    constexpr int kBpg = NB / kRhoGroups;
    const int t = int(blockIdx.x);
    if (t >= ncols) return;
    const int tid = int(threadIdx.x);

    if (tid == 0) {
        const uint32_t neg_inf_u = float_to_ordered_u32(__int_as_float(0xff800000));
        hdr->best_lb4_u[t] = neg_inf_u;
        hdr->best_lb6_u[t] = neg_inf_u;
        hdr->bad_col[t] = 0u;
        hdr->nonfinite_col[t] = 0u;
        hdr->survivors[t] = 0u;
        hdr->done_ctas_col[t] = 0u;
        hdr->best_packed[t] = 0ull;
        hdr->seed_best[t] = 0ull;
        if (t == 0) {
            hdr->done_cols = 0u;
            hdr->any_nonfinite = 0u;
        }
    }

    __shared__ double s_blk_sq[NB];
    __shared__ double s_grp_sq[kRhoGroups];

    const Q81Block* xt = x + std::size_t(t) * std::size_t(NB);
    if (tid < NB) {
        const Q81Block* blk = xt + tid;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int sum = 0;
        int q_sq = 0;
        unsigned sabs = 0u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int v = __ldg(q + k);
            sum = STRATA_DP4A(v, 0x01010101, sum);
            q_sq = STRATA_DP4A(v, v, q_sq);
            sabs += sum_abs_i8x4(v);
        }
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
        if (!isfinite_bits(dx)) {
            atomicOr(&hdr->bad_col[t], 1u);
            atomicOr(&hdr->nonfinite_col[t], 1u);
        }
        hdr->x_sum[t * kMaxNb + tid] = dx * float(sum);
        hdr->x_abs[t * kMaxNb + tid] = fabsf(dx) * float(sabs);
        const double dxd = static_cast<double>(dx);
        s_blk_sq[tid] = dxd * dxd * static_cast<double>(q_sq);
    }
    __syncthreads();

    if (tid < kRhoGroups) {
        double gsq = 0.0;
#pragma unroll
        for (int j = 0; j < kBpg; ++j) {
            gsq += s_blk_sq[tid * kBpg + j];
        }
        s_grp_sq[tid] = gsq;
        hdr->x_norm_sb[t * kRhoGroups + tid] = static_cast<float>(sqrt(gsq));
    }
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int g = 0; g < kRhoGroups; ++g) {
            tot += s_grp_sq[g];
        }
        hdr->x_norm[t] = static_cast<float>(sqrt(tot));
    }
}

// ---- Stage 1A-T1: Dedicated 0-ULP Exact T=1 DP4A Warp Screen on Plane 0 (18 B/blk, 0 SMEM, 0 Barriers) ----
// 4 warps/CTA, Cycle-0 weight preload before pdl_wait(), 2-stage register preload, direct __ldg on L1-resident
// x_q8_1, skips L1 err when 8-group rho4_sb is active, tracks top-1 approximate seed row in hdr->seed_best[0].

template <int NB, bool HAS_RHO_SB>
__global__ void __launch_bounds__(128) q80_bp_screen_dp4a_t1_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const uint16_t* __restrict__ rho4_sb,
    const Q81Block* x_, int n_out,
    BpScratchHdr* hdr_,
    float* d_tile_hi4_,
    half* d_row_buf_) {

    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    float* STRATA_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    half* STRATA_PDL_RESTRICT d_row_buf = d_row_buf_;

    constexpr int WARPS = 4;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * WARPS + warp;
    const bool tile_valid = tile < n_tiles;
    const bool is_full = tile < n_full_tiles;

    const uint2* hi2_base = reinterpret_cast<const uint2*>(hi_base) +
                            std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
    const uint32_t* tail_hi = reinterpret_cast<const uint32_t*>(
        hi_base + std::size_t(n_full_tiles) * std::size_t(NB) * 256u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    // Cycle-0 constant weight preload BEFORE pdl_wait() (hides prep kernel latency on sm_90+).
    uint2 pk_cur = make_uint2(0u, 0u);
    uint16_t d0_cur = 0u, d1_cur = 0u;
    if (tile_valid && is_full) {
        pk_cur = ld_stream(hi2_base);
        d0_cur = ld_stream(dt_base + g);
        d1_cur = ld_stream(dt_base + 8 + g);
    }

    pdl_wait();
    pdl_trigger();

    if (!tile_valid) return;

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    float acc0 = 0.0f, acc1 = 0.0f;
    float err0 = 0.0f, err1 = 0.0f;

    if (is_full) {
#pragma unroll 4
        for (int kb = 0; kb < NB; ++kb) {
            uint2 pk_nxt = make_uint2(0u, 0u);
            uint16_t d0_nxt = 0u, d1_nxt = 0u;
            if (kb + 1 < NB) {
                pk_nxt = ld_stream(hi2_base + std::size_t(kb + 1) * 32u);
                const uint16_t* db_nxt = dt_base + std::size_t(kb + 1) * 16u;
                d0_nxt = ld_stream(db_nxt + g);
                d1_nxt = ld_stream(db_nxt + 8 + g);
            }

            const uint32_t a0 = unpack_s4x4(static_cast<uint16_t>(pk_cur.x & 0xFFFFu));
            const uint32_t a1 = unpack_s4x4(static_cast<uint16_t>(pk_cur.x >> 16));
            const uint32_t a2 = unpack_s4x4(static_cast<uint16_t>(pk_cur.y & 0xFFFFu));
            const uint32_t a3 = unpack_s4x4(static_cast<uint16_t>(pk_cur.y >> 16));
            const float dw0 = __half2float(__ushort_as_half(d0_cur));
            const float dw1 = __half2float(__ushort_as_half(d1_cur));

            const Q81Block* xblk = x + kb;
            const int* xqs = reinterpret_cast<const int*>(xblk->qs);
            const int xb0 = __ldg(xqs + tig);
            const int xb1 = __ldg(xqs + 4 + tig);
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&xblk->ds));
            const float dx16 = 16.0f * __low2float(*reinterpret_cast<const half2*>(&dsb));
            const float xs_lane = (tig == 0) ? (7.5f * __ldg(&hdr->x_sum[kb])) : 0.0f;

            int p0 = STRATA_DP4A(static_cast<int>(a0), xb0, 0);
            p0 = STRATA_DP4A(static_cast<int>(a2), xb1, p0);
            int p1 = STRATA_DP4A(static_cast<int>(a1), xb0, 0);
            p1 = STRATA_DP4A(static_cast<int>(a3), xb1, p1);

            acc0 = fmaf(dw0, fmaf(dx16, float(p0), xs_lane), acc0);
            acc1 = fmaf(dw1, fmaf(dx16, float(p1), xs_lane), acc1);
            if constexpr (!HAS_RHO_SB) {
                if (tig == 0) {
                    const float xa75 = 7.5f * __ldg(&hdr->x_abs[kb]);
                    err0 = fmaf(fabsf(dw0), xa75, err0);
                    err1 = fmaf(fabsf(dw1), xa75, err1);
                }
            }

            pk_cur = pk_nxt;
            d0_cur = d0_nxt;
            d1_cur = d1_nxt;
        }
    } else {
        for (int kb = 0; kb < NB; ++kb) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (v0) {
                const std::size_t idx = std::size_t(g) * std::size_t(NB) + std::size_t(kb);
                const uint32_t pk0 = __ldg(tail_hi + idx * 4u + std::size_t(tig));
                a0 = unpack_s4x4(static_cast<uint16_t>(pk0 & 0xFFFFu));
                a2 = unpack_s4x4(static_cast<uint16_t>(pk0 >> 16));
                dw0 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
            }
            if (v1) {
                const std::size_t idx = std::size_t(8 + g) * std::size_t(NB) + std::size_t(kb);
                const uint32_t pk1 = __ldg(tail_hi + idx * 4u + std::size_t(tig));
                a1 = unpack_s4x4(static_cast<uint16_t>(pk1 & 0xFFFFu));
                a3 = unpack_s4x4(static_cast<uint16_t>(pk1 >> 16));
                dw1 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
            }
            const Q81Block* xblk = x + kb;
            const int* xqs = reinterpret_cast<const int*>(xblk->qs);
            const int xb0 = __ldg(xqs + tig);
            const int xb1 = __ldg(xqs + 4 + tig);
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&xblk->ds));
            const float dx16 = 16.0f * __low2float(*reinterpret_cast<const half2*>(&dsb));
            const float xs_lane = (tig == 0) ? (7.5f * __ldg(&hdr->x_sum[kb])) : 0.0f;

            int p0 = STRATA_DP4A(static_cast<int>(a0), xb0, 0);
            p0 = STRATA_DP4A(static_cast<int>(a2), xb1, p0);
            int p1 = STRATA_DP4A(static_cast<int>(a1), xb0, 0);
            p1 = STRATA_DP4A(static_cast<int>(a3), xb1, p1);

            acc0 = fmaf(dw0, fmaf(dx16, float(p0), xs_lane), acc0);
            acc1 = fmaf(dw1, fmaf(dx16, float(p1), xs_lane), acc1);
            if constexpr (!HAS_RHO_SB) {
                if (tig == 0) {
                    const float xa75 = 7.5f * __ldg(&hdr->x_abs[kb]);
                    err0 = fmaf(fabsf(dw0), xa75, err0);
                    err1 = fmaf(fabsf(dw1), xa75, err1);
                }
            }
        }
    }

    // Single 4-lane reduction across tig=0..3 at end of K-loop (zero shuffles inside K-loop).
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const half h_nan = __ushort_as_half(0x7e00u);

    float tile_lo = neg_inf;
    float tile_hi = neg_inf;
    float best_ap = neg_inf;
    int best_r = n_out;

    if (tig == 0) {
        float raw_m0 = 0.0f, raw_m1 = 0.0f;
        bool r0_fin = isfinite_bits(acc0);
        bool r1_fin = isfinite_bits(acc1);

        if constexpr (HAS_RHO_SB) {
            (void) err0;
            (void) err1;
            float cs0 = 0.0f, cs1 = 0.0f;
            const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho4_sb + std::size_t(r0) * kRhoGroups))
                                 : make_uint4(0u, 0u, 0u, 0u);
            const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho4_sb + std::size_t(r1) * kRhoGroups))
                                 : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w0[4] = {pk0.x, pk0.y, pk0.z, pk0.w};
            const uint32_t w1[4] = {pk1.x, pk1.y, pk1.z, pk1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x0 = __ldg(&hdr->x_norm_sb[2 * j + 0]);
                const float x1 = __ldg(&hdr->x_norm_sb[2 * j + 1]);
                const float r0_lo = __half2float(__ushort_as_half(static_cast<uint16_t>(w0[j] & 0xFFFFu)));
                const float r0_hi = __half2float(__ushort_as_half(static_cast<uint16_t>(w0[j] >> 16)));
                const float r1_lo = __half2float(__ushort_as_half(static_cast<uint16_t>(w1[j] & 0xFFFFu)));
                const float r1_hi = __half2float(__ushort_as_half(static_cast<uint16_t>(w1[j] >> 16)));
                cs0 = fmaf(r0_lo, x0, cs0);
                cs0 = fmaf(r0_hi, x1, cs0);
                cs1 = fmaf(r1_lo, x0, cs1);
                cs1 = fmaf(r1_hi, x1, cs1);
            }
            if (v0 && !isfinite_bits(cs0) && rho != nullptr) {
                cs0 = __ldg(&rho[r0].x) * __ldg(&hdr->x_norm[0]);
            }
            if (v1 && !isfinite_bits(cs1) && rho != nullptr) {
                cs1 = __ldg(&rho[r1].x) * __ldg(&hdr->x_norm[0]);
            }
            r0_fin = r0_fin && isfinite_bits(cs0);
            r1_fin = r1_fin && isfinite_bits(cs1);
            raw_m0 = cs0;
            raw_m1 = cs1;
        } else {
            const bool has_rho = (rho != nullptr);
            const float xn = __ldg(&hdr->x_norm[0]);
            const float cs0 = (has_rho && v0) ? (__ldg(&rho[r0].x) * xn) : 0.0f;
            const float cs1 = (has_rho && v1) ? (__ldg(&rho[r1].x) * xn) : 0.0f;
            r0_fin = r0_fin && isfinite_bits(err0) && (!has_rho || isfinite_bits(cs0));
            r1_fin = r1_fin && isfinite_bits(err1) && (!has_rho || isfinite_bits(cs1));
            raw_m0 = has_rho ? fminf(cs0, err0) : err0;
            raw_m1 = has_rho ? fminf(cs1, err1) : err1;
        }

        if ((v0 && !r0_fin) || (v1 && !r1_fin)) {
            atomicOr(&hdr->nonfinite_col[0], 1u);
        }
        const float m0 = fmaf(raw_m0, 1.004f, fmaf(fabsf(acc0), 1e-5f, 1e-4f));
        const float m1 = fmaf(raw_m1, 1.004f, fmaf(fabsf(acc1), 1e-5f, 1e-4f));
        const bool fin0 = r0_fin && isfinite_bits(m0);
        const bool fin1 = r1_fin && isfinite_bits(m1);

        if (v0) d_row_buf[r0] = (fin0 && fabsf(acc0) < 60000.0f) ? __float2half(acc0) : h_nan;
        if (v1) d_row_buf[r1] = (fin1 && fabsf(acc1) < 60000.0f) ? __float2half(acc1) : h_nan;

        const float lo0 = (v0 && fin0) ? (acc0 - m0) : neg_inf;
        const float hi0 = v0 ? (fin0 ? (acc0 + m0) : pos_inf) : neg_inf;
        const float lo1 = (v1 && fin1) ? (acc1 - m1) : neg_inf;
        const float hi1 = v1 ? (fin1 ? (acc1 + m1) : pos_inf) : neg_inf;

        tile_lo = fmaxf(lo0, lo1);
        tile_hi = fmaxf(hi0, hi1);

        const float ap0 = (v0 && fin0) ? acc0 : neg_inf;
        const float ap1 = (v1 && fin1) ? acc1 : neg_inf;
        if (v0 && fin0) {
            best_ap = ap0;
            best_r = r0;
        }
        if (v1 && fin1 && (ap1 > best_ap || (ap1 == best_ap && r1 < best_r))) {
            best_ap = ap1;
            best_r = r1;
        }
    }

    // Warp-convergent reduction across g=0..7 (offsets 4, 8, 16 preserve tig).
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
        tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
        const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
        const int o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
        if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
            best_ap = o_ap;
            best_r = o_r;
        }
    }

    if (lane == 0) {
        d_tile_hi4[tile] = tile_hi;
        if (isfinite_bits(tile_lo)) {
            const uint32_t u_lo = float_to_ordered_u32(tile_lo);
            if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u)) {
                atomicMax(hdr->best_lb4_u, u_lo);
            }
        }
        if (isfinite_bits(best_ap) && best_r < n_out) {
            const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
            if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(hdr->seed_best)) {
                atomicMax(hdr->seed_best, seed_cand);
            }
        }
    }
}

// ---- Stage 1.5A-T1: Zero-Barrier Per-Warp T=1 6-Bit Refinement on Surviving Tiles ONLY ----

template <int NB>
__global__ void __launch_bounds__(128) q80_bp_refine_dp4a_t1_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const Q81Block* x_, int n_out,
    BpScratchHdr* hdr_,
    const float* d_tile_hi4_,
    float* d_tile_hi6_,
    half* d_row_buf_) {

    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    const float* STRATA_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    float* STRATA_PDL_RESTRICT d_tile_hi6 = d_tile_hi6_;
    half* STRATA_PDL_RESTRICT d_row_buf = d_row_buf_;

    pdl_wait();
    pdl_trigger();

    constexpr int WARPS = 4;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * WARPS + warp;
    if (tile >= n_tiles) return;

    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const float thr4 = hdr->bad_col[0] ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[0]);
    const float th4 = __ldg(d_tile_hi4 + std::size_t(tile));
    if (th4 < thr4) return;

    const bool is_full = tile < n_full_tiles;
    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;
    const bool has_rho = (rho != nullptr);

    const uint8_t* mid2_base_all = hi_base + std::size_t(n_out) * std::size_t(NB) * 18u;
    const uint32_t* mid2_base = reinterpret_cast<const uint32_t*>(mid2_base_all) +
                                std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
    const uint16_t* tail_mid2 = reinterpret_cast<const uint16_t*>(
        mid2_base_all + std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    float delta0 = 0.0f, delta1 = 0.0f;
    float err0 = 0.0f, err1 = 0.0f;

    if (is_full) {
        uint32_t mp_cur = ld_stream(mid2_base);
        uint16_t d0_cur = __ldg(dt_base + g);
        uint16_t d1_cur = __ldg(dt_base + 8 + g);
#pragma unroll 4
        for (int kb = 0; kb < NB; ++kb) {
            uint32_t mp_nxt = 0u;
            uint16_t d0_nxt = 0u, d1_nxt = 0u;
            if (kb + 1 < NB) {
                mp_nxt = ld_stream(mid2_base + std::size_t(kb + 1) * 32u);
                const uint16_t* db_nxt = dt_base + std::size_t(kb + 1) * 16u;
                d0_nxt = __ldg(db_nxt + g);
                d1_nxt = __ldg(db_nxt + 8 + g);
            }
            const uint32_t a0 = unpack_u2x4(static_cast<uint8_t>(mp_cur & 0xFFu));
            const uint32_t a1 = unpack_u2x4(static_cast<uint8_t>((mp_cur >> 8) & 0xFFu));
            const uint32_t a2 = unpack_u2x4(static_cast<uint8_t>((mp_cur >> 16) & 0xFFu));
            const uint32_t a3 = unpack_u2x4(static_cast<uint8_t>(mp_cur >> 24));
            const float dw0 = __half2float(__ushort_as_half(d0_cur));
            const float dw1 = __half2float(__ushort_as_half(d1_cur));

            const Q81Block* xblk = x + kb;
            const int* xqs = reinterpret_cast<const int*>(xblk->qs);
            const int xb0 = __ldg(xqs + tig);
            const int xb1 = __ldg(xqs + 4 + tig);
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&xblk->ds));
            const float dx4 = 4.0f * __low2float(*reinterpret_cast<const half2*>(&dsb));
            const float xs_lane = (tig == 0) ? (-6.0f * __ldg(&hdr->x_sum[kb])) : 0.0f;

            int p0 = STRATA_DP4A(static_cast<int>(a0), xb0, 0);
            p0 = STRATA_DP4A(static_cast<int>(a2), xb1, p0);
            int p1 = STRATA_DP4A(static_cast<int>(a1), xb0, 0);
            p1 = STRATA_DP4A(static_cast<int>(a3), xb1, p1);

            delta0 = fmaf(dw0, fmaf(dx4, float(p0), xs_lane), delta0);
            delta1 = fmaf(dw1, fmaf(dx4, float(p1), xs_lane), delta1);
            if (!has_rho && tig == 0) {
                const float xa15 = 1.5f * __ldg(&hdr->x_abs[kb]);
                err0 = fmaf(fabsf(dw0), xa15, err0);
                err1 = fmaf(fabsf(dw1), xa15, err1);
            }
            mp_cur = mp_nxt;
            d0_cur = d0_nxt;
            d1_cur = d1_nxt;
        }
    } else {
        for (int kb = 0; kb < NB; ++kb) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (v0) {
                const std::size_t idx = std::size_t(g) * std::size_t(NB) + std::size_t(kb);
                const uint16_t mp0 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig));
                a0 = unpack_u2x4(static_cast<uint8_t>(mp0 & 0xFFu));
                a2 = unpack_u2x4(static_cast<uint8_t>(mp0 >> 8));
                dw0 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
            }
            if (v1) {
                const std::size_t idx = std::size_t(8 + g) * std::size_t(NB) + std::size_t(kb);
                const uint16_t mp1 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig));
                a1 = unpack_u2x4(static_cast<uint8_t>(mp1 & 0xFFu));
                a3 = unpack_u2x4(static_cast<uint8_t>(mp1 >> 8));
                dw1 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
            }
            const Q81Block* xblk = x + kb;
            const int* xqs = reinterpret_cast<const int*>(xblk->qs);
            const int xb0 = __ldg(xqs + tig);
            const int xb1 = __ldg(xqs + 4 + tig);
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&xblk->ds));
            const float dx4 = 4.0f * __low2float(*reinterpret_cast<const half2*>(&dsb));
            const float xs_lane = (tig == 0) ? (-6.0f * __ldg(&hdr->x_sum[kb])) : 0.0f;

            int p0 = STRATA_DP4A(static_cast<int>(a0), xb0, 0);
            p0 = STRATA_DP4A(static_cast<int>(a2), xb1, p0);
            int p1 = STRATA_DP4A(static_cast<int>(a1), xb0, 0);
            p1 = STRATA_DP4A(static_cast<int>(a3), xb1, p1);

            delta0 = fmaf(dw0, fmaf(dx4, float(p0), xs_lane), delta0);
            delta1 = fmaf(dw1, fmaf(dx4, float(p1), xs_lane), delta1);
            if (!has_rho && tig == 0) {
                const float xa15 = 1.5f * __ldg(&hdr->x_abs[kb]);
                err0 = fmaf(fabsf(dw0), xa15, err0);
                err1 = fmaf(fabsf(dw1), xa15, err1);
            }
        }
    }

    delta0 += __shfl_xor_sync(0xffffffffu, delta0, 1);
    delta0 += __shfl_xor_sync(0xffffffffu, delta0, 2);
    delta1 += __shfl_xor_sync(0xffffffffu, delta1, 1);
    delta1 += __shfl_xor_sync(0xffffffffu, delta1, 2);

    const half h_pos_inf = __ushort_as_half(0x7c00u);
    float tile_lo = neg_inf;
    float tile_hi = neg_inf;

    if (tig == 0) {
        const float xn = __ldg(&hdr->x_norm[0]);
        const float s4_0 = v0 ? __half2float(d_row_buf[r0]) : 0.0f;
        const float s4_1 = v1 ? __half2float(d_row_buf[r1]) : 0.0f;
        const float s6_0 = s4_0 + delta0;
        const float s6_1 = s4_1 + delta1;
        const float cs0 = (has_rho && v0) ? (__ldg(&rho[r0].y) * xn) : 0.0f;
        const float cs1 = (has_rho && v1) ? (__ldg(&rho[r1].y) * xn) : 0.0f;
        const float raw_m0 = has_rho ? cs0 : err0;
        const float raw_m1 = has_rho ? cs1 : err1;
        const bool r0_fin = isfinite_bits(s4_0) && isfinite_bits(s6_0) && isfinite_bits(raw_m0);
        const bool r1_fin = isfinite_bits(s4_1) && isfinite_bits(s6_1) && isfinite_bits(raw_m1);
        const float m0 = fmaf(raw_m0, 1.003f, fmaf(fabsf(s4_0), 1e-3f, 5e-4f));
        const float m1 = fmaf(raw_m1, 1.003f, fmaf(fabsf(s4_1), 1e-3f, 5e-4f));
        const bool fin0 = r0_fin && isfinite_bits(m0);
        const bool fin1 = r1_fin && isfinite_bits(m1);

        const float lo0 = (v0 && fin0) ? (s6_0 - m0) : neg_inf;
        const float hi0 = v0 ? (fin0 ? (s6_0 + m0) : pos_inf) : neg_inf;
        const float lo1 = (v1 && fin1) ? (s6_1 - m1) : neg_inf;
        const float hi1 = v1 ? (fin1 ? (s6_1 + m1) : pos_inf) : neg_inf;

        if (v0) d_row_buf[r0] = (fin0 && fabsf(hi0) < 60000.0f) ? __float2half(hi0) : h_pos_inf;
        if (v1) d_row_buf[r1] = (fin1 && fabsf(hi1) < 60000.0f) ? __float2half(hi1) : h_pos_inf;

        tile_lo = fmaxf(lo0, lo1);
        tile_hi = fmaxf(hi0, hi1);
    }

#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
        tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
    }

    if (lane == 0) {
        d_tile_hi6[tile] = tile_hi;
        if (isfinite_bits(tile_lo)) {
            const uint32_t u_lo = float_to_ordered_u32(tile_lo);
            if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb6_u)) {
                atomicMax(hdr->best_lb6_u, u_lo);
            }
        }
    }
}

// ---- Stage 1A: High-occupancy INT8 TC Screen on Plane 0 ONLY (18 B/blk = 52.94% of Q8_0) ----
// Computes exact 4-bit score s_hi4, tight 8-group Cauchy-Schwarz bound min(rho4_sb . ||x_g||_2, L1_4),
// writes L2-resident d_tile_hi4[T][n_tiles], updates best_lb4_u[T] & seed_best[T], and stores FP16 s_hi4.

template <int NB, int MAX_NTILES>
__global__ void __launch_bounds__(128) q80_bp_screen_tc_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const uint16_t* __restrict__ rho4_sb,
    const Q81Block* x_, int n_out, int ncols,
    BpScratchHdr* hdr_,
    float* d_tile_hi4_,
    half* d_row_buf_) {
#if STRATA_Q80_BP_SM80
    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    float* STRATA_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    half* STRATA_PDL_RESTRICT d_row_buf = d_row_buf_;
    pdl_wait();
    pdl_trigger();

    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * WARPS + warp;
    const bool tile_valid = tile < n_tiles;
    const bool is_full = tile < n_full_tiles;

    __shared__ __align__(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[MAX_T * 8];
    __shared__ float s_xabs[MAX_T * 8];
    __shared__ float s_xnorm[MAX_T];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];

    if (tid < MAX_T) s_xnorm[tid] = (tid < ncols) ? hdr->x_norm[tid] : 0.0f;
    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = (t < ncols) ? hdr->x_norm_sb[t * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_valid && (r0 < n_out);
    const bool v1 = tile_valid && (r1 < n_out);

    float acc[MAX_NTILES][4];
    float err[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[nt][c] = 0.0f;
            err[nt][c] = 0.0f;
        }
    }

    const uint2* hi2_base = reinterpret_cast<const uint2*>(hi_base) +
                            std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
    const uint32_t* tail_hi = reinterpret_cast<const uint32_t*>(
        hi_base + std::size_t(n_full_tiles) * std::size_t(NB) * 256u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    for (int k_blk0 = 0; k_blk0 < NB; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            auto* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
            if (t < ncols) {
                const Q81Block& blk = x[std::size_t(t) * std::size_t(NB) + std::size_t(k_blk0 + b)];
                const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk.ds));
                const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
                s_dx[idx] = 16.0f * dx;
                s_xsum[idx] = 7.5f * __ldg(&hdr->x_sum[t * kMaxNb + k_blk0 + b]);
                s_xabs[idx] = 7.5f * __ldg(&hdr->x_abs[t * kMaxNb + k_blk0 + b]);
                const auto* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst4[0] = make_uint4(__ldg(src32 + 0), __ldg(src32 + 1), __ldg(src32 + 2), __ldg(src32 + 3));
                dst4[1] = make_uint4(__ldg(src32 + 4), __ldg(src32 + 5), __ldg(src32 + 6), __ldg(src32 + 7));
            } else {
                s_dx[idx] = 0.0f;
                s_xsum[idx] = 0.0f;
                s_xabs[idx] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_valid) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int kb = k_blk0 + b;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float dw0 = 0.0f, dw1 = 0.0f;
                if (is_full) {
                    const uint2 pk = ld_stream(hi2_base + std::size_t(kb) * 32u);
                    a0 = unpack_s4x4(static_cast<uint16_t>(pk.x & 0xFFFFu));
                    a1 = unpack_s4x4(static_cast<uint16_t>(pk.x >> 16));
                    a2 = unpack_s4x4(static_cast<uint16_t>(pk.y & 0xFFFFu));
                    a3 = unpack_s4x4(static_cast<uint16_t>(pk.y >> 16));
                    const uint16_t* db = dt_base + std::size_t(kb) * 16u;
                    dw0 = __half2float(__ushort_as_half(ld_stream(db + g)));
                    dw1 = __half2float(__ushort_as_half(ld_stream(db + 8 + g)));
                } else {
                    if (v0) {
                        const std::size_t idx = std::size_t(g) * std::size_t(NB) + std::size_t(kb);
                        const uint32_t pk0 = __ldg(tail_hi + idx * 4u + std::size_t(tig));
                        a0 = unpack_s4x4(static_cast<uint16_t>(pk0 & 0xFFFFu));
                        a2 = unpack_s4x4(static_cast<uint16_t>(pk0 >> 16));
                        dw0 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                    }
                    if (v1) {
                        const std::size_t idx = std::size_t(8 + g) * std::size_t(NB) + std::size_t(kb);
                        const uint32_t pk1 = __ldg(tail_hi + idx * 4u + std::size_t(tig));
                        a1 = unpack_s4x4(static_cast<uint16_t>(pk1 & 0xFFFFu));
                        a3 = unpack_s4x4(static_cast<uint16_t>(pk1 >> 16));
                        dw1 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                    }
                }
                const float adw0 = fabsf(dw0);
                const float adw1 = fabsf(dw1);

#pragma unroll
                for (int nt = 0; nt < MAX_NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const int i0 = t0 * 8 + b;
                    const int i1 = t1 * 8 + b;
                    acc[nt][0] = fmaf(dw0, fmaf(s_dx[i0], float(d[0]), s_xsum[i0]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0, fmaf(s_dx[i1], float(d[1]), s_xsum[i1]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1, fmaf(s_dx[i0], float(d[2]), s_xsum[i0]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1, fmaf(s_dx[i1], float(d[3]), s_xsum[i1]), acc[nt][3]);
                    err[nt][0] = fmaf(adw0, s_xabs[i0], err[nt][0]);
                    err[nt][1] = fmaf(adw0, s_xabs[i1], err[nt][1]);
                    err[nt][2] = fmaf(adw1, s_xabs[i0], err[nt][2]);
                    err[nt][3] = fmaf(adw1, s_xabs[i1], err[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    if (!tile_valid) return;

    const bool has_rho = (rho != nullptr);
    const bool has_rho_sb = (rho4_sb != nullptr);
    const float rho4_0 = (has_rho && v0) ? __ldg(&rho[r0].x) : 0.0f;
    const float rho4_1 = (has_rho && v1) ? __ldg(&rho[r1].x) : 0.0f;
    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    if (has_rho_sb) {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho4_sb + std::size_t(r0) * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho4_sb + std::size_t(r1) * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t w0[4] = {pk0.x, pk0.y, pk0.z, pk0.w};
        const uint32_t w1[4] = {pk1.x, pk1.y, pk1.z, pk1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r0_g[2 * j + 0] = __half2float(__ushort_as_half(static_cast<uint16_t>(w0[j] & 0xFFFFu)));
            r0_g[2 * j + 1] = __half2float(__ushort_as_half(static_cast<uint16_t>(w0[j] >> 16)));
            r1_g[2 * j + 0] = __half2float(__ushort_as_half(static_cast<uint16_t>(w1[j] & 0xFFFFu)));
            r1_g[2 * j + 1] = __half2float(__ushort_as_half(static_cast<uint16_t>(w1[j] >> 16)));
        }
    }
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const half h_nan = __ushort_as_half(0x7e00u);

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int ts[2] = {t0, t0 + 1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = tc < ncols;
            const float xn = active ? s_xnorm[tc] : 0.0f;
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float cs0 = rho4_0 * xn;
            float cs1 = rho4_1 * xn;
            if (active && has_rho_sb) {
                float sb0 = 0.0f, sb1 = 0.0f;
#pragma unroll
                for (int gg = 0; gg < kRhoGroups; ++gg) {
                    const float xng = s_xnorm_sb[tc][gg];
                    sb0 = fmaf(r0_g[gg], xng, sb0);
                    sb1 = fmaf(r1_g[gg], xng, sb1);
                }
                if (isfinite_bits(sb0)) cs0 = has_rho ? fminf(cs0, sb0) : sb0;
                if (isfinite_bits(sb1)) cs1 = has_rho ? fminf(cs1, sb1) : sb1;
            }
            const bool use_cs = has_rho || has_rho_sb;
            const float l1_0 = err[nt][c];
            const float l1_1 = err[nt][2 + c];
            const bool r0_fin = isfinite_bits(ap0) && isfinite_bits(l1_0) && (!use_cs || isfinite_bits(cs0));
            const bool r1_fin = isfinite_bits(ap1) && isfinite_bits(l1_1) && (!use_cs || isfinite_bits(cs1));
            if (active && ((v0 && !r0_fin) || (v1 && !r1_fin))) {
                atomicOr(&hdr->nonfinite_col[tc], 1u);
            }
            const float raw_m0 = use_cs ? fminf(cs0, l1_0) : l1_0;
            const float raw_m1 = use_cs ? fminf(cs1, l1_1) : l1_1;
            const float m0 = fmaf(raw_m0, 1.003f, fmaf(fabsf(ap0), 1e-5f, 1e-4f));
            const float m1 = fmaf(raw_m1, 1.003f, fmaf(fabsf(ap1), 1e-5f, 1e-4f));
            const bool fin0 = r0_fin && isfinite_bits(m0);
            const bool fin1 = r1_fin && isfinite_bits(m1);

            if (active) {
                half* row_col = d_row_buf + std::size_t(tc) * std::size_t(n_out);
                if (v0) row_col[r0] = (fin0 && fabsf(ap0) < 60000.0f) ? __float2half(ap0) : h_nan;
                if (v1) row_col[r1] = (fin1 && fabsf(ap1) < 60000.0f) ? __float2half(ap1) : h_nan;
            }

            const float lo0 = (active && v0 && fin0) ? (ap0 - m0) : neg_inf;
            const float hi0 = (active && v0) ? (fin0 ? (ap0 + m0) : pos_inf) : neg_inf;
            const float lo1 = (active && v1 && fin1) ? (ap1 - m1) : neg_inf;
            const float hi1 = (active && v1) ? (fin1 ? (ap1 + m1) : pos_inf) : neg_inf;

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);

            float best_ap = neg_inf;
            int best_r = n_out;
            if (active && v0 && fin0) { best_ap = ap0; best_r = r0; }
            if (active && v1 && fin1 && (ap1 > best_ap || (ap1 == best_ap && r1 < best_r))) {
                best_ap = ap1; best_r = r1;
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
                const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
                const int o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
                if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                    best_ap = o_ap;
                    best_r = o_r;
                }
            }
            if (active && g == 0) {
                d_tile_hi4[std::size_t(tc) * std::size_t(n_tiles) + std::size_t(tile)] = tile_hi;
                if (isfinite_bits(tile_lo)) {
                    const uint32_t u_lo = float_to_ordered_u32(tile_lo);
                    if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u + tc)) {
                        atomicMax(hdr->best_lb4_u + tc, u_lo);
                    }
                }
                if (isfinite_bits(best_ap) && best_r < n_out) {
                    const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                    if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(hdr->seed_best + tc)) {
                        atomicMax(hdr->seed_best + tc, seed_cand);
                    }
                }
            }
        }
    }
#else
    (void) hi_base; (void) rho; (void) rho4_sb; (void) x_; (void) n_out; (void) ncols;
    (void) hdr_; (void) d_tile_hi4_; (void) d_row_buf_;
#endif
}

// ---- Stage 1.5A: INT8 TC 6-Bit Refinement on Stage-1 Surviving Tiles ONLY (Plane 1 mid2 = 8 B/blk + d = 2 B/blk) ----
// CTAs where all 4 warps were pruned by Stage 1 exit immediately via __syncthreads_or (0 HBM weight reads!).
// Surviving tiles add delta = sum_b d*(4*dx*dot(mid2, xq) - 6*dx*sum(xq)) to s_hi4, tightening the error
// bound by 4.12x via min(rho2[r]*||x||_2, L1_2), and overwrite d_row_buf with per-row upper bound row_ub6.

template <int NB, int MAX_NTILES>
__global__ void __launch_bounds__(128) q80_bp_refine_tc_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const Q81Block* x_, int n_out, int ncols,
    BpScratchHdr* hdr_,
    const float* d_tile_hi4_,
    float* d_tile_hi6_,
    half* d_row_buf_) {
#if STRATA_Q80_BP_SM80
    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    const float* STRATA_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    float* STRATA_PDL_RESTRICT d_tile_hi6 = d_tile_hi6_;
    half* STRATA_PDL_RESTRICT d_row_buf = d_row_buf_;
    pdl_wait();
    pdl_trigger();

    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * WARPS + warp;
    const bool tile_valid = tile < n_tiles;
    const bool is_full = tile < n_full_tiles;
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);

    // Fast-skip: check which tokens survived Stage 1 on this tile (L2-resident d_tile_hi4).
    uint32_t surv_mask = 0u;
    if (tile_valid) {
        for (int tc = 0; tc < ncols; ++tc) {
            const float thr4 = hdr->bad_col[tc] ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[tc]);
            const float th4 = __ldg(d_tile_hi4 + std::size_t(tc) * std::size_t(n_tiles) + std::size_t(tile));
            if (!(th4 < thr4)) {
                surv_mask |= (1u << tc);
            }
        }
    }
    if (__syncthreads_or(surv_mask != 0u) == 0) return;

    const bool warp_active = (surv_mask != 0u);

    __shared__ __align__(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[MAX_T * 8];
    __shared__ float s_xabs[MAX_T * 8];
    __shared__ float s_xnorm[MAX_T];

    if (tid < MAX_T) s_xnorm[tid] = (tid < ncols) ? hdr->x_norm[tid] : 0.0f;

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = warp_active && (r0 < n_out);
    const bool v1 = warp_active && (r1 < n_out);

    float delta[MAX_NTILES][4];
    float err[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            delta[nt][c] = 0.0f;
            err[nt][c] = 0.0f;
        }
    }

    const uint8_t* mid2_base_all = hi_base + std::size_t(n_out) * std::size_t(NB) * 18u;
    const uint32_t* mid2_base = reinterpret_cast<const uint32_t*>(mid2_base_all) +
                                std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
    const uint16_t* tail_mid2 = reinterpret_cast<const uint16_t*>(
        mid2_base_all + std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    for (int k_blk0 = 0; k_blk0 < NB; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            auto* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
            if (t < ncols) {
                const Q81Block& blk = x[std::size_t(t) * std::size_t(NB) + std::size_t(k_blk0 + b)];
                const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk.ds));
                const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
                s_dx[idx] = 4.0f * dx;
                s_xsum[idx] = -6.0f * __ldg(&hdr->x_sum[t * kMaxNb + k_blk0 + b]);
                s_xabs[idx] = 1.5f * __ldg(&hdr->x_abs[t * kMaxNb + k_blk0 + b]);
                const auto* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst4[0] = make_uint4(__ldg(src32 + 0), __ldg(src32 + 1), __ldg(src32 + 2), __ldg(src32 + 3));
                dst4[1] = make_uint4(__ldg(src32 + 4), __ldg(src32 + 5), __ldg(src32 + 6), __ldg(src32 + 7));
            } else {
                s_dx[idx] = 0.0f;
                s_xsum[idx] = 0.0f;
                s_xabs[idx] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (warp_active) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int kb = k_blk0 + b;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float dw0 = 0.0f, dw1 = 0.0f;
                if (is_full) {
                    const uint32_t mp = ld_stream(mid2_base + std::size_t(kb) * 32u);
                    a0 = unpack_u2x4(static_cast<uint8_t>(mp & 0xFFu));
                    a1 = unpack_u2x4(static_cast<uint8_t>((mp >> 8) & 0xFFu));
                    a2 = unpack_u2x4(static_cast<uint8_t>((mp >> 16) & 0xFFu));
                    a3 = unpack_u2x4(static_cast<uint8_t>(mp >> 24));
                    const uint16_t* db = dt_base + std::size_t(kb) * 16u;
                    dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
                    dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
                } else {
                    if (v0) {
                        const std::size_t idx = std::size_t(g) * std::size_t(NB) + std::size_t(kb);
                        const uint16_t mp0 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig));
                        a0 = unpack_u2x4(static_cast<uint8_t>(mp0 & 0xFFu));
                        a2 = unpack_u2x4(static_cast<uint8_t>(mp0 >> 8));
                        dw0 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                    }
                    if (v1) {
                        const std::size_t idx = std::size_t(8 + g) * std::size_t(NB) + std::size_t(kb);
                        const uint16_t mp1 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig));
                        a1 = unpack_u2x4(static_cast<uint8_t>(mp1 & 0xFFu));
                        a3 = unpack_u2x4(static_cast<uint8_t>(mp1 >> 8));
                        dw1 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                    }
                }
                const float adw0 = fabsf(dw0);
                const float adw1 = fabsf(dw1);

#pragma unroll
                for (int nt = 0; nt < MAX_NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const int i0 = t0 * 8 + b;
                    const int i1 = t1 * 8 + b;
                    delta[nt][0] = fmaf(dw0, fmaf(s_dx[i0], float(d[0]), s_xsum[i0]), delta[nt][0]);
                    delta[nt][1] = fmaf(dw0, fmaf(s_dx[i1], float(d[1]), s_xsum[i1]), delta[nt][1]);
                    delta[nt][2] = fmaf(dw1, fmaf(s_dx[i0], float(d[2]), s_xsum[i0]), delta[nt][2]);
                    delta[nt][3] = fmaf(dw1, fmaf(s_dx[i1], float(d[3]), s_xsum[i1]), delta[nt][3]);
                    err[nt][0] = fmaf(adw0, s_xabs[i0], err[nt][0]);
                    err[nt][1] = fmaf(adw0, s_xabs[i1], err[nt][1]);
                    err[nt][2] = fmaf(adw1, s_xabs[i0], err[nt][2]);
                    err[nt][3] = fmaf(adw1, s_xabs[i1], err[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;

    const bool has_rho = (rho != nullptr);
    const float rho2_0 = (has_rho && v0) ? __ldg(&rho[r0].y) : 0.0f;
    const float rho2_1 = (has_rho && v1) ? __ldg(&rho[r1].y) : 0.0f;
    const half h_pos_inf = __ushort_as_half(0x7c00u);

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int ts[2] = {t0, t0 + 1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = (tc < ncols) && ((surv_mask & (1u << tc)) != 0u);
            const float xn = active ? s_xnorm[tc] : 0.0f;

            half* row_col = active ? (d_row_buf + std::size_t(tc) * std::size_t(n_out)) : nullptr;
            const float s4_0 = (active && v0) ? __half2float(row_col[r0]) : 0.0f;
            const float s4_1 = (active && v1) ? __half2float(row_col[r1]) : 0.0f;

            const float s6_0 = s4_0 + delta[nt][c];
            const float s6_1 = s4_1 + delta[nt][2 + c];
            const float cs0 = rho2_0 * xn;
            const float cs1 = rho2_1 * xn;
            const float l1_0 = err[nt][c];
            const float l1_1 = err[nt][2 + c];
            const bool r0_fin = isfinite_bits(s4_0) && isfinite_bits(s6_0) && isfinite_bits(l1_0) &&
                                (!has_rho || isfinite_bits(cs0));
            const bool r1_fin = isfinite_bits(s4_1) && isfinite_bits(s6_1) && isfinite_bits(l1_1) &&
                                (!has_rho || isfinite_bits(cs1));

            const float raw_m0 = has_rho ? fminf(cs0, l1_0) : l1_0;
            const float raw_m1 = has_rho ? fminf(cs1, l1_1) : l1_1;
            // Include >2x FP16 round-trip slack on s4 (<= 0.5*2^-10*|s4|) plus 0.3% FP32 accumulation slack.
            const float m0 = fmaf(raw_m0, 1.003f, fmaf(fabsf(s4_0), 1e-3f, 5e-4f));
            const float m1 = fmaf(raw_m1, 1.003f, fmaf(fabsf(s4_1), 1e-3f, 5e-4f));
            const bool fin0 = r0_fin && isfinite_bits(m0);
            const bool fin1 = r1_fin && isfinite_bits(m1);

            const float lo0 = (active && v0 && fin0) ? (s6_0 - m0) : neg_inf;
            const float hi0 = (active && v0) ? (fin0 ? (s6_0 + m0) : pos_inf) : neg_inf;
            const float lo1 = (active && v1 && fin1) ? (s6_1 - m1) : neg_inf;
            const float hi1 = (active && v1) ? (fin1 ? (s6_1 + m1) : pos_inf) : neg_inf;

            if (active) {
                if (v0) row_col[r0] = (fin0 && fabsf(hi0) < 60000.0f) ? __float2half(hi0) : h_pos_inf;
                if (v1) row_col[r1] = (fin1 && fabsf(hi1) < 60000.0f) ? __float2half(hi1) : h_pos_inf;
            }

            float tile_lo = fmaxf(lo0, lo1);
            float tile_hi = fmaxf(hi0, hi1);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
                tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
            }
            if (active && g == 0) {
                d_tile_hi6[std::size_t(tc) * std::size_t(n_tiles) + std::size_t(tile)] = tile_hi;
                if (isfinite_bits(tile_lo)) {
                    const uint32_t u_lo = float_to_ordered_u32(tile_lo);
                    if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb6_u + tc)) {
                        atomicMax(hdr->best_lb6_u + tc, u_lo);
                    }
                }
            }
        }
    }
#else
    (void) hi_base; (void) rho; (void) x_; (void) n_out; (void) ncols;
    (void) hdr_; (void) d_tile_hi4_; (void) d_tile_hi6_; (void) d_row_buf_;
#endif
}

// ---- Stage 1B & 1.5B: Clean Non-TC DP4A Fallbacks on the Exact Same 4+2+2 Layout (<sm_80 or STRATA_Q80_BP_TC=0) ----

template <int NB, int MAX_SLOTS>
__global__ void __launch_bounds__(128) q80_bp_screen_dp4a_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const uint16_t* __restrict__ rho4_sb,
    const Q81Block* x_, int n_out, int ncols,
    BpScratchHdr* hdr_,
    float* d_tile_hi4_,
    half* d_row_buf_) {

    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    float* STRATA_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    half* STRATA_PDL_RESTRICT d_row_buf = d_row_buf_;
    pdl_wait();
    pdl_trigger();

    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_SLOTS * 4;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * WARPS + warp;
    const bool tile_valid = tile < n_tiles;
    const bool is_full = tile < n_full_tiles;

    __shared__ __align__(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[MAX_T * 8];
    __shared__ float s_xabs[MAX_T * 8];
    __shared__ float s_xnorm[MAX_T];
    __shared__ float s_xnorm_sb[MAX_T][kRhoGroups];

    if (tid < MAX_T) s_xnorm[tid] = (tid < ncols) ? hdr->x_norm[tid] : 0.0f;
    for (int idx = tid; idx < MAX_T * kRhoGroups; idx += 128) {
        const int t = idx / kRhoGroups;
        const int gg = idx - t * kRhoGroups;
        s_xnorm_sb[t][gg] = (t < ncols) ? hdr->x_norm_sb[t * kRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_valid && (r0 < n_out);
    const bool v1 = tile_valid && (r1 < n_out);

    float acc0[MAX_SLOTS], acc1[MAX_SLOTS], err0[MAX_SLOTS], err1[MAX_SLOTS];
#pragma unroll
    for (int s = 0; s < MAX_SLOTS; ++s) {
        acc0[s] = 0.0f; acc1[s] = 0.0f; err0[s] = 0.0f; err1[s] = 0.0f;
    }

    const uint2* hi2_base = reinterpret_cast<const uint2*>(hi_base) +
                            std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
    const uint32_t* tail_hi = reinterpret_cast<const uint32_t*>(
        hi_base + std::size_t(n_full_tiles) * std::size_t(NB) * 256u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    for (int k_blk0 = 0; k_blk0 < NB; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            auto* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
            if (t < ncols) {
                const Q81Block& blk = x[std::size_t(t) * std::size_t(NB) + std::size_t(k_blk0 + b)];
                const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk.ds));
                const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
                s_dx[idx] = 16.0f * dx;
                s_xsum[idx] = 7.5f * __ldg(&hdr->x_sum[t * kMaxNb + k_blk0 + b]);
                s_xabs[idx] = 7.5f * __ldg(&hdr->x_abs[t * kMaxNb + k_blk0 + b]);
                const auto* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst4[0] = make_uint4(__ldg(src32 + 0), __ldg(src32 + 1), __ldg(src32 + 2), __ldg(src32 + 3));
                dst4[1] = make_uint4(__ldg(src32 + 4), __ldg(src32 + 5), __ldg(src32 + 6), __ldg(src32 + 7));
            } else {
                s_dx[idx] = 0.0f; s_xsum[idx] = 0.0f; s_xabs[idx] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_valid) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int kb = k_blk0 + b;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float dw0 = 0.0f, dw1 = 0.0f;
                if (is_full) {
                    const uint2 pk = ld_stream(hi2_base + std::size_t(kb) * 32u);
                    a0 = unpack_s4x4(static_cast<uint16_t>(pk.x & 0xFFFFu));
                    a1 = unpack_s4x4(static_cast<uint16_t>(pk.x >> 16));
                    a2 = unpack_s4x4(static_cast<uint16_t>(pk.y & 0xFFFFu));
                    a3 = unpack_s4x4(static_cast<uint16_t>(pk.y >> 16));
                    const uint16_t* db = dt_base + std::size_t(kb) * 16u;
                    dw0 = __half2float(__ushort_as_half(ld_stream(db + g)));
                    dw1 = __half2float(__ushort_as_half(ld_stream(db + 8 + g)));
                } else {
                    if (v0) {
                        const std::size_t idx = std::size_t(g) * std::size_t(NB) + std::size_t(kb);
                        const uint32_t pk0 = __ldg(tail_hi + idx * 4u + std::size_t(tig));
                        a0 = unpack_s4x4(static_cast<uint16_t>(pk0 & 0xFFFFu));
                        a2 = unpack_s4x4(static_cast<uint16_t>(pk0 >> 16));
                        dw0 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                    }
                    if (v1) {
                        const std::size_t idx = std::size_t(8 + g) * std::size_t(NB) + std::size_t(kb);
                        const uint32_t pk1 = __ldg(tail_hi + idx * 4u + std::size_t(tig));
                        a1 = unpack_s4x4(static_cast<uint16_t>(pk1 & 0xFFFFu));
                        a3 = unpack_s4x4(static_cast<uint16_t>(pk1 >> 16));
                        dw1 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                    }
                }
                const float adw0 = fabsf(dw0);
                const float adw1 = fabsf(dw1);

#pragma unroll
                for (int slot = 0; slot < MAX_SLOTS; ++slot) {
                    const int tc_base = slot * 4;
                    if (tc_base >= ncols) break;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int tc = tc_base + c;
                        if (tc >= ncols) break;
                        const int b0 = *reinterpret_cast<const int*>(s_xq + (tc * 8 + b) * 32 + tig * 4);
                        const int b1 = *reinterpret_cast<const int*>(s_xq + (tc * 8 + b) * 32 + 16 + tig * 4);
                        int p0 = STRATA_DP4A(static_cast<int>(a0), b0, 0);
                        p0 = STRATA_DP4A(static_cast<int>(a2), b1, p0);
                        int p1 = STRATA_DP4A(static_cast<int>(a1), b0, 0);
                        p1 = STRATA_DP4A(static_cast<int>(a3), b1, p1);
                        p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                        p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
                        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                        p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
                        if (c == tig) {
                            const int idx = tc * 8 + b;
                            acc0[slot] = fmaf(dw0, fmaf(s_dx[idx], float(p0), s_xsum[idx]), acc0[slot]);
                            acc1[slot] = fmaf(dw1, fmaf(s_dx[idx], float(p1), s_xsum[idx]), acc1[slot]);
                            err0[slot] = fmaf(adw0, s_xabs[idx], err0[slot]);
                            err1[slot] = fmaf(adw1, s_xabs[idx], err1[slot]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!tile_valid) return;

    const bool has_rho = (rho != nullptr);
    const bool has_rho_sb = (rho4_sb != nullptr);
    const float rho4_0 = (has_rho && v0) ? __ldg(&rho[r0].x) : 0.0f;
    const float rho4_1 = (has_rho && v1) ? __ldg(&rho[r1].x) : 0.0f;
    float r0_g[kRhoGroups], r1_g[kRhoGroups];
    if (has_rho_sb) {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho4_sb + std::size_t(r0) * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho4_sb + std::size_t(r1) * kRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t w0[4] = {pk0.x, pk0.y, pk0.z, pk0.w};
        const uint32_t w1[4] = {pk1.x, pk1.y, pk1.z, pk1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r0_g[2 * j + 0] = __half2float(__ushort_as_half(static_cast<uint16_t>(w0[j] & 0xFFFFu)));
            r0_g[2 * j + 1] = __half2float(__ushort_as_half(static_cast<uint16_t>(w0[j] >> 16)));
            r1_g[2 * j + 0] = __half2float(__ushort_as_half(static_cast<uint16_t>(w1[j] & 0xFFFFu)));
            r1_g[2 * j + 1] = __half2float(__ushort_as_half(static_cast<uint16_t>(w1[j] >> 16)));
        }
    }
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const half h_nan = __ushort_as_half(0x7e00u);

#pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        const int tc = slot * 4 + tig;
        const bool active = tc < ncols;
        const float xn = active ? s_xnorm[tc] : 0.0f;
        const float ap0 = acc0[slot];
        const float ap1 = acc1[slot];
        float cs0 = rho4_0 * xn;
        float cs1 = rho4_1 * xn;
        if (active && has_rho_sb) {
            float sb0 = 0.0f, sb1 = 0.0f;
#pragma unroll
            for (int gg = 0; gg < kRhoGroups; ++gg) {
                const float xng = s_xnorm_sb[tc][gg];
                sb0 = fmaf(r0_g[gg], xng, sb0);
                sb1 = fmaf(r1_g[gg], xng, sb1);
            }
            if (isfinite_bits(sb0)) cs0 = has_rho ? fminf(cs0, sb0) : sb0;
            if (isfinite_bits(sb1)) cs1 = has_rho ? fminf(cs1, sb1) : sb1;
        }
        const bool use_cs = has_rho || has_rho_sb;
        const float l1_0 = err0[slot];
        const float l1_1 = err1[slot];
        const bool r0_fin = isfinite_bits(ap0) && isfinite_bits(l1_0) && (!use_cs || isfinite_bits(cs0));
        const bool r1_fin = isfinite_bits(ap1) && isfinite_bits(l1_1) && (!use_cs || isfinite_bits(cs1));
        if (active && ((v0 && !r0_fin) || (v1 && !r1_fin))) {
            atomicOr(&hdr->nonfinite_col[tc], 1u);
        }
        const float raw_m0 = use_cs ? fminf(cs0, l1_0) : l1_0;
        const float raw_m1 = use_cs ? fminf(cs1, l1_1) : l1_1;
        const float m0 = fmaf(raw_m0, 1.003f, fmaf(fabsf(ap0), 1e-5f, 1e-4f));
        const float m1 = fmaf(raw_m1, 1.003f, fmaf(fabsf(ap1), 1e-5f, 1e-4f));
        const bool fin0 = r0_fin && isfinite_bits(m0);
        const bool fin1 = r1_fin && isfinite_bits(m1);

        if (active) {
            half* row_col = d_row_buf + std::size_t(tc) * std::size_t(n_out);
            if (v0) row_col[r0] = (fin0 && fabsf(ap0) < 60000.0f) ? __float2half(ap0) : h_nan;
            if (v1) row_col[r1] = (fin1 && fabsf(ap1) < 60000.0f) ? __float2half(ap1) : h_nan;
        }

        const float lo0 = (active && v0 && fin0) ? (ap0 - m0) : neg_inf;
        const float hi0 = (active && v0) ? (fin0 ? (ap0 + m0) : pos_inf) : neg_inf;
        const float lo1 = (active && v1 && fin1) ? (ap1 - m1) : neg_inf;
        const float hi1 = (active && v1) ? (fin1 ? (ap1 + m1) : pos_inf) : neg_inf;

        float tile_lo = fmaxf(lo0, lo1);
        float tile_hi = fmaxf(hi0, hi1);

        float best_ap = neg_inf;
        int best_r = n_out;
        if (active && v0 && fin0) { best_ap = ap0; best_r = r0; }
        if (active && v1 && fin1 && (ap1 > best_ap || (ap1 == best_ap && r1 < best_r))) {
            best_ap = ap1; best_r = r1;
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
            tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
            const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
            const int o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
            if (o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
                best_ap = o_ap;
                best_r = o_r;
            }
        }
        if (active && g == 0) {
            d_tile_hi4[std::size_t(tc) * std::size_t(n_tiles) + std::size_t(tile)] = tile_hi;
            if (isfinite_bits(tile_lo)) {
                const uint32_t u_lo = float_to_ordered_u32(tile_lo);
                if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u + tc)) {
                    atomicMax(hdr->best_lb4_u + tc, u_lo);
                }
            }
            if (isfinite_bits(best_ap) && best_r < n_out) {
                const unsigned long long seed_cand = pack_val_row(best_ap, best_r);
                if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(hdr->seed_best + tc)) {
                    atomicMax(hdr->seed_best + tc, seed_cand);
                }
            }
        }
    }
}

template <int NB, int MAX_SLOTS>
__global__ void __launch_bounds__(128) q80_bp_refine_dp4a_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const Q81Block* x_, int n_out, int ncols,
    BpScratchHdr* hdr_,
    const float* d_tile_hi4_,
    float* d_tile_hi6_,
    half* d_row_buf_) {

    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    const float* STRATA_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    float* STRATA_PDL_RESTRICT d_tile_hi6 = d_tile_hi6_;
    half* STRATA_PDL_RESTRICT d_row_buf = d_row_buf_;
    pdl_wait();
    pdl_trigger();

    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_SLOTS * 4;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = int(blockIdx.x) * WARPS + warp;
    const bool tile_valid = tile < n_tiles;
    const bool is_full = tile < n_full_tiles;
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);

    uint32_t surv_mask = 0u;
    if (tile_valid) {
        for (int tc = 0; tc < ncols; ++tc) {
            const float thr4 = hdr->bad_col[tc] ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[tc]);
            const float th4 = __ldg(d_tile_hi4 + std::size_t(tc) * std::size_t(n_tiles) + std::size_t(tile));
            if (!(th4 < thr4)) surv_mask |= (1u << tc);
        }
    }
    if (__syncthreads_or(surv_mask != 0u) == 0) return;

    const bool warp_active = (surv_mask != 0u);

    __shared__ __align__(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[MAX_T * 8];
    __shared__ float s_xabs[MAX_T * 8];
    __shared__ float s_xnorm[MAX_T];

    if (tid < MAX_T) s_xnorm[tid] = (tid < ncols) ? hdr->x_norm[tid] : 0.0f;

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = warp_active && (r0 < n_out);
    const bool v1 = warp_active && (r1 < n_out);

    float delta0[MAX_SLOTS], delta1[MAX_SLOTS], err0[MAX_SLOTS], err1[MAX_SLOTS];
#pragma unroll
    for (int s = 0; s < MAX_SLOTS; ++s) {
        delta0[s] = 0.0f; delta1[s] = 0.0f; err0[s] = 0.0f; err1[s] = 0.0f;
    }

    const uint8_t* mid2_base_all = hi_base + std::size_t(n_out) * std::size_t(NB) * 18u;
    const uint32_t* mid2_base = reinterpret_cast<const uint32_t*>(mid2_base_all) +
                                std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
    const uint16_t* tail_mid2 = reinterpret_cast<const uint16_t*>(
        mid2_base_all + std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    for (int k_blk0 = 0; k_blk0 < NB; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            auto* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
            if (t < ncols) {
                const Q81Block& blk = x[std::size_t(t) * std::size_t(NB) + std::size_t(k_blk0 + b)];
                const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk.ds));
                const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
                s_dx[idx] = 4.0f * dx;
                s_xsum[idx] = -6.0f * __ldg(&hdr->x_sum[t * kMaxNb + k_blk0 + b]);
                s_xabs[idx] = 1.5f * __ldg(&hdr->x_abs[t * kMaxNb + k_blk0 + b]);
                const auto* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst4[0] = make_uint4(__ldg(src32 + 0), __ldg(src32 + 1), __ldg(src32 + 2), __ldg(src32 + 3));
                dst4[1] = make_uint4(__ldg(src32 + 4), __ldg(src32 + 5), __ldg(src32 + 6), __ldg(src32 + 7));
            } else {
                s_dx[idx] = 0.0f; s_xsum[idx] = 0.0f; s_xabs[idx] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (warp_active) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int kb = k_blk0 + b;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float dw0 = 0.0f, dw1 = 0.0f;
                if (is_full) {
                    const uint32_t mp = ld_stream(mid2_base + std::size_t(kb) * 32u);
                    a0 = unpack_u2x4(static_cast<uint8_t>(mp & 0xFFu));
                    a1 = unpack_u2x4(static_cast<uint8_t>((mp >> 8) & 0xFFu));
                    a2 = unpack_u2x4(static_cast<uint8_t>((mp >> 16) & 0xFFu));
                    a3 = unpack_u2x4(static_cast<uint8_t>(mp >> 24));
                    const uint16_t* db = dt_base + std::size_t(kb) * 16u;
                    dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
                    dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
                } else {
                    if (v0) {
                        const std::size_t idx = std::size_t(g) * std::size_t(NB) + std::size_t(kb);
                        const uint16_t mp0 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig));
                        a0 = unpack_u2x4(static_cast<uint8_t>(mp0 & 0xFFu));
                        a2 = unpack_u2x4(static_cast<uint8_t>(mp0 >> 8));
                        dw0 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                    }
                    if (v1) {
                        const std::size_t idx = std::size_t(8 + g) * std::size_t(NB) + std::size_t(kb);
                        const uint16_t mp1 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig));
                        a1 = unpack_u2x4(static_cast<uint8_t>(mp1 & 0xFFu));
                        a3 = unpack_u2x4(static_cast<uint8_t>(mp1 >> 8));
                        dw1 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                    }
                }
                const float adw0 = fabsf(dw0);
                const float adw1 = fabsf(dw1);

#pragma unroll
                for (int slot = 0; slot < MAX_SLOTS; ++slot) {
                    const int tc_base = slot * 4;
                    if (tc_base >= ncols) break;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int tc = tc_base + c;
                        if (tc >= ncols) break;
                        const int b0 = *reinterpret_cast<const int*>(s_xq + (tc * 8 + b) * 32 + tig * 4);
                        const int b1 = *reinterpret_cast<const int*>(s_xq + (tc * 8 + b) * 32 + 16 + tig * 4);
                        int p0 = STRATA_DP4A(static_cast<int>(a0), b0, 0);
                        p0 = STRATA_DP4A(static_cast<int>(a2), b1, p0);
                        int p1 = STRATA_DP4A(static_cast<int>(a1), b0, 0);
                        p1 = STRATA_DP4A(static_cast<int>(a3), b1, p1);
                        p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                        p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
                        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                        p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
                        if (c == tig) {
                            const int idx = tc * 8 + b;
                            delta0[slot] = fmaf(dw0, fmaf(s_dx[idx], float(p0), s_xsum[idx]), delta0[slot]);
                            delta1[slot] = fmaf(dw1, fmaf(s_dx[idx], float(p1), s_xsum[idx]), delta1[slot]);
                            err0[slot] = fmaf(adw0, s_xabs[idx], err0[slot]);
                            err1[slot] = fmaf(adw1, s_xabs[idx], err1[slot]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;

    const bool has_rho = (rho != nullptr);
    const float rho2_0 = (has_rho && v0) ? __ldg(&rho[r0].y) : 0.0f;
    const float rho2_1 = (has_rho && v1) ? __ldg(&rho[r1].y) : 0.0f;
    const half h_pos_inf = __ushort_as_half(0x7c00u);

#pragma unroll
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        const int tc = slot * 4 + tig;
        const bool active = (tc < ncols) && ((surv_mask & (1u << tc)) != 0u);
        const float xn = active ? s_xnorm[tc] : 0.0f;

        half* row_col = active ? (d_row_buf + std::size_t(tc) * std::size_t(n_out)) : nullptr;
        const float s4_0 = (active && v0) ? __half2float(row_col[r0]) : 0.0f;
        const float s4_1 = (active && v1) ? __half2float(row_col[r1]) : 0.0f;

        const float s6_0 = s4_0 + delta0[slot];
        const float s6_1 = s4_1 + delta1[slot];
        const float cs0 = rho2_0 * xn;
        const float cs1 = rho2_1 * xn;
        const float l1_0 = err0[slot];
        const float l1_1 = err1[slot];
        const bool r0_fin = isfinite_bits(s4_0) && isfinite_bits(s6_0) && isfinite_bits(l1_0) &&
                            (!has_rho || isfinite_bits(cs0));
        const bool r1_fin = isfinite_bits(s4_1) && isfinite_bits(s6_1) && isfinite_bits(l1_1) &&
                            (!has_rho || isfinite_bits(cs1));

        const float raw_m0 = has_rho ? fminf(cs0, l1_0) : l1_0;
        const float raw_m1 = has_rho ? fminf(cs1, l1_1) : l1_1;
        const float m0 = fmaf(raw_m0, 1.003f, fmaf(fabsf(s4_0), 1e-3f, 5e-4f));
        const float m1 = fmaf(raw_m1, 1.003f, fmaf(fabsf(s4_1), 1e-3f, 5e-4f));
        const bool fin0 = r0_fin && isfinite_bits(m0);
        const bool fin1 = r1_fin && isfinite_bits(m1);

        const float lo0 = (active && v0 && fin0) ? (s6_0 - m0) : neg_inf;
        const float hi0 = (active && v0) ? (fin0 ? (s6_0 + m0) : pos_inf) : neg_inf;
        const float lo1 = (active && v1 && fin1) ? (s6_1 - m1) : neg_inf;
        const float hi1 = (active && v1) ? (fin1 ? (s6_1 + m1) : pos_inf) : neg_inf;

        if (active) {
            if (v0) row_col[r0] = (fin0 && fabsf(hi0) < 60000.0f) ? __float2half(hi0) : h_pos_inf;
            if (v1) row_col[r1] = (fin1 && fabsf(hi1) < 60000.0f) ? __float2half(hi1) : h_pos_inf;
        }

        float tile_lo = fmaxf(lo0, lo1);
        float tile_hi = fmaxf(hi0, hi1);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            tile_lo = fmaxf(tile_lo, __shfl_xor_sync(0xffffffffu, tile_lo, o));
            tile_hi = fmaxf(tile_hi, __shfl_xor_sync(0xffffffffu, tile_hi, o));
        }
        if (active && g == 0) {
            d_tile_hi6[std::size_t(tc) * std::size_t(n_tiles) + std::size_t(tile)] = tile_hi;
            if (isfinite_bits(tile_lo)) {
                const uint32_t u_lo = float_to_ordered_u32(tile_lo);
                if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb6_u + tc)) {
                    atomicMax(hdr->best_lb6_u + tc, u_lo);
                }
            }
        }
    }
}

// ---- Exact native_q8_0_mmvq Virtual-Warp Row Dot Helper (0-ULP Bitwise Identical) ----

template <int NB, bool USE_RAW_Q80>
__device__ __forceinline__ float exact_q80_row_dot_1col(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const int4* __restrict__ xe,
    int row, int n_out, int lane) {

    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64, 3 for NB=80
    const int p = lane & 3;
    const int b0 = lane >> 2;

    const int n_full_tiles = n_out >> 4;
    const int tile = row >> 4;
    const bool is_full = tile < n_full_tiles;
    const int row_in_tile = row & 15;
    const int g = row_in_tile & 7;
    const int upper_half = row_in_tile >> 3;
    const int tig0 = (p & 1) * 2;
    const int tig1 = tig0 + 1;
    const int use_y = p >> 1;
    const int byte_shift = (use_y * 2 + upper_half) * 8;
    float out = 0.0f;

    // Exact native_small_mmvq_kernel virtual-warp order: v=0..3, iter=0..NP-1, (((s0+s1)+s2)+s3), warp_sum.
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float sv = 0.0f;
#pragma unroll
        for (int iter = 0; iter < NP; ++iter) {
            const int kbx = 8 * v + b0 + 32 * iter;
            if (kbx < NB) {
                int v0, v1;
                float d0;
                if constexpr (USE_RAW_Q80) {
                    const Q80Block* blk = raw_q80 + std::size_t(row) * std::size_t(NB) + kbx;
                    v0 = static_cast<int>(load_u32_b2(blk->qs, 2 * p));
                    v1 = static_cast<int>(load_u32_b2(blk->qs, 2 * p + 1));
                    d0 = __half2float(blk->d);
                } else if (is_full) {
                    const std::size_t tb = std::size_t(tile) * std::size_t(NB) + std::size_t(kbx);
                    const std::size_t base_l = tb * 32u + std::size_t(g * 4);
                    const uint2 hpk0 = __ldg(reinterpret_cast<const uint2*>(hi_base) + base_l + std::size_t(tig0));
                    const uint2 hpk1 = __ldg(reinterpret_cast<const uint2*>(hi_base) + base_l + std::size_t(tig1));
                    const auto* mid2_all = reinterpret_cast<const uint32_t*>(
                        hi_base + std::size_t(n_out) * std::size_t(NB) * 18u);
                    const uint32_t mpk0 = __ldg(mid2_all + base_l + std::size_t(tig0));
                    const uint32_t mpk1 = __ldg(mid2_all + base_l + std::size_t(tig1));
                    const auto* lo2_all = reinterpret_cast<const uint32_t*>(lo_base);
                    const uint32_t lpk0 = __ldg(lo2_all + base_l + std::size_t(tig0));
                    const uint32_t lpk1 = __ldg(lo2_all + base_l + std::size_t(tig1));
                    const uint32_t hw0 = use_y ? hpk0.y : hpk0.x;
                    const uint32_t hw1 = use_y ? hpk1.y : hpk1.x;
                    const uint16_t hp0 = upper_half ? static_cast<uint16_t>(hw0 >> 16) : static_cast<uint16_t>(hw0 & 0xFFFFu);
                    const uint16_t hp1 = upper_half ? static_cast<uint16_t>(hw1 >> 16) : static_cast<uint16_t>(hw1 & 0xFFFFu);
                    const uint8_t mp0 = static_cast<uint8_t>((mpk0 >> byte_shift) & 0xFFu);
                    const uint8_t mp1 = static_cast<uint8_t>((mpk1 >> byte_shift) & 0xFFu);
                    const uint8_t lp0 = static_cast<uint8_t>((lpk0 >> byte_shift) & 0xFFu);
                    const uint8_t lp1 = static_cast<uint8_t>((lpk1 >> byte_shift) & 0xFFu);
                    v0 = recombine_q8x4_422(hp0, mp0, lp0);
                    v1 = recombine_q8x4_422(hp1, mp1, lp1);
                    const auto* d_all = reinterpret_cast<const uint16_t*>(
                        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
                    d0 = __half2float(__ushort_as_half(__ldg(d_all + tb * 16u + std::size_t(row_in_tile))));
                } else {
                    const std::size_t idx = std::size_t(row_in_tile) * std::size_t(NB) + std::size_t(kbx);
                    const auto* tail_hi4 = reinterpret_cast<const uint32_t*>(
                        hi_base + std::size_t(n_full_tiles) * std::size_t(NB) * 256u);
                    const auto* tail_d = reinterpret_cast<const uint16_t*>(
                        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u) +
                        std::size_t(n_full_tiles) * std::size_t(NB) * 16u;
                    const auto* tail_mid2 = reinterpret_cast<const uint16_t*>(
                        hi_base + std::size_t(n_out) * std::size_t(NB) * 18u +
                        std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
                    const auto* tail_lo2 = reinterpret_cast<const uint16_t*>(
                        lo_base + std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
                    const uint32_t hw0 = __ldg(tail_hi4 + idx * 4u + std::size_t(tig0));
                    const uint32_t hw1 = __ldg(tail_hi4 + idx * 4u + std::size_t(tig1));
                    const uint16_t mw0 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig0));
                    const uint16_t mw1 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig1));
                    const uint16_t lw0 = __ldg(tail_lo2 + idx * 4u + std::size_t(tig0));
                    const uint16_t lw1 = __ldg(tail_lo2 + idx * 4u + std::size_t(tig1));
                    const uint16_t hp0 = use_y ? static_cast<uint16_t>(hw0 >> 16) : static_cast<uint16_t>(hw0 & 0xFFFFu);
                    const uint16_t hp1 = use_y ? static_cast<uint16_t>(hw1 >> 16) : static_cast<uint16_t>(hw1 & 0xFFFFu);
                    const uint8_t mp0 = use_y ? static_cast<uint8_t>(mw0 >> 8) : static_cast<uint8_t>(mw0 & 0xFFu);
                    const uint8_t mp1 = use_y ? static_cast<uint8_t>(mw1 >> 8) : static_cast<uint8_t>(mw1 & 0xFFu);
                    const uint8_t lp0 = use_y ? static_cast<uint8_t>(lw0 >> 8) : static_cast<uint8_t>(lw0 & 0xFFu);
                    const uint8_t lp1 = use_y ? static_cast<uint8_t>(lw1 >> 8) : static_cast<uint8_t>(lw1 & 0xFFu);
                    v0 = recombine_q8x4_422(hp0, mp0, lp0);
                    v1 = recombine_q8x4_422(hp1, mp1, lp1);
                    d0 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
                }
                const int4 e = xe[kbx * 4 + p];
                int sumi = STRATA_DP4A(v0, e.x, 0);
                sumi = STRATA_DP4A(v1, e.y, sumi);
                sv += d0 * __int_as_float(e.z) * float(sumi);
            }
        }
        out = (v == 0) ? sv : (out + sv);
    }
    return warp_sum(out);
}

// ---- 1-Warp Exact Seed Pass: Evaluates Stage-1 top approximate row exactly to raise best_lb4_u & best_lb6_u ----
// Eliminates the winner's -rad penalty before Stage 1.5 refine & Stage 2, tightening pruning margin ~2x (0-ULP exact).

template <int NB, bool USE_RAW_Q80>
__global__ void __launch_bounds__(32) q80_bp_eval_seed_kernel(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_, int n_out,
    BpScratchHdr* hdr_) {

    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    pdl_wait();
    pdl_trigger();

    const int t = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (hdr->bad_col[t] != 0u) return;

    const unsigned long long seed_pk = hdr->seed_best[t];
    if (seed_pk == 0ull) return;
    const int row = int(0xffffffffu - static_cast<uint32_t>(seed_pk & 0xffffffffull));
    if (row < 0 || row >= n_out) return;

    __shared__ __align__(16) int4 xe[NB * 4];
    const Q81Block* xt = x + std::size_t(t) * std::size_t(NB);
    for (int i = lane; i < NB * 4; i += 32) {
        const int b = i >> 2;
        const int p = i & 3;
        const Q81Block* blk = xt + b;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * p;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(dx), 0);
    }
    __syncthreads();

    const float val = exact_q80_row_dot_1col<NB, USE_RAW_Q80>(
        hi_base, lo_base, raw_q80, xe, row, n_out, lane);

    if (lane == 0 && isfinite_bits(val)) {
        const uint32_t u_val = float_to_ordered_u32(val);
        atomicMax(&hdr->best_lb4_u[t], u_val);
        atomicMax(&hdr->best_lb6_u[t], u_val);
        atomicMax(&hdr->best_packed[t], pack_val_row(val, row));
    }
}

// ---- Stage 2: Row-Exact 0-ULP Virtual-Warp Exact Argmax over Surviving Rows ----

template <int NB, bool USE_RAW_Q80>
__global__ void __launch_bounds__(128, 2) q80_bp_exact_argmax_kernel(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_,
    int n_out, int ncols,
    BpScratchHdr* hdr_,
    const float* d_tile_hi4_,
    const float* d_tile_hi6_,
    const half* d_row_buf_,
    int32_t* out_ids_,
    float* out_logits_,
    uint32_t* out_nonfinite_,
    int nonfinite_stride) {

    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    BpScratchHdr* STRATA_PDL_RESTRICT hdr = hdr_;
    const float* STRATA_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    const float* STRATA_PDL_RESTRICT d_tile_hi6 = d_tile_hi6_;
    const half* STRATA_PDL_RESTRICT d_row_buf = d_row_buf_;
    int32_t* STRATA_PDL_RESTRICT out_ids = out_ids_;
    float* STRATA_PDL_RESTRICT out_logits = out_logits_;
    uint32_t* STRATA_PDL_RESTRICT out_nonfinite = out_nonfinite_;
    pdl_wait();
    pdl_trigger();

    constexpr int WARPS = 4;
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ float wbest_v[WARPS];
    __shared__ int wbest_i[WARPS];
    __shared__ uint32_t wsurv[WARPS];
    __shared__ uint32_t wnf[WARPS];
    __shared__ bool is_last_col;

    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const Q81Block* xt = x + std::size_t(t) * std::size_t(NB);
    for (int i = tid; i < NB * 4; i += 128) {
        const int b = i >> 2;
        const int p = i & 3;
        const Q81Block* blk = xt + b;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * p;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float dx = __low2float(*reinterpret_cast<const half2*>(&dsb));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(dx), 0);
    }
    __syncthreads();

    const float neg_inf = __int_as_float(0xff800000);
    const bool col_is_bad = (hdr->bad_col[t] != 0u);
    const float final_lo4 = col_is_bad ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[t]);
    const float final_lo6 = col_is_bad ? neg_inf : ordered_u32_to_float(hdr->best_lb6_u[t]);

    const int n_tiles = (n_out + 15) >> 4;
    const float* th4_col = d_tile_hi4 + std::size_t(t) * std::size_t(n_tiles);
    const float* th6_col = d_tile_hi6 + std::size_t(t) * std::size_t(n_tiles);
    const half* row_ub_col = d_row_buf + std::size_t(t) * std::size_t(n_out);

    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    float best_v = neg_inf;
    int best_i = -1;
    uint32_t surv_rows = 0u;
    uint32_t saw_nf = 0u;

    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        if (__ldg(th4_col + tile) < final_lo4) continue;
        if (__ldg(th6_col + tile) < final_lo6) continue;

        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);

        for (int row = r0; row < r_end; ++row) {
            // Individual row filter using FP16 upper bound + >2x FP16 rounding slack (warp-uniform!).
            const float rub = __half2float(__ldg(row_ub_col + row));
            if (isfinite_bits(rub) && (rub + fmaf(fabsf(rub), 1e-3f, 5e-4f)) < final_lo6) continue;

            if (lane == 0) ++surv_rows;
            const float val = exact_q80_row_dot_1col<NB, USE_RAW_Q80>(
                hi_base, lo_base, raw_q80, xe, row, n_out, lane);
            if (lane == 0) {
                if (!isfinite_bits(val)) saw_nf = 1u;
                if (!isnan_bits(val)) {
                    if (best_i < 0 || val > best_v || (val == best_v && row < best_i)) {
                        best_v = val;
                        best_i = row;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        wbest_v[warp] = best_v;
        wbest_i[warp] = best_i;
        wsurv[warp] = surv_rows;
        wnf[warp] = saw_nf;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = neg_inf;
        int bi = -1;
        uint32_t cta_surv = 0u;
        uint32_t cta_nf = 0u;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            cta_surv += wsurv[w];
            cta_nf |= wnf[w];
            const int wi = wbest_i[w];
            if (wi >= 0) {
                const float wv = wbest_v[w];
                if (bi < 0 || wv > bv || (wv == bv && wi < bi)) {
                    bv = wv;
                    bi = wi;
                }
            }
        }
        if (cta_surv != 0u) atomicAdd(&hdr->survivors[t], cta_surv);
        if (cta_nf != 0u) atomicOr(&hdr->nonfinite_col[t], 1u);
        if (bi >= 0) {
            const unsigned long long packed =
                (static_cast<unsigned long long>(float_to_ordered_u32(bv)) << 32) |
                static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(bi));
            atomicMax(&hdr->best_packed[t], packed);
        }
        __threadfence();
        is_last_col = (atomicAdd(&hdr->done_ctas_col[t], 1u) == gridDim.x - 1u);
    }
    __syncthreads();

    if (!is_last_col) return;
    __threadfence();

    if (tid == 0) {
        const unsigned long long p = atomicAdd(&hdr->best_packed[t], 0ull);
        float win_val = neg_inf;
        if (p == 0ull) {
            out_ids[t] = 0;
            if (out_logits != nullptr) out_logits[t] = win_val;
        } else {
            win_val = ordered_u32_to_float(static_cast<uint32_t>(p >> 32));
            out_ids[t] = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(p & 0xffffffffull));
            if (out_logits != nullptr) out_logits[t] = win_val;
        }
        if (out_nonfinite != nullptr) {
            const uint32_t col_bad =
                (p == 0ull || !isfinite_bits(win_val) ||
                 atomicAdd(&hdr->nonfinite_col[t], 0u) != 0u ||
                 atomicAdd(&hdr->bad_col[t], 0u) != 0u) ? 1u : 0u;
            if (nonfinite_stride > 0) {
                out_nonfinite[std::size_t(t) * std::size_t(nonfinite_stride)] = col_bad;
            } else {
                if (col_bad != 0u) atomicOr(&hdr->any_nonfinite, 1u);
                __threadfence();
                if (atomicAdd(&hdr->done_cols, 1u) == static_cast<uint32_t>(ncols - 1)) {
                    __threadfence();
                    out_nonfinite[0] = (atomicAdd(&hdr->any_nonfinite, 0u) != 0u) ? 1u : 0u;
                }
            }
        }
    }
    if (out_nonfinite != nullptr && nonfinite_stride > 1) {
        uint32_t* dst = out_nonfinite + std::size_t(t) * std::size_t(nonfinite_stride);
        for (int b = 1 + tid; b < nonfinite_stride; b += 128) {
            dst[b] = 0u;
        }
    }
}

// ---- Full-Logits Exact MMVQ from Contiguous 4+2+2 Bit-Planes (0-ULP Bitwise native_q8_0_mmvq) ----

template <int NB, int MAX_NC>
__device__ __forceinline__ void load_xe_shared_multi(const Q81Block* __restrict__ x, int col0, int nc,
                                                     int2 (*__restrict__ xq)[NB * 4],
                                                     float (*__restrict__ xdx)[NB]) {
    const int tid = int(threadIdx.x);
    for (int i = tid; i < nc * NB * 4; i += WPB_FULL * WARP) {
        const int c = i / (NB * 4);
        const int rem = i - c * (NB * 4);
        const int b = rem >> 2;
        const int p = rem & 3;
        const Q81Block* blk = x + std::size_t(col0 + c) * std::size_t(NB) + std::size_t(b);
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * p;
        xq[c][rem] = make_int2(__ldg(q8), __ldg(q8 + 1));
        if (p == 0) {
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
            xdx[c][b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
        }
    }
}

template <int NB, int MAX_NC, bool EXACT>
__global__ void __launch_bounds__(WPB_FULL * WARP, MAX_NC <= 8 ? 2 : 1) q80_bp_mmvq_full_kernel(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q81Block* __restrict__ x, float* __restrict__ y,
    int n_out, int col0, int nc) {

    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64, 3 for NB=80
    // Compact Q8_1 shared-memory layout: 2880 B/col (NB=80) or 2304 B/col (NB=64) ->
    // 23.0 KB at MAX_NC=8 (2 CTAs/SM) and 46.1 KB at MAX_NC=16 (1 CTA/SM, fits static 48 KB on all archs).
    __shared__ __align__(16) int2 xq[MAX_NC][NB * 4];
    __shared__ float xdx[MAX_NC][NB];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..7 -> matches g inside each 16-row tile!
    const int p = lane & 3;
    const int b0 = lane >> 2;
    const int tig0 = (p & 1) * 2;
    const int tig1 = tig0 + 1;
    const int use_y = p >> 1;

    load_xe_shared_multi<NB, MAX_NC>(x, col0, EXACT ? MAX_NC : nc, xq, xdx);
    __syncthreads();

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;

    const auto* hi4_tiled_all = reinterpret_cast<const uint2*>(hi_base);
    const auto* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const auto* mid2_tiled_all = reinterpret_cast<const uint32_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 18u);
    const auto* lo2_tiled_all = reinterpret_cast<const uint32_t*>(lo_base);

    const auto* tail_hi4 = reinterpret_cast<const uint32_t*>(
        hi_base + std::size_t(n_full_tiles) * std::size_t(NB) * 256u);
    const auto* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;
    const auto* tail_mid2 = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 18u +
        std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
    const auto* tail_lo2 = reinterpret_cast<const uint16_t*>(
        lo_base + std::size_t(n_full_tiles) * std::size_t(NB) * 128u);

    const int sh_r0 = use_y * 16;
    const int sh_r1 = sh_r0 + 8;

    for (int tile = int(blockIdx.x); tile < n_tiles; tile += int(gridDim.x)) {
        if (tile < n_full_tiles) {
            const uint2* hi4_tile = hi4_tiled_all + std::size_t(tile) * std::size_t(NB) * 32u;
            const uint16_t* d_tile = d_tiled_all + std::size_t(tile) * std::size_t(NB) * 16u;
            const uint32_t* mid2_tile = mid2_tiled_all + std::size_t(tile) * std::size_t(NB) * 32u;
            const uint32_t* lo2_tile = lo2_tiled_all + std::size_t(tile) * std::size_t(NB) * 32u;

            float out0[MAX_NC], out1[MAX_NC];
#pragma unroll
            for (int c = 0; c < MAX_NC; ++c) { out0[c] = 0.0f; out1[c] = 0.0f; }

#pragma unroll
            for (int v = 0; v < 4; ++v) {
                float sv0[MAX_NC], sv1[MAX_NC];
#pragma unroll
                for (int c = 0; c < MAX_NC; ++c) { sv0[c] = 0.0f; sv1[c] = 0.0f; }
#pragma unroll
                for (int iter = 0; iter < NP; ++iter) {
                    const int kbx = 8 * v + b0 + 32 * iter;
                    if (kbx < NB) {
                        const std::size_t base_l = std::size_t(kbx) * 32u + std::size_t(warp * 4);
                        const uint2 hpk0 = ld_stream(hi4_tile + base_l + std::size_t(tig0));
                        const uint2 hpk1 = ld_stream(hi4_tile + base_l + std::size_t(tig1));
                        const uint32_t mpk0 = ld_stream(mid2_tile + base_l + std::size_t(tig0));
                        const uint32_t mpk1 = ld_stream(mid2_tile + base_l + std::size_t(tig1));
                        const uint32_t lpk0 = ld_stream(lo2_tile + base_l + std::size_t(tig0));
                        const uint32_t lpk1 = ld_stream(lo2_tile + base_l + std::size_t(tig1));
                        const uint32_t hw0 = use_y ? hpk0.y : hpk0.x;
                        const uint32_t hw1 = use_y ? hpk1.y : hpk1.x;

                        const int r0_v0 = recombine_q8x4_422(static_cast<uint16_t>(hw0 & 0xFFFFu),
                                                             static_cast<uint8_t>((mpk0 >> sh_r0) & 0xFFu),
                                                             static_cast<uint8_t>((lpk0 >> sh_r0) & 0xFFu));
                        const int r0_v1 = recombine_q8x4_422(static_cast<uint16_t>(hw1 & 0xFFFFu),
                                                             static_cast<uint8_t>((mpk1 >> sh_r0) & 0xFFu),
                                                             static_cast<uint8_t>((lpk1 >> sh_r0) & 0xFFu));
                        const int r1_v0 = recombine_q8x4_422(static_cast<uint16_t>(hw0 >> 16),
                                                             static_cast<uint8_t>((mpk0 >> sh_r1) & 0xFFu),
                                                             static_cast<uint8_t>((lpk0 >> sh_r1) & 0xFFu));
                        const int r1_v1 = recombine_q8x4_422(static_cast<uint16_t>(hw1 >> 16),
                                                             static_cast<uint8_t>((mpk1 >> sh_r1) & 0xFFu),
                                                             static_cast<uint8_t>((lpk1 >> sh_r1) & 0xFFu));
                        const uint16_t* db = d_tile + std::size_t(kbx) * 16u;
                        const float d0 = __half2float(__ushort_as_half(ld_stream(db + warp)));
                        const float d1 = __half2float(__ushort_as_half(ld_stream(db + 8 + warp)));

#pragma unroll
                        for (int c = 0; c < MAX_NC; ++c) {
                            if (EXACT || c < nc) {
                                const int2 e = xq[c][kbx * 4 + p];
                                const float dx = xdx[c][kbx];
                                int sumi0 = STRATA_DP4A(r0_v0, e.x, 0);
                                sumi0 = STRATA_DP4A(r0_v1, e.y, sumi0);
                                sv0[c] += d0 * dx * float(sumi0);
                                int sumi1 = STRATA_DP4A(r1_v0, e.x, 0);
                                sumi1 = STRATA_DP4A(r1_v1, e.y, sumi1);
                                sv1[c] += d1 * dx * float(sumi1);
                            }
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < MAX_NC; ++c) {
                    if (EXACT || c < nc) {
                        out0[c] = (v == 0) ? sv0[c] : (out0[c] + sv0[c]);
                        out1[c] = (v == 0) ? sv1[c] : (out1[c] + sv1[c]);
                    }
                }
            }

            const int row0 = tile * 16 + warp;
            const int row1 = row0 + 8;
#pragma unroll
            for (int c = 0; c < MAX_NC; ++c) {
                if (EXACT || c < nc) {
                    const float val0 = warp_sum(out0[c]);
                    const float val1 = warp_sum(out1[c]);
                    if (lane == 0) {
                        const std::size_t col_off = std::size_t(col0 + c) * std::size_t(n_out);
                        y[col_off + std::size_t(row0)] = val0;
                        y[col_off + std::size_t(row1)] = val1;
                    }
                }
            }
        } else {
            const int rem = n_out & 15;
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const int i = half_idx * 8 + warp;
                if (i >= rem) continue;
                float out[MAX_NC];
#pragma unroll
                for (int c = 0; c < MAX_NC; ++c) out[c] = 0.0f;
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    float sv[MAX_NC];
#pragma unroll
                    for (int c = 0; c < MAX_NC; ++c) sv[c] = 0.0f;
#pragma unroll
                    for (int iter = 0; iter < NP; ++iter) {
                        const int kbx = 8 * v + b0 + 32 * iter;
                        if (kbx < NB) {
                            const std::size_t idx = std::size_t(i) * std::size_t(NB) + std::size_t(kbx);
                            const uint32_t hw0 = __ldg(tail_hi4 + idx * 4u + std::size_t(tig0));
                            const uint32_t hw1 = __ldg(tail_hi4 + idx * 4u + std::size_t(tig1));
                            const uint16_t mw0 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig0));
                            const uint16_t mw1 = __ldg(tail_mid2 + idx * 4u + std::size_t(tig1));
                            const uint16_t lw0 = __ldg(tail_lo2 + idx * 4u + std::size_t(tig0));
                            const uint16_t lw1 = __ldg(tail_lo2 + idx * 4u + std::size_t(tig1));
                            const uint16_t hp0 = use_y ? static_cast<uint16_t>(hw0 >> 16) : static_cast<uint16_t>(hw0 & 0xFFFFu);
                            const uint16_t hp1 = use_y ? static_cast<uint16_t>(hw1 >> 16) : static_cast<uint16_t>(hw1 & 0xFFFFu);
                            const uint8_t mp0 = use_y ? static_cast<uint8_t>(mw0 >> 8) : static_cast<uint8_t>(mw0 & 0xFFu);
                            const uint8_t mp1 = use_y ? static_cast<uint8_t>(mw1 >> 8) : static_cast<uint8_t>(mw1 & 0xFFu);
                            const uint8_t lp0 = use_y ? static_cast<uint8_t>(lw0 >> 8) : static_cast<uint8_t>(lw0 & 0xFFu);
                            const uint8_t lp1 = use_y ? static_cast<uint8_t>(lw1 >> 8) : static_cast<uint8_t>(lw1 & 0xFFu);
                            const int v0 = recombine_q8x4_422(hp0, mp0, lp0);
                            const int v1 = recombine_q8x4_422(hp1, mp1, lp1);
                            const float d0 = __half2float(__ushort_as_half(__ldg(tail_d + idx)));
#pragma unroll
                            for (int c = 0; c < MAX_NC; ++c) {
                                if (EXACT || c < nc) {
                                    const int2 e = xq[c][kbx * 4 + p];
                                    const float dx = xdx[c][kbx];
                                    int sumi = STRATA_DP4A(v0, e.x, 0);
                                    sumi = STRATA_DP4A(v1, e.y, sumi);
                                    sv[c] += d0 * dx * float(sumi);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int c = 0; c < MAX_NC; ++c) {
                        if (EXACT || c < nc) {
                            out[c] = (v == 0) ? sv[c] : (out[c] + sv[c]);
                        }
                    }
                }
                const int row = n_full_tiles * 16 + i;
#pragma unroll
                for (int c = 0; c < MAX_NC; ++c) {
                    if (EXACT || c < nc) {
                        const float val = warp_sum(out[c]);
                        if (lane == 0) {
                            y[std::size_t(col0 + c) * std::size_t(n_out) + std::size_t(row)] = val;
                        }
                    }
                }
            }
        }
    }
}

// ---- Host Launch & Staging Helpers ----

struct CudaBuf {
    void* ptr = nullptr;
    ~CudaBuf() {
        if (ptr != nullptr) cudaFree(ptr);
    }
    CudaBuf() = default;
    CudaBuf(const CudaBuf&) = delete;
    CudaBuf& operator=(const CudaBuf&) = delete;
};

void check_cuda_err(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

void check_cuda(const char* what) {
    check_cuda_err(cudaGetLastError(), what);
}

int current_cc() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return 0;
    }
    int mj = 0, mn = 0;
    if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return strata::cc_major_of(mj) * 10 + strata::cc_minor_of(mn);
#endif
}

bool use_tc_screen() {
    static const int env = []() -> int {
        const char* v = std::getenv("STRATA_Q80_BP_TC");
        if (v == nullptr || v[0] == '\0') return 1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0 || strata::core::tc_disabled_by_env()) return false;
    const int cc = current_cc();
    if (cc >= 80) return true;
    if (cc == 75) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            return !strata::core::is_turing_non_tc_name(prop.name);
        }
        (void) cudaGetLastError();
    }
    return false;
}

int full_mmvq_grid_for(int n_tiles) {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms <= 0) {
        (void) cudaGetLastError();
        sms = 32;
    }
    return std::max(1, std::min(n_tiles, sms * 4));
}

std::size_t alloc_staging_tiles(CudaBuf& buf, std::size_t tile_bytes, int max_tiles, const char* who) {
    const std::size_t caps[4] = {
        kMaxStageBytes,
        std::size_t(4u) << 20,
        std::size_t(1u) << 20,
        tile_bytes,
    };
    for (std::size_t cap : caps) {
        const int tiles = std::max(1, std::min(max_tiles, int(cap / tile_bytes)));
        const std::size_t bytes = std::size_t(tiles) * tile_bytes;
        if (cudaMalloc(&buf.ptr, bytes) == cudaSuccess) {
            return std::size_t(tiles);
        }
        (void) cudaGetLastError();
    }
    throw std::runtime_error(std::string(who) + ": failed to allocate transient staging buffer");
}

template <int NB>
void pack_inplace_nb(uint8_t* base, int n_out, cudaStream_t s) {
    constexpr std::size_t kRowBytes = std::size_t(NB) * 34u;
    constexpr std::size_t kTileBytes = 16u * kRowBytes;
    const std::size_t w_bytes = std::size_t(n_out) * kRowBytes;
    const int n_tiles = (n_out + 15) >> 4;
    uint8_t* hi_base = base;
    uint8_t* lo_base = base + std::size_t(n_out) * std::size_t(NB) * 26u;
    float2* d_rho = nullptr;
    uint16_t* d_rho4_sb = nullptr;
    rho_cache().acquire(base, NB * 32, n_out, d_rho, d_rho4_sb);

    const bool can_full_d2d = [&]() {
        if (w_bytes <= kMaxStageBytes) return true;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return free_b > w_bytes + (std::size_t(256u) << 20);
    }();
    if (can_full_d2d) {
        CudaBuf tmp;
        if (cudaMalloc(&tmp.ptr, w_bytes) == cudaSuccess) {
            check_cuda_err(cudaMemcpyAsync(tmp.ptr, base, w_bytes, cudaMemcpyDeviceToDevice, s),
                           "q80_bp_pack_inplace D2D stage");
            const unsigned grid = static_cast<unsigned>((n_tiles + 7) / 8);
            q80_bp_pack_chunk_kernel<NB, true><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(tmp.ptr), hi_base, lo_base, d_rho, d_rho4_sb, n_out, 0, n_tiles);
            check_cuda("q80_bp_pack_inplace kernel");
            check_cuda_err(cudaStreamSynchronize(s), "q80_bp_pack_inplace sync");
            return;
        }
        (void) cudaGetLastError();
    }

    struct FreeDeleter { void operator()(uint8_t* p) const noexcept { std::free(p); } };
    std::unique_ptr<uint8_t[], FreeDeleter> h_src(static_cast<uint8_t*>(std::malloc(w_bytes)));
    if (!h_src) throw std::bad_alloc();
    check_cuda_err(cudaMemcpyAsync(h_src.get(), base, w_bytes, cudaMemcpyDeviceToHost, s),
                   "q80_bp_pack_inplace D2H");
    check_cuda_err(cudaStreamSynchronize(s), "q80_bp_pack_inplace D2H sync");

    CudaBuf chunk;
    const int chunk_tiles = static_cast<int>(alloc_staging_tiles(chunk, kTileBytes, n_tiles, "q80_bp_pack_inplace"));
    for (int tile0 = 0; tile0 < n_tiles; tile0 += chunk_tiles) {
        const int cnt_tiles = (std::min)(chunk_tiles, n_tiles - tile0);
        const int row0 = tile0 * 16;
        const int cnt_rows = (std::min)(cnt_tiles * 16, n_out - row0);
        const std::size_t copy_bytes = std::size_t(cnt_rows) * kRowBytes;
        check_cuda_err(cudaMemcpyAsync(chunk.ptr, h_src.get() + std::size_t(row0) * kRowBytes,
                                       copy_bytes, cudaMemcpyHostToDevice, s),
                       "q80_bp_pack_inplace H2D chunk");
        const unsigned grid = static_cast<unsigned>((cnt_tiles + 7) / 8);
        q80_bp_pack_chunk_kernel<NB, true><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(chunk.ptr), hi_base, lo_base, d_rho, d_rho4_sb, n_out, tile0, cnt_tiles);
        check_cuda("q80_bp_pack_inplace chunk kernel");
    }
    check_cuda_err(cudaStreamSynchronize(s), "q80_bp_pack_inplace final sync");
}

template <int NB>
void unpack_inplace_nb(uint8_t* base, int n_out, cudaStream_t s) {
    constexpr std::size_t kRowBytes = std::size_t(NB) * 34u;
    constexpr std::size_t kTileBytes = 16u * kRowBytes;
    const std::size_t w_bytes = std::size_t(n_out) * kRowBytes;
    const int n_full_tiles = n_out >> 4;
    const int rem = n_out & 15;

    rho_cache().release(base);

    if (w_bytes <= kMaxStageBytes) {
        CudaBuf tmp;
        if (cudaMalloc(&tmp.ptr, w_bytes) == cudaSuccess) {
            check_cuda_err(cudaMemcpyAsync(tmp.ptr, base, w_bytes, cudaMemcpyDeviceToDevice, s),
                           "q80_bp_unpack_inplace D2D stage");
            const auto* src_hi = static_cast<const uint8_t*>(tmp.ptr);
            const auto* src_d = src_hi + std::size_t(n_out) * std::size_t(NB) * 16u;
            const auto* src_mid2 = src_hi + std::size_t(n_out) * std::size_t(NB) * 18u;
            const auto* src_lo2 = src_hi + std::size_t(n_out) * std::size_t(NB) * 26u;
            if (n_full_tiles > 0) {
                const unsigned grid = static_cast<unsigned>((n_full_tiles + 7) / 8);
                q80_bp_unpack_full_tiles_kernel<NB><<<grid, 256, 0, s>>>(
                    reinterpret_cast<const uint2*>(src_hi),
                    reinterpret_cast<const uint16_t*>(src_d),
                    reinterpret_cast<const uint32_t*>(src_mid2),
                    reinterpret_cast<const uint32_t*>(src_lo2),
                    base, n_full_tiles);
                check_cuda("q80_bp_unpack_inplace full tiles");
            }
            if (rem > 0) {
                q80_bp_unpack_tail_kernel<NB><<<1, 32, 0, s>>>(
                    reinterpret_cast<const uint32_t*>(src_hi + std::size_t(n_full_tiles) * std::size_t(NB) * 256u),
                    reinterpret_cast<const uint16_t*>(src_d) + std::size_t(n_full_tiles) * std::size_t(NB) * 16u,
                    reinterpret_cast<const uint16_t*>(src_mid2 + std::size_t(n_full_tiles) * std::size_t(NB) * 128u),
                    reinterpret_cast<const uint16_t*>(src_lo2 + std::size_t(n_full_tiles) * std::size_t(NB) * 128u),
                    base + std::size_t(n_full_tiles * 16) * kRowBytes, rem);
                check_cuda("q80_bp_unpack_inplace tail");
            }
            check_cuda_err(cudaStreamSynchronize(s), "q80_bp_unpack_inplace sync");
            return;
        }
        (void) cudaGetLastError();
    }

    std::vector<uint8_t> h_src(w_bytes);
    check_cuda_err(cudaMemcpyAsync(h_src.data(), base, w_bytes, cudaMemcpyDeviceToHost, s),
                   "q80_bp_unpack_inplace D2H");
    check_cuda_err(cudaStreamSynchronize(s), "q80_bp_unpack_inplace D2H sync");

    const uint8_t* h_hi4 = h_src.data();
    const uint8_t* h_d = h_hi4 + std::size_t(n_out) * std::size_t(NB) * 16u;
    const uint8_t* h_mid2 = h_hi4 + std::size_t(n_out) * std::size_t(NB) * 18u;
    const uint8_t* h_lo2 = h_hi4 + std::size_t(n_out) * std::size_t(NB) * 26u;

    CudaBuf chunk;
    const int max_t = std::max(1, n_full_tiles);
    const int chunk_tiles = static_cast<int>(alloc_staging_tiles(chunk, kTileBytes, max_t, "q80_bp_unpack_inplace"));
    auto* d_chunk = static_cast<uint8_t*>(chunk.ptr);

    for (int tile0 = 0; tile0 < n_full_tiles; tile0 += chunk_tiles) {
        const int cnt = std::min(chunk_tiles, n_full_tiles - tile0);
        const std::size_t hi4_b = std::size_t(cnt) * std::size_t(NB) * 256u;
        const std::size_t d_b = std::size_t(cnt) * std::size_t(NB) * 32u;
        const std::size_t mid2_b = std::size_t(cnt) * std::size_t(NB) * 128u;
        const std::size_t lo2_b = mid2_b;
        uint8_t* d_hi4_c = d_chunk;
        uint8_t* d_d_c = d_hi4_c + hi4_b;
        uint8_t* d_mid2_c = d_d_c + d_b;
        uint8_t* d_lo2_c = d_mid2_c + mid2_b;

        check_cuda_err(cudaMemcpyAsync(d_hi4_c, h_hi4 + std::size_t(tile0) * std::size_t(NB) * 256u,
                                       hi4_b, cudaMemcpyHostToDevice, s),
                       "q80_bp_unpack_inplace H2D hi4");
        check_cuda_err(cudaMemcpyAsync(d_d_c, h_d + std::size_t(tile0) * std::size_t(NB) * 32u,
                                       d_b, cudaMemcpyHostToDevice, s),
                       "q80_bp_unpack_inplace H2D d");
        check_cuda_err(cudaMemcpyAsync(d_mid2_c, h_mid2 + std::size_t(tile0) * std::size_t(NB) * 128u,
                                       mid2_b, cudaMemcpyHostToDevice, s),
                       "q80_bp_unpack_inplace H2D mid2");
        check_cuda_err(cudaMemcpyAsync(d_lo2_c, h_lo2 + std::size_t(tile0) * std::size_t(NB) * 128u,
                                       lo2_b, cudaMemcpyHostToDevice, s),
                       "q80_bp_unpack_inplace H2D lo2");

        const unsigned grid = static_cast<unsigned>((cnt + 7) / 8);
        q80_bp_unpack_full_tiles_kernel<NB><<<grid, 256, 0, s>>>(
            reinterpret_cast<const uint2*>(d_hi4_c),
            reinterpret_cast<const uint16_t*>(d_d_c),
            reinterpret_cast<const uint32_t*>(d_mid2_c),
            reinterpret_cast<const uint32_t*>(d_lo2_c),
            base + std::size_t(tile0 * 16) * kRowBytes, cnt);
        check_cuda("q80_bp_unpack_inplace chunk kernel");
    }

    if (rem > 0) {
        const std::size_t hi4_b = std::size_t(rem) * std::size_t(NB) * 16u;
        const std::size_t d_b = std::size_t(rem) * std::size_t(NB) * 2u;
        const std::size_t mid2_b = std::size_t(rem) * std::size_t(NB) * 8u;
        const std::size_t lo2_b = mid2_b;
        uint8_t* d_hi4_t = d_chunk;
        uint8_t* d_d_t = d_hi4_t + hi4_b;
        uint8_t* d_mid2_t = d_d_t + d_b;
        uint8_t* d_lo2_t = d_mid2_t + mid2_b;
        check_cuda_err(cudaMemcpyAsync(d_hi4_t, h_hi4 + std::size_t(n_full_tiles) * std::size_t(NB) * 256u,
                                       hi4_b, cudaMemcpyHostToDevice, s),
                       "q80_bp_unpack_inplace H2D tail hi4");
        check_cuda_err(cudaMemcpyAsync(d_d_t, h_d + std::size_t(n_full_tiles) * std::size_t(NB) * 32u,
                                       d_b, cudaMemcpyHostToDevice, s),
                       "q80_bp_unpack_inplace H2D tail d");
        check_cuda_err(cudaMemcpyAsync(d_mid2_t, h_mid2 + std::size_t(n_full_tiles) * std::size_t(NB) * 128u,
                                       mid2_b, cudaMemcpyHostToDevice, s),
                       "q80_bp_unpack_inplace H2D tail mid2");
        check_cuda_err(cudaMemcpyAsync(d_lo2_t, h_lo2 + std::size_t(n_full_tiles) * std::size_t(NB) * 128u,
                                       lo2_b, cudaMemcpyHostToDevice, s),
                       "q80_bp_unpack_inplace H2D tail lo2");
        q80_bp_unpack_tail_kernel<NB><<<1, 32, 0, s>>>(
            reinterpret_cast<const uint32_t*>(d_hi4_t),
            reinterpret_cast<const uint16_t*>(d_d_t),
            reinterpret_cast<const uint16_t*>(d_mid2_t),
            reinterpret_cast<const uint16_t*>(d_lo2_t),
            base + std::size_t(n_full_tiles * 16) * kRowBytes, rem);
        check_cuda("q80_bp_unpack_inplace tail kernel");
    }
    check_cuda_err(cudaStreamSynchronize(s), "q80_bp_unpack_inplace final sync");
}

template <typename... KArgs, typename... Args>
inline void q80_bp_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, cudaStream_t s, Args&&... args) {
#if !defined(__HIPCC__)
    launch_pdl(kernel, grid, block, 0, s, std::forward<Args>(args)...);
#else
    kernel<<<grid, block, 0, s>>>(std::forward<Args>(args)...);
#endif
}

template <int NB, bool USE_RAW_Q80>
void dispatch_argmax_nb(const uint8_t* hi_base, const uint8_t* lo_base,
                        const Q80Block* raw_q80, const Q81Block* x,
                        int n_out, int ncols, void* scratch,
                        int32_t* out_ids, float* out_logits, cudaStream_t s,
                        uint32_t* out_nonfinite, int nonfinite_stride) {
    const int n_tiles = (n_out + 15) >> 4;
    const std::size_t tile_hi_bytes = align256(std::size_t(ncols) * std::size_t(n_tiles) * sizeof(float));

    auto* sc = reinterpret_cast<uint8_t*>(scratch);
    auto* hdr = reinterpret_cast<BpScratchHdr*>(sc);
    auto* d_tile_hi4 = reinterpret_cast<float*>(sc + kHdrPaddedBytes);
    auto* d_tile_hi6 = reinterpret_cast<float*>(sc + kHdrPaddedBytes + tile_hi_bytes);
    auto* d_row_buf = reinterpret_cast<half*>(sc + kHdrPaddedBytes + 2u * tile_hi_bytes);
    const float2* d_rho = nullptr;
    const uint16_t* d_rho4_sb = nullptr;
    rho_cache().lookup(hi_base, NB * 32, n_out, d_rho, d_rho4_sb);

    // 1. Prep: reset header & compute ||x_q||_2 (total + 8-group), x_sum, x_abs (<3 us).
    q80_bp_launch(q80_bp_prep_kernel<NB>, dim3(unsigned(ncols)), dim3(128), s, x, ncols, hdr);

    // 2. Stage 1 (4-bit Plane 0) -> 1-warp exact seed pass -> Stage 1.5 (6-bit refine on surviving tiles).
    const unsigned grid_s1 = static_cast<unsigned>((n_tiles + 3) / 4);
    if (ncols == 1) {
        if (d_rho4_sb != nullptr) {
            q80_bp_launch(q80_bp_screen_dp4a_t1_kernel<NB, true>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, hdr, d_tile_hi4, d_row_buf);
        } else {
            q80_bp_launch(q80_bp_screen_dp4a_t1_kernel<NB, false>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, hdr, d_tile_hi4, d_row_buf);
        }
        q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(1), dim3(32), s,
                      hi_base, lo_base, raw_q80, x, n_out, hdr);
        q80_bp_launch(q80_bp_refine_dp4a_t1_kernel<NB>, dim3(grid_s1), dim3(128), s,
                      hi_base, d_rho, x, n_out, hdr, d_tile_hi4, d_tile_hi6, d_row_buf);
    } else if (use_tc_screen()) {
        if (ncols <= 8) {
            q80_bp_launch(q80_bp_screen_tc_kernel<NB, 1>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, hdr, d_tile_hi4, d_row_buf);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_refine_tc_kernel<NB, 1>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf);
        } else {
            q80_bp_launch(q80_bp_screen_tc_kernel<NB, 2>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, hdr, d_tile_hi4, d_row_buf);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_refine_tc_kernel<NB, 2>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf);
        }
    } else {
        if (ncols <= 4) {
            q80_bp_launch(q80_bp_screen_dp4a_kernel<NB, 1>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, hdr, d_tile_hi4, d_row_buf);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_refine_dp4a_kernel<NB, 1>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf);
        } else if (ncols <= 8) {
            q80_bp_launch(q80_bp_screen_dp4a_kernel<NB, 2>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, hdr, d_tile_hi4, d_row_buf);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_refine_dp4a_kernel<NB, 2>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf);
        } else {
            q80_bp_launch(q80_bp_screen_dp4a_kernel<NB, 4>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, hdr, d_tile_hi4, d_row_buf);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_refine_dp4a_kernel<NB, 4>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf);
        }
    }

    // 3. Stage 2: Row-exact 0-ULP virtual-warp exact argmax + direct output write.
    const unsigned grid_s2_x = static_cast<unsigned>(std::max(1, std::min(64, (n_tiles + 3) / 4)));
    const dim3 grid_s2(grid_s2_x, static_cast<unsigned>(ncols));
    q80_bp_launch(q80_bp_exact_argmax_kernel<NB, USE_RAW_Q80>, grid_s2, dim3(128), s,
                  hi_base, lo_base, raw_q80, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf,
                  out_ids, out_logits, out_nonfinite, nonfinite_stride);
}

bool wide_full_mmvq_on() {
    static const bool on = []() -> bool {
        const char* v = std::getenv("STRATA_Q80_BP_WIDE_FULL");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

template <int NB>
void dispatch_mmvq_nb(const uint8_t* hi_base, const uint8_t* lo_base,
                      const Q81Block* x, float* y, int n_out, int ncols, cudaStream_t s) {
    const int n_tiles = (n_out + 15) >> 4;
    const int grid = full_mmvq_grid_for(n_tiles);
    const int chunk_cap = wide_full_mmvq_on() ? kQ80BpMaxCols : kFullChunkCols;
    for (int col0 = 0; col0 < ncols; col0 += chunk_cap) {
        const int nc = (std::min)(chunk_cap, ncols - col0);
        if (nc == 1) {
            q80_bp_mmvq_full_kernel<NB, 1, true><<<unsigned(grid), WPB_FULL * WARP, 0, s>>>(
                hi_base, lo_base, x, y, n_out, col0, 1);
        } else if (nc == 2) {
            q80_bp_mmvq_full_kernel<NB, 2, true><<<unsigned(grid), WPB_FULL * WARP, 0, s>>>(
                hi_base, lo_base, x, y, n_out, col0, 2);
        } else if (nc == 3) {
            q80_bp_mmvq_full_kernel<NB, 3, true><<<unsigned(grid), WPB_FULL * WARP, 0, s>>>(
                hi_base, lo_base, x, y, n_out, col0, 3);
        } else if (nc == 4) {
            q80_bp_mmvq_full_kernel<NB, 4, true><<<unsigned(grid), WPB_FULL * WARP, 0, s>>>(
                hi_base, lo_base, x, y, n_out, col0, 4);
        } else if (nc <= 8) {
            q80_bp_mmvq_full_kernel<NB, 8, false><<<unsigned(grid), WPB_FULL * WARP, 0, s>>>(
                hi_base, lo_base, x, y, n_out, col0, nc);
        } else {
            q80_bp_mmvq_full_kernel<NB, 16, false><<<unsigned(grid), WPB_FULL * WARP, 0, s>>>(
                hi_base, lo_base, x, y, n_out, col0, nc);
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

struct BpThreadNonfinite {
    uint32_t* out = nullptr;
    int stride = 0;
};

BpThreadNonfinite& bp_thread_nonfinite() noexcept {
    static thread_local BpThreadNonfinite state{};
    return state;
}

}  // namespace

void q80_bp_set_thread_nonfinite(uint32_t* out_nonfinite, int nonfinite_stride) noexcept {
    auto& st = bp_thread_nonfinite();
    st.out = out_nonfinite;
    st.stride = nonfinite_stride;
}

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
    const std::size_t n_tiles = (std::size_t(n_out) + 15u) >> 4;
    const std::size_t tile_hi_bytes = align256(std::size_t(mc) * n_tiles * sizeof(float));
    const std::size_t row_buf_bytes = align256(std::size_t(mc) * std::size_t(n_out) * sizeof(uint16_t));
    return kHdrPaddedBytes + 2u * tile_hi_bytes + row_buf_bytes;
}

void q80_bp_pack_split(const void* q80_src, void* hi_plane, void* lo_plane,
                       int n_in, int n_out, void* stream) {
    validate_args(n_in, n_out, 1, "q80_bp_pack_split");
    if (!q80_src || !hi_plane || !lo_plane) throw std::invalid_argument("q80_bp_pack_split: null pointer");
    const auto s = static_cast<cudaStream_t>(stream);
    const int n_tiles = (n_out + 15) >> 4;
    const unsigned grid = static_cast<unsigned>((n_tiles + 7) / 8);
    float2* d_rho = nullptr;
    uint16_t* d_rho4_sb = nullptr;
    rho_cache().acquire(hi_plane, n_in, n_out, d_rho, d_rho4_sb);
    if (n_in == 2048) {
        q80_bp_pack_chunk_kernel<64, true><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), static_cast<uint8_t*>(lo_plane),
            d_rho, d_rho4_sb, n_out, 0, n_tiles);
    } else {
        q80_bp_pack_chunk_kernel<80, true><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), static_cast<uint8_t*>(lo_plane),
            d_rho, d_rho4_sb, n_out, 0, n_tiles);
    }
    check_cuda("q80_bp_pack_split");
}

void q80_bp_pack_hi(const void* q80_src, void* hi_plane,
                    int n_in, int n_out, void* stream) {
    validate_args(n_in, n_out, 1, "q80_bp_pack_hi");
    if (!q80_src || !hi_plane) throw std::invalid_argument("q80_bp_pack_hi: null pointer");
    const auto s = static_cast<cudaStream_t>(stream);
    const int n_tiles = (n_out + 15) >> 4;
    const unsigned grid = static_cast<unsigned>((n_tiles + 7) / 8);
    float2* d_rho = nullptr;
    uint16_t* d_rho4_sb = nullptr;
    rho_cache().acquire(hi_plane, n_in, n_out, d_rho, d_rho4_sb);
    if (n_in == 2048) {
        q80_bp_pack_chunk_kernel<64, false><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), nullptr,
            d_rho, d_rho4_sb, n_out, 0, n_tiles);
    } else {
        q80_bp_pack_chunk_kernel<80, false><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), nullptr,
            d_rho, d_rho4_sb, n_out, 0, n_tiles);
    }
    check_cuda("q80_bp_pack_hi");
}

void q80_bp_pack_inplace(void* q80_weights, int n_in, int n_out, void* stream) {
    validate_args(n_in, n_out, 1, "q80_bp_pack_inplace");
    if (!q80_weights) throw std::invalid_argument("q80_bp_pack_inplace: null pointer");
    const auto s = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(q80_weights);
    if (n_in == 2048) {
        pack_inplace_nb<64>(base, n_out, s);
    } else {
        pack_inplace_nb<80>(base, n_out, s);
    }
}

void q80_bp_unpack_inplace(void* bp_weights, int n_in, int n_out, void* stream) {
    validate_args(n_in, n_out, 1, "q80_bp_unpack_inplace");
    if (!bp_weights) throw std::invalid_argument("q80_bp_unpack_inplace: null pointer");
    const auto s = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(bp_weights);
    if (n_in == 2048) {
        unpack_inplace_nb<64>(base, n_out, s);
    } else {
        unpack_inplace_nb<80>(base, n_out, s);
    }
}

void q80_bp_argmax_split(const void* hi_plane, const void* lo_plane, const void* x_q8_1,
                         int n_in, int n_out, int ncols, void* scratch,
                         int32_t* out_ids, float* out_logits, void* stream,
                         uint32_t* out_nonfinite, int nonfinite_stride) {
    validate_args(n_in, n_out, ncols, "q80_bp_argmax_split");
    if (!hi_plane || !lo_plane || !x_q8_1 || !scratch || !out_ids) {
        throw std::invalid_argument("q80_bp_argmax_split: null pointer");
    }
    if (out_nonfinite == nullptr) {
        const auto& st = bp_thread_nonfinite();
        if (st.out != nullptr) {
            out_nonfinite = st.out;
            nonfinite_stride = st.stride;
        }
    }
    const auto s = static_cast<cudaStream_t>(stream);
    if (n_in == 2048) {
        dispatch_argmax_nb<64, false>(static_cast<const uint8_t*>(hi_plane),
                                      static_cast<const uint8_t*>(lo_plane),
                                      nullptr, static_cast<const Q81Block*>(x_q8_1),
                                      n_out, ncols, scratch, out_ids, out_logits, s,
                                      out_nonfinite, nonfinite_stride);
    } else {
        dispatch_argmax_nb<80, false>(static_cast<const uint8_t*>(hi_plane),
                                      static_cast<const uint8_t*>(lo_plane),
                                      nullptr, static_cast<const Q81Block*>(x_q8_1),
                                      n_out, ncols, scratch, out_ids, out_logits, s,
                                      out_nonfinite, nonfinite_stride);
    }
    check_cuda("q80_bp_argmax_split");
}

void q80_bp_argmax_inplace(const void* bp_weights, const void* x_q8_1,
                           int n_in, int n_out, int ncols, void* scratch,
                           int32_t* out_ids, float* out_logits, void* stream,
                           uint32_t* out_nonfinite, int nonfinite_stride) {
    validate_args(n_in, n_out, ncols, "q80_bp_argmax_inplace");
    if (!bp_weights || !x_q8_1 || !scratch || !out_ids) {
        throw std::invalid_argument("q80_bp_argmax_inplace: null pointer");
    }
    if (out_nonfinite == nullptr) {
        const auto& st = bp_thread_nonfinite();
        if (st.out != nullptr) {
            out_nonfinite = st.out;
            nonfinite_stride = st.stride;
        }
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t nb = std::size_t(n_in / 32);
    const auto* base = static_cast<const uint8_t*>(bp_weights);
    const auto* lo_base = base + std::size_t(n_out) * nb * 26u;
    if (n_in == 2048) {
        dispatch_argmax_nb<64, false>(base, lo_base, nullptr,
                                      static_cast<const Q81Block*>(x_q8_1),
                                      n_out, ncols, scratch, out_ids, out_logits, s,
                                      out_nonfinite, nonfinite_stride);
    } else {
        dispatch_argmax_nb<80, false>(base, lo_base, nullptr,
                                      static_cast<const Q81Block*>(x_q8_1),
                                      n_out, ncols, scratch, out_ids, out_logits, s,
                                      out_nonfinite, nonfinite_stride);
    }
    check_cuda("q80_bp_argmax_inplace");
}

void q80_bp_argmax_with_q80(const void* hi_plane, const void* raw_q80, const void* x_q8_1,
                            int n_in, int n_out, int ncols, void* scratch,
                            int32_t* out_ids, float* out_logits, void* stream,
                            uint32_t* out_nonfinite, int nonfinite_stride) {
    validate_args(n_in, n_out, ncols, "q80_bp_argmax_with_q80");
    if (!hi_plane || !raw_q80 || !x_q8_1 || !scratch || !out_ids) {
        throw std::invalid_argument("q80_bp_argmax_with_q80: null pointer");
    }
    if (out_nonfinite == nullptr) {
        const auto& st = bp_thread_nonfinite();
        if (st.out != nullptr) {
            out_nonfinite = st.out;
            nonfinite_stride = st.stride;
        }
    }
    const auto s = static_cast<cudaStream_t>(stream);
    if (n_in == 2048) {
        dispatch_argmax_nb<64, true>(static_cast<const uint8_t*>(hi_plane), nullptr,
                                     static_cast<const Q80Block*>(raw_q80),
                                     static_cast<const Q81Block*>(x_q8_1),
                                     n_out, ncols, scratch, out_ids, out_logits, s,
                                     out_nonfinite, nonfinite_stride);
    } else {
        dispatch_argmax_nb<80, true>(static_cast<const uint8_t*>(hi_plane), nullptr,
                                     static_cast<const Q80Block*>(raw_q80),
                                     static_cast<const Q81Block*>(x_q8_1),
                                     n_out, ncols, scratch, out_ids, out_logits, s,
                                     out_nonfinite, nonfinite_stride);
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
    if (n_in == 2048) {
        dispatch_mmvq_nb<64>(static_cast<const uint8_t*>(hi_plane),
                             static_cast<const uint8_t*>(lo_plane),
                             static_cast<const Q81Block*>(x_q8_1), y, n_out, ncols, s);
    } else {
        dispatch_mmvq_nb<80>(static_cast<const uint8_t*>(hi_plane),
                             static_cast<const uint8_t*>(lo_plane),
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
    const auto* lo_base = base + std::size_t(n_out) * nb * 26u;
    if (n_in == 2048) {
        dispatch_mmvq_nb<64>(base, lo_base, static_cast<const Q81Block*>(x_q8_1), y, n_out, ncols, s);
    } else {
        dispatch_mmvq_nb<80>(base, lo_base, static_cast<const Q81Block*>(x_q8_1), y, n_out, ncols, s);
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

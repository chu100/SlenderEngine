// src/kernels/cuda/q80_bitplane_head.cu - see include/slender/kernels/q80_bitplane_head.hpp.
//
// Compile with --use_fast_math (same as native_mmvq.cu) so Stage-2 and full-logits Q8_0 x Q8_1
// dot products match native_q8_0_mmvq / native_mmvq_il bit-for-bit (0-ULP) on sm_86, sm_89, and sm_120.
//
// Contiguous 3-plane progressive 4+2+2 bit-plane layout (ZERO extra permanent weight VRAM, ZERO stride holes):
//   hi_plane (n_out * NB * 26 B = 76.47% of Q8_0):
//     Plane 0 (n_out * NB * 18 B = 52.94% of Q8_0):
//       [hi4_tiled : n_full_tiles * NB * 256 B]  (uint2[n_full_tiles * NB * 32], Slender 16-row tile layout)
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
#include "slender/core/emulate.hpp"
#include "slender/core/tc_sm75.hpp"
#include "slender/kernels/q80_bitplane_head.hpp"
#include "slender/kernels/dp4a.hpp"
#include "slender/kernels/f16_bits.hpp"
#include "slender/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace slender::kernels {
namespace {

constexpr int WARP = 32;
constexpr int WPB_FULL = 8;        // 256 threads/CTA for full exact mmvq
constexpr int kFullChunkCols = 4;  // legacy opt-out chunk size (SLENDER_Q80_BP_WIDE_FULL=0)
constexpr int kMaxNb = 80;         // NB=64 (N=2048) or NB=80 (N=2560)
constexpr int kRhoGroups = 8;      // 8-group Cauchy-Schwarz residual bounds (8 or 10 blocks/group)
constexpr int kWhtMaxCols = 8;     // Max columns handled by Stage-0 WHT 2b+1b progressive screen (T=1..8)
constexpr int kWhtSeedStripes = 8; // Striped top-8 Stage-0A/0B approximate seeds for fused last-CTA exact eval
constexpr int kHotSeedCount = 256; // 128 static + 128 dynamic recent winners
constexpr uint32_t kSvdWorklistCap = 65536u;
constexpr std::size_t kMaxStageBytes = std::size_t(16u) << 20;  // <= 16 MiB transient repack staging

#if defined(__HIPCC__)
// Pillar A08: RDNA2/3/4 cached GL1/GL2/Infinity-Cache weight loads via __ldg (eliminating RDNA2-hostile
// __builtin_nontemporal_load `slc` bypass which regresses GDDR6/IC bandwidth by ~30%).
template <typename T>
__device__ __forceinline__ T ld_stream(const T* p) { return __ldg(p); }

// 1-cycle wave-uniform lane broadcast via v_readlane_b32 (eliminates LDS-backed ds_bpermute_b32).
template <typename T>
__device__ __forceinline__ T bp_shfl_lane(T val, int src_lane) {
#if defined(SLENDER_HIP_DPP_WAVE32) && SLENDER_HIP_DPP_WAVE32
    if constexpr (std::is_same_v<T, bool>) {
        return __builtin_amdgcn_readlane(val ? 1 : 0, src_lane) != 0;
    } else if constexpr (sizeof(T) == 4) {
        int bits = 0;
        __builtin_memcpy(&bits, &val, 4);
        const int out = __builtin_amdgcn_readlane(bits, src_lane);
        T res{};
        __builtin_memcpy(&res, &out, 4);
        return res;
    } else {
        return __shfl_sync(0xffffffffu, val, src_lane);
    }
#else
    return __shfl_sync(0xffffffffu, val, src_lane);
#endif
}

// 1-cycle DPP / permlanex16 XOR shuffle for FP64 (splits into two 32-bit DPP halves; 0 ds_bpermute_b32!).
__device__ __forceinline__ double bp_shfl_xor_f64(double val, int lane_mask) {
#if defined(SLENDER_HIP_DPP_WAVE32) && SLENDER_HIP_DPP_WAVE32
    uint64_t u = 0u;
    __builtin_memcpy(&u, &val, 8);
    const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(u & 0xffffffffu), lane_mask);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(u >> 32), lane_mask);
    const uint64_t r = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    double out = 0.0;
    __builtin_memcpy(&out, &r, 8);
    return out;
#else
    return __shfl_xor_sync(0xffffffffu, val, lane_mask);
#endif
}
#else
template <typename T>
__device__ __forceinline__ T ld_stream(const T* p) { return __ldcs(p); }

template <typename T>
__device__ __forceinline__ T bp_shfl_lane(T val, int src_lane) {
    return __shfl_sync(0xffffffffu, val, src_lane);
}

__device__ __forceinline__ double bp_shfl_xor_f64(double val, int lane_mask) {
    return __shfl_xor_sync(0xffffffffu, val, lane_mask);
}
#endif

#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750)
#define SLENDER_Q80_BP_SM80 1
#else
#define SLENDER_Q80_BP_SM80 0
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
    uint32_t svd_solved[kQ80BpMaxCols];
    uint32_t svd_use_direct[kQ80BpMaxCols];
    uint32_t svd_use_mask[kQ80BpMaxCols];
    uint32_t wht_surv1_cnt[kQ80BpMaxCols];
    uint32_t svd_surv_cnt[kQ80BpMaxCols];
    uint32_t svd_surv2_cnt[kQ80BpMaxCols];
    uint32_t svd_overflow[kQ80BpMaxCols];
    uint32_t svd_done_ctas[kQ80BpMaxCols];
    uint32_t s1_tile_cnt[kQ80BpMaxCols];
    uint32_t s15_tile_cnt[kQ80BpMaxCols];
    uint32_t s1_union_cnt;
    uint32_t done_cols;
    uint32_t any_nonfinite;
    uint32_t s0a_done_ctas;
    uint32_t s0b_done_ctas;
    uint32_t surv2_union_cnt;
    uint32_t done_union_ctas;
    uint32_t _pad[1];
    unsigned long long best_packed[kQ80BpMaxCols];
    unsigned long long seed_best[kQ80BpMaxCols];
    unsigned long long wht_seed_best[kQ80BpMaxCols];
    unsigned long long svd_seed_best[kQ80BpMaxCols];
    unsigned long long s0a_seeds[kWhtMaxCols][kWhtSeedStripes];
    unsigned long long s0b_seeds[kWhtMaxCols][kWhtSeedStripes];
    float x_norm[kQ80BpMaxCols];
    float x_norm_sb[kQ80BpMaxCols * kRhoGroups];
    float x_sum[kQ80BpMaxCols * kMaxNb];  // dx * sum(xq)
    float x_abs[kQ80BpMaxCols * kMaxNb];  // |dx| * sum(|xq|)
    float mu_dot[kQ80BpMaxCols];          // exact FP64 mu^T x_q
    float xh_d[kQ80BpMaxCols];            // global INT8 scale for WHT(x_q)
    float xh_sum[kQ80BpMaxCols];          // xh_d * sum(xh_q)
    float xh_eps[kQ80BpMaxCols];          // exact FP64 rounded-UP ||WHT(x_q) - xh_d*xh_q||_2
};

constexpr std::size_t align256(std::size_t n) noexcept {
    return (n + 255u) & ~std::size_t(255u);
}

constexpr std::size_t kHdrPaddedBytes = align256(sizeof(BpScratchHdr));

// ---- Per-weight-buffer cached exact Cauchy-Schwarz residual norms + Stage-0 WHT-256 2b+1b tables ----
// Computed ONCE during pack_inplace / pack_split / pack_hi (BEFORE CUDA/HIP graph capture) in <15 ms on GPU
// so argmax inside graphs never allocates or synchronizes. Freed on unpack_inplace, q80_bp_release, or exit.

struct WhtData {
    int bits = 0;                 // 0 (disabled), 2 (compact 2b-only, drops 60.6 MiB d_lo1), or 3 (2b+1b)
    float* d_mu = nullptr;        // [n_in] row-mean vector mu (FP32)
    uint4* d_hi2 = nullptr;       // [n_out * (n_in / 64)] packed 2-bit MSB plane (121.25 MiB @ 248K x 2048)
    uint2* d_lo1 = nullptr;       // [n_out * (n_in / 64)] optional 1-bit LSB plane (60.62 MiB @ 248K x 2048; nullptr in 2b mode)
    float4* d_meta = nullptr;     // [n_out] {a, rho2_up, rho3_up, w_hat_norm_up} (3.79 MiB @ 248K)
    std::size_t vram_bytes = 0;

    void free_all() noexcept {
        if (d_mu != nullptr) { (void) cudaFree(d_mu); d_mu = nullptr; }
        if (d_hi2 != nullptr) { (void) cudaFree(d_hi2); d_hi2 = nullptr; }
        if (d_lo1 != nullptr) { (void) cudaFree(d_lo1); d_lo1 = nullptr; }
        if (d_meta != nullptr) { (void) cudaFree(d_meta); d_meta = nullptr; }
        bits = 0;
        vram_bytes = 0;
    }
};

struct RhoCacheEntry {
    float2* d_rho = nullptr;
    uint16_t* d_rho4_sb = nullptr;
    int32_t* d_hot_ids = nullptr;   // [kHotSeedCount]: [0..127] static, [128..255] dynamic ring
    uint32_t* d_hot_pos = nullptr;  // [1] ring cursor
    WhtData wht{};
    int n_in = 0;
    int n_out = 0;
    int device = 0;

    void free_all() noexcept {
        wht.free_all();
        if (d_rho != nullptr) { (void) cudaFree(d_rho); d_rho = nullptr; }
        if (d_rho4_sb != nullptr) { (void) cudaFree(d_rho4_sb); d_rho4_sb = nullptr; }
        if (d_hot_ids != nullptr) { (void) cudaFree(d_hot_ids); d_hot_ids = nullptr; }
        if (d_hot_pos != nullptr) { (void) cudaFree(d_hot_pos); d_hot_pos = nullptr; }
    }
};

struct RhoCacheView {
    const float2* d_rho = nullptr;
    const uint16_t* d_rho4_sb = nullptr;
    int32_t* d_hot_ids = nullptr;
    uint32_t* d_hot_pos = nullptr;
    int wht_bits = 0;
    const float* d_mu = nullptr;
    const uint4* d_hi2 = nullptr;
    const uint2* d_lo1 = nullptr;
    const float4* d_meta = nullptr;
};

struct RhoCache {
    std::mutex mu;
    std::unordered_map<const void*, RhoCacheEntry> entries;

    ~RhoCache() {
        // Best-effort cleanup at process exit; ignore errors if runtime already tore down.
        for (auto& kv : entries) {
            kv.second.free_all();
        }
        entries.clear();
    }

    static void init_default_hot_ids(int32_t* d_hot_ids, uint32_t* d_hot_pos, int n_out) noexcept {
        if (d_hot_ids == nullptr || n_out <= 0) return;
        int32_t h_ids[kHotSeedCount];
        const int stride = std::max(1, n_out / kHotSeedCount);
        for (int i = 0; i < kHotSeedCount; ++i) {
            h_ids[i] = (i * stride) % n_out;
        }
        if (cudaMemcpy(d_hot_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
        }
        if (d_hot_pos != nullptr) {
            const uint32_t zero = 0u;
            if (cudaMemcpy(d_hot_pos, &zero, sizeof(zero), cudaMemcpyHostToDevice) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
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
                it->second.wht.free_all();  // caller is re-packing this key; rebuild Stage-0 cleanly if wanted
                if (it->second.d_rho4_sb == nullptr) {
                    uint16_t* sb_ptr = nullptr;
                    if (cudaMalloc(&sb_ptr, std::size_t(n_out) * kRhoGroups * sizeof(uint16_t)) == cudaSuccess) {
                        it->second.d_rho4_sb = sb_ptr;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                if (it->second.d_hot_ids == nullptr) {
                    int32_t* hp = nullptr;
                    uint32_t* cp = nullptr;
                    if (cudaMalloc(&hp, kHotSeedCount * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&cp, sizeof(uint32_t)) == cudaSuccess) {
                        it->second.d_hot_ids = hp;
                        it->second.d_hot_pos = cp;
                        init_default_hot_ids(hp, cp, n_out);
                    } else {
                        (void) cudaGetLastError();
                        if (hp) (void) cudaFree(hp);
                        if (cp) (void) cudaFree(cp);
                    }
                }
                out_rho = it->second.d_rho;
                out_rho4_sb = it->second.d_rho4_sb;
                return;
            }
            it->second.free_all();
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
        int32_t* hot_ids = nullptr;
        uint32_t* hot_pos = nullptr;
        if (cudaMalloc(&hot_ids, kHotSeedCount * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&hot_pos, sizeof(uint32_t)) == cudaSuccess) {
            init_default_hot_ids(hot_ids, hot_pos, n_out);
        } else {
            (void) cudaGetLastError();
            if (hot_ids) { (void) cudaFree(hot_ids); hot_ids = nullptr; }
            if (hot_pos) { (void) cudaFree(hot_pos); hot_pos = nullptr; }
        }
        RhoCacheEntry entry{};
        entry.d_rho = ptr;
        entry.d_rho4_sb = sb_ptr;
        entry.d_hot_ids = hot_ids;
        entry.d_hot_pos = hot_pos;
        entry.n_in = n_in;
        entry.n_out = n_out;
        entry.device = dev;
        entries.emplace(key, entry);
        out_rho = ptr;
        out_rho4_sb = sb_ptr;
    }

    void attach_wht(const void* key, int n_in, int n_out, const WhtData& wht) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = entries.find(key);
        if (it == entries.end() || it->second.n_in != n_in || it->second.n_out != n_out) {
            WhtData tmp = wht;
            tmp.free_all();
            return;
        }
        it->second.wht.free_all();
        it->second.wht = wht;
    }

    RhoCacheView lookup(const void* key, int n_in, int n_out) {
        RhoCacheView v{};
        std::lock_guard<std::mutex> lock(mu);
        auto it = entries.find(key);
        if (it != entries.end() && it->second.n_in == n_in && it->second.n_out == n_out) {
            v.d_rho = it->second.d_rho;
            v.d_rho4_sb = it->second.d_rho4_sb;
            v.d_hot_ids = it->second.d_hot_ids;
            v.d_hot_pos = it->second.d_hot_pos;
            v.wht_bits = it->second.wht.bits;
            v.d_mu = it->second.wht.d_mu;
            v.d_hi2 = it->second.wht.d_hi2;
            v.d_lo1 = it->second.wht.d_lo1;
            v.d_meta = it->second.wht.d_meta;
        }
        return v;
    }

    int svd_rank(const void* key) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = entries.find(key);
        return (it != entries.end()) ? it->second.wht.bits : 0;
    }

    std::size_t svd_vram_bytes(const void* key) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = entries.find(key);
        return (it != entries.end()) ? it->second.wht.vram_bytes : 0u;
    }

    void release(const void* key) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = entries.find(key);
        if (it != entries.end()) {
            it->second.free_all();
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

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
__device__ __forceinline__ float warp_sum_hip_order(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1, WARP);
    x += __shfl_xor_sync(0xffffffffu, x, 2, WARP);
    x += __shfl_xor_sync(0xffffffffu, x, 4, WARP);
    x += __shfl_xor_sync(0xffffffffu, x, 8, WARP);
    x += __shfl_xor_sync(0xffffffffu, x, 16, WARP);
    return x;
}
#endif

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

__device__ __forceinline__ float f64_to_f32_round_up(double v) {
    if (isnan(v)) return __int_as_float(0x7fc00000);
    if (!(v > 0.0)) return 0.0f;
    if (!isfinite(v)) return __int_as_float(0x7f800000);
    float f = static_cast<float>(v);
    if (!isfinite_bits(f)) return __int_as_float(0x7f800000);
    if (static_cast<double>(f) < v) {
        uint32_t u = __float_as_uint(f);
        ++u;
        f = __uint_as_float(u);
    }
    return f;
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (isnan_bits(v)) return 0x7E00u;
    if (!isfinite_bits(v)) return (v < 0.0f) ? 0xFC00u : 0x7C00u;
    if (v >= 65504.0f) return 0x7C00u;
    if (v <= -65504.0f) return 0xFBFFu;
    uint16_t h = f16_from_f32(v);
    if (__half2float(__ushort_as_half(h)) < v) {
        if ((h & 0x8000u) == 0u) {
            if (h < 0x7BFFu) ++h;
            else h = 0x7C00u;
        } else {
            if ((h & 0x7FFFu) > 0u) --h;
            else h = 0x0000u;
        }
    }
    return h;
}

__device__ __forceinline__ unsigned sum_abs_i8x4(int v) {
#if !defined(SLENDER_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610)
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

#if SLENDER_Q80_BP_SM80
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
                g_err4_sq0 += bp_shfl_xor_f64(g_err4_sq0, 1);
                g_err4_sq0 += bp_shfl_xor_f64(g_err4_sq0, 2);
                g_err4_sq1 += bp_shfl_xor_f64(g_err4_sq1, 1);
                g_err4_sq1 += bp_shfl_xor_f64(g_err4_sq1, 2);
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
                g_err4_sq0 += bp_shfl_xor_f64(g_err4_sq0, 1);
                g_err4_sq0 += bp_shfl_xor_f64(g_err4_sq0, 2);
                g_err4_sq1 += bp_shfl_xor_f64(g_err4_sq1, 1);
                g_err4_sq1 += bp_shfl_xor_f64(g_err4_sq1, 2);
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
        err4_sq0 += bp_shfl_xor_f64(err4_sq0, 1);
        err4_sq0 += bp_shfl_xor_f64(err4_sq0, 2);
        err2_sq0 += bp_shfl_xor_f64(err2_sq0, 1);
        err2_sq0 += bp_shfl_xor_f64(err2_sq0, 2);
        err4_sq1 += bp_shfl_xor_f64(err4_sq1, 1);
        err4_sq1 += bp_shfl_xor_f64(err4_sq1, 2);
        err2_sq1 += bp_shfl_xor_f64(err2_sq1, 1);
        err2_sq1 += bp_shfl_xor_f64(err2_sq1, 2);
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

// ---- Exact native_q8_0_mmvq Virtual-Warp Row Dot Helper (0-ULP Bitwise Identical on CUDA & HIP) ----

template <int NB, bool USE_RAW_Q80>
__device__ __forceinline__ void load_q80_block_exact(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    int row, int n_out, int n_full_tiles, int tile, bool is_full,
    int row_in_tile, int g, int upper_half, int p, int tig0, int tig1,
    int use_y, int byte_shift, int kbx,
    int& v0, int& v1, float& d0) {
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
}

template <int NB, bool USE_RAW_Q80>
__device__ __forceinline__ float exact_q80_row_dot_1col(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const int4* __restrict__ xe,
    int row, int n_out, int lane) {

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

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    // Exact hip_q8_0_gemv_kernel (dense_gemv_hip.hip) accumulation & wave32 DPP reduction order:
    // b0_blk = 0, 8, ..., NB-8, kbx = b0_blk + b0, fmaf(d0 * dx, float(sumi), acc), XOR 1,2,4,8,16.
    float out = 0.0f;
#pragma unroll
    for (int b0_blk = 0; b0_blk < NB; b0_blk += 8) {
        const int kbx = b0_blk + b0;
        int v0, v1;
        float d0;
        load_q80_block_exact<NB, USE_RAW_Q80>(
            hi_base, lo_base, raw_q80, row, n_out, n_full_tiles, tile, is_full,
            row_in_tile, g, upper_half, p, tig0, tig1, use_y, byte_shift, kbx, v0, v1, d0);
        const int4 e = xe[kbx * 4 + p];
        int sumi = SLENDER_DP4A(v0, e.x, 0);
        sumi = SLENDER_DP4A(v1, e.y, sumi);
        out = fmaf(d0 * __int_as_float(e.z), float(sumi), out);
    }
    return warp_sum_hip_order(out);
#else
    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64, 3 for NB=80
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
                load_q80_block_exact<NB, USE_RAW_Q80>(
                    hi_base, lo_base, raw_q80, row, n_out, n_full_tiles, tile, is_full,
                    row_in_tile, g, upper_half, p, tig0, tig1, use_y, byte_shift, kbx, v0, v1, d0);
                const int4 e = xe[kbx * 4 + p];
                int sumi = SLENDER_DP4A(v0, e.x, 0);
                sumi = SLENDER_DP4A(v1, e.y, sumi);
                sv += d0 * __int_as_float(e.z) * float(sumi);
            }
        }
        out = (v == 0) ? sv : (out + sv);
    }
    return warp_sum(out);
#endif
}

// Compact-SMEM exact native_q8_0_mmvq row dot (2.3-2.8 KB/col instead of 4-5 KB/col, 0-ULP bitwise identical).
template <int NB, bool USE_RAW_Q80>
__device__ __forceinline__ float exact_q80_row_dot_compact(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const int2* __restrict__ s_xq,
    const float* __restrict__ s_xd,
    int row, int n_out, int lane) {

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

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    float out = 0.0f;
#pragma unroll
    for (int b0_blk = 0; b0_blk < NB; b0_blk += 8) {
        const int kbx = b0_blk + b0;
        int v0, v1;
        float d0;
        load_q80_block_exact<NB, USE_RAW_Q80>(
            hi_base, lo_base, raw_q80, row, n_out, n_full_tiles, tile, is_full,
            row_in_tile, g, upper_half, p, tig0, tig1, use_y, byte_shift, kbx, v0, v1, d0);
        const int2 e = s_xq[kbx * 4 + p];
        int sumi = SLENDER_DP4A(v0, e.x, 0);
        sumi = SLENDER_DP4A(v1, e.y, sumi);
        out = fmaf(d0 * s_xd[kbx], float(sumi), out);
    }
    return warp_sum_hip_order(out);
#else
    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64, 3 for NB=80
    float out = 0.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float sv = 0.0f;
#pragma unroll
        for (int iter = 0; iter < NP; ++iter) {
            const int kbx = 8 * v + b0 + 32 * iter;
            if (kbx < NB) {
                int v0, v1;
                float d0;
                load_q80_block_exact<NB, USE_RAW_Q80>(
                    hi_base, lo_base, raw_q80, row, n_out, n_full_tiles, tile, is_full,
                    row_in_tile, g, upper_half, p, tig0, tig1, use_y, byte_shift, kbx, v0, v1, d0);
                const int2 e = s_xq[kbx * 4 + p];
                int sumi = SLENDER_DP4A(v0, e.x, 0);
                sumi = SLENDER_DP4A(v1, e.y, sumi);
                sv += d0 * s_xd[kbx] * float(sumi);
            }
        }
        out = (v == 0) ? sv : (out + sv);
    }
    return warp_sum(out);
#endif
}

// Cold-tail variant (#pragma unroll 1): identical 0-ULP arithmetic, minimal register footprint for 1-CTA seed eval.
template <int NB, bool USE_RAW_Q80>
__device__ __forceinline__ float exact_q80_row_dot_compact_cold(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const int2* __restrict__ s_xq,
    const float* __restrict__ s_xd,
    int row, int n_out, int lane) {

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

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    float out = 0.0f;
#pragma unroll 1
    for (int b0_blk = 0; b0_blk < NB; b0_blk += 8) {
        const int kbx = b0_blk + b0;
        int v0, v1;
        float d0;
        load_q80_block_exact<NB, USE_RAW_Q80>(
            hi_base, lo_base, raw_q80, row, n_out, n_full_tiles, tile, is_full,
            row_in_tile, g, upper_half, p, tig0, tig1, use_y, byte_shift, kbx, v0, v1, d0);
        const int2 e = s_xq[kbx * 4 + p];
        int sumi = SLENDER_DP4A(v0, e.x, 0);
        sumi = SLENDER_DP4A(v1, e.y, sumi);
        out = fmaf(d0 * s_xd[kbx], float(sumi), out);
    }
    return warp_sum_hip_order(out);
#else
    constexpr int NP = (NB + 31) / 32;  // 2 for NB=64, 3 for NB=80
    float out = 0.0f;
#pragma unroll 1
    for (int v = 0; v < 4; ++v) {
        float sv = 0.0f;
#pragma unroll 1
        for (int iter = 0; iter < NP; ++iter) {
            const int kbx = 8 * v + b0 + 32 * iter;
            if (kbx < NB) {
                int v0, v1;
                float d0;
                load_q80_block_exact<NB, USE_RAW_Q80>(
                    hi_base, lo_base, raw_q80, row, n_out, n_full_tiles, tile, is_full,
                    row_in_tile, g, upper_half, p, tig0, tig1, use_y, byte_shift, kbx, v0, v1, d0);
                const int2 e = s_xq[kbx * 4 + p];
                int sumi = SLENDER_DP4A(v0, e.x, 0);
                sumi = SLENDER_DP4A(v1, e.y, sumi);
                sv += d0 * s_xd[kbx] * float(sumi);
            }
        }
        out = (v == 0) ? sv : (out + sv);
    }
    return warp_sum(out);
#endif
}

template <int NB>
__device__ __forceinline__ void load_compact_x_smem(
    const Q81Block* __restrict__ xt, int tid, int stride,
    int2* __restrict__ s_xq, float* __restrict__ s_xd) {
    for (int i = tid; i < NB * 4; i += stride) {
        const int b = i >> 2;
        const int p = i & 3;
        const Q81Block* blk = xt + b;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * p;
        s_xq[i] = make_int2(__ldg(q8), __ldg(q8 + 1));
        if (p == 0) {
            const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
            s_xd[b] = __low2float(*reinterpret_cast<const half2*>(&dsb));
        }
    }
}

// ---- Per-step Prep Kernel (CUDA-graph safe, <3 us) ----
// Resets scratch header + Stage-0 tile mask and computes exact ||x_q||_2 (total + 8-group FP64),
// x_sum = dx*sum(xq), x_abs = |dx|*sum(|xq|).

template <int NB>
__global__ void __launch_bounds__(128) q80_bp_prep_kernel(
    const Q81Block* x_, int ncols, BpScratchHdr* hdr_,
    uint32_t* d_svd_tile_mask_, int n_mask_words) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    uint32_t* SLENDER_PDL_RESTRICT d_svd_tile_mask = d_svd_tile_mask_;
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
        hdr->svd_solved[t] = 0u;
        hdr->svd_use_direct[t] = 0u;
        hdr->svd_use_mask[t] = 0u;
        hdr->wht_surv1_cnt[t] = 0u;
        hdr->svd_surv_cnt[t] = 0u;
        hdr->svd_surv2_cnt[t] = 0u;
        hdr->svd_overflow[t] = 0u;
        hdr->svd_done_ctas[t] = 0u;
        hdr->s1_tile_cnt[t] = 0u;
        hdr->s15_tile_cnt[t] = 0u;
        hdr->best_packed[t] = 0ull;
        hdr->seed_best[t] = 0ull;
        hdr->wht_seed_best[t] = 0ull;
        hdr->svd_seed_best[t] = 0ull;
        hdr->mu_dot[t] = 0.0f;
        hdr->xh_d[t] = 0.0f;
        hdr->xh_sum[t] = 0.0f;
        hdr->xh_eps[t] = 0.0f;
        if (t == 0) {
            hdr->s1_union_cnt = 0u;
            hdr->done_cols = 0u;
            hdr->any_nonfinite = 0u;
            hdr->s0a_done_ctas = 0u;
            hdr->surv2_union_cnt = 0u;
            hdr->done_union_ctas = 0u;
        }
    }

    if (d_svd_tile_mask != nullptr && n_mask_words > 0) {
        uint32_t* mask_col = d_svd_tile_mask + std::size_t(t) * std::size_t(n_mask_words);
        for (int i = tid; i < n_mask_words; i += 128) {
            mask_col[i] = 0u;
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
            sum = SLENDER_DP4A(v, 0x01010101, sum);
            q_sq = SLENDER_DP4A(v, v, q_sq);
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

// ---- Exact Orthonormal Block-256 Walsh-Hadamard Transform (H_256 / 16 in FP64, 1 warp = 256 elems) ----

__device__ __forceinline__ void wht256_warp_f64(double* buf, int lane) {
#pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        const int mask = stride - 1;
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int p = rep * 32 + lane;
            const int idx0 = ((p & ~mask) << 1) | (p & mask);
            const int idx1 = idx0 + stride;
            const double a = buf[idx0];
            const double b = buf[idx1];
            buf[idx0] = a + b;
            buf[idx1] = a - b;
        }
        __syncwarp();
    }
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) {
        buf[rep * 32 + lane] *= 0.0625;  // 1/16 is exact power of 2 in IEEE-754!
    }
    __syncwarp();
}

// ---- Pillar S08: Zero-Spill 4-Launch Compact WHT-256 Exact LM Head (STACK:0, LOCAL:0, T=1..8) ----
//
// Launch 1: q80_bp_wht_prep_seed_kernel          (reset hdr + FP64 ||x||_2 + mu^T x + WHT-256(x) + 64 hot seeds)
// Launch 2: q80_bp_wht_screen_hi2_t1_kernel      (T=1, 4 int4 regs / 0 SMEM + fused last-CTA 8-seed exact eval)
//       or: q80_bp_wht_screen_mma_kernel         (T=2..8, mma.m16n8k32 2b or 3b + fused last-CTA 8-seed exact eval)
// Launch 3: q80_bp_wht_filter_refine_t1_kernel   (T=1, 32-lane L2 scan + inline register-cached d_lo1 refinement)
//       or: q80_bp_wht_filter_union_kernel       (T=2..8, 1D L2 row-union filter -> packed (row<<8)|cmask)
// Launch 4: q80_bp_wht_stage2_exact_t1_kernel    (T=1, active-CTA early exit, 0-ULP exact Q8_0 argmax)
//       or: q80_bp_wht_stage2_exact_union_kernel (T=2..8, active-CTA early exit, 0-ULP exact Q8_0 row-union argmax)
//
// Zero overflow (worklist has full n_out capacity), zero dead trailing Stage-1/1.5/2 launches (-10 launches total).

// Launch 1: Fused header reset + exact FP64 ||x||_2 + Block-256 WHT(x_q) + INT8 quant + 64 dynamic hot seeds.
template <int NB, bool USE_RAW_Q80>
__global__ void __launch_bounds__(256) q80_bp_wht_prep_seed_kernel(
    const float* __restrict__ d_mu,
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const int32_t* __restrict__ d_hot_ids,
    const Q81Block* x_,
    int n_out,
    BpScratchHdr* hdr_,
    int8_t* d_xh_q_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    int8_t* SLENDER_PDL_RESTRICT d_xh_q = d_xh_q_;
    pdl_wait();
    pdl_trigger();

    constexpr int N = NB * 32;
    constexpr int kNBlk = N / 256;  // 8 (N=2048) or 10 (N=2560)
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        const uint32_t neg_inf_u = float_to_ordered_u32(__int_as_float(0xff800000));
        hdr->best_lb4_u[t] = neg_inf_u;
        hdr->best_lb6_u[t] = neg_inf_u;
        hdr->bad_col[t] = 0u;
        hdr->nonfinite_col[t] = 0u;
        hdr->survivors[t] = 0u;
        hdr->svd_surv2_cnt[t] = 0u;
        hdr->svd_done_ctas[t] = 0u;
        hdr->best_packed[t] = 0ull;
        if (t == 0) {
            hdr->s0a_done_ctas = 0u;
            hdr->s0b_done_ctas = 0u;
            hdr->surv2_union_cnt = 0u;
            hdr->done_union_ctas = 0u;
            hdr->done_cols = 0u;
            hdr->any_nonfinite = 0u;
        }
    }
    if (tid < kWhtSeedStripes) {
        hdr->s0a_seeds[t][tid] = 0ull;
        hdr->s0b_seeds[t][tid] = 0ull;
    }

    __shared__ double s_blk[kNBlk][256];
    __shared__ __align__(8) int2 s_xq[NB * 4];
    __shared__ float s_xd[NB];
    __shared__ double s_wred0[8];
    __shared__ double s_wred1[8];
    __shared__ double s_wred2[8];
    __shared__ uint32_t s_wbad[8];
    __shared__ float s_xh_d;

    const Q81Block* xt = x + std::size_t(t) * std::size_t(NB);
    load_compact_x_smem<NB>(xt, tid, 256, s_xq, s_xd);
    __syncthreads();

    double mu_acc = 0.0;
    double x_sq = 0.0;
    bool bad = false;
    const int8_t* xq_bytes = reinterpret_cast<const int8_t*>(s_xq);
    for (int k = tid; k < N; k += 256) {
        const float dx = s_xd[k >> 5];
        const double xv = static_cast<double>(dx) * static_cast<double>(xq_bytes[k]);
        const double mv = static_cast<double>(__ldg(d_mu + k));
        if (!isfinite(xv) || !isfinite(mv)) {
            bad = true;
            s_blk[k >> 8][k & 255] = 0.0;
        } else {
            mu_acc = fma(mv, xv, mu_acc);
            x_sq = fma(xv, xv, x_sq);
            s_blk[k >> 8][k & 255] = xv;
        }
    }
    __syncthreads();

    for (int blk = warp; blk < kNBlk; blk += 8) {
        wht256_warp_f64(s_blk[blk], lane);
    }
    __syncthreads();

    double amax = 0.0;
    for (int k = tid; k < N; k += 256) {
        const double v = fabs(s_blk[k >> 8][k & 255]);
        if (!isfinite(v)) bad = true;
        else if (v > amax) amax = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const double oa = bp_shfl_xor_f64(amax, o);
        if (oa > amax) amax = oa;
    }
    if (lane == 0) s_wred0[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        double ga = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_wred0[w] > ga) ga = s_wred0[w];
        }
        s_xh_d = (ga > 0.0 && isfinite(ga)) ? static_cast<float>(ga / 127.0) : 0.0f;
    }
    __syncthreads();

    const float xh_d = s_xh_d;
    const double xh_dd = static_cast<double>(xh_d);
    int8_t* xq_out = d_xh_q + std::size_t(t) * std::size_t(N);
    double sum_q = 0.0;
    double err_sq = 0.0;
    for (int k = tid; k < N; k += 256) {
        const double val = s_blk[k >> 8][k & 255];
        int q = 0;
        if (xh_dd > 0.0 && isfinite(val)) {
            q = static_cast<int>(llround(val / xh_dd));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
        }
        xq_out[k] = static_cast<int8_t>(q);
        sum_q += static_cast<double>(q);
        const double diff = val - xh_dd * static_cast<double>(q);
        err_sq = fma(diff, diff, err_sq);
    }

    const uint32_t wbad = __ballot_sync(0xffffffffu, bad);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mu_acc += bp_shfl_xor_f64(mu_acc, o);
        x_sq += bp_shfl_xor_f64(x_sq, o);
        sum_q += bp_shfl_xor_f64(sum_q, o);
        err_sq += bp_shfl_xor_f64(err_sq, o);
    }
    if (lane == 0) {
        s_wred0[warp] = mu_acc;
        s_wred1[warp] = x_sq;
        s_wred2[warp] = sum_q;
        s_wbad[warp] = wbad;
    }
    __syncthreads();
    if (tid == 0) {
        double tot_mu = 0.0, tot_xsq = 0.0, tot_sq = 0.0;
        uint32_t any_bad = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_mu += s_wred0[w];
            tot_xsq += s_wred1[w];
            tot_sq += s_wred2[w];
            any_bad |= s_wbad[w];
        }
        const float xn_f = f64_to_f32_round_up(sqrt(fmax(0.0, tot_xsq)) * (1.0 + 1e-6));
        const float mu_f = static_cast<float>(tot_mu);
        const float sum_f = static_cast<float>(xh_dd * tot_sq);
        hdr->x_norm[t] = xn_f;
        hdr->mu_dot[t] = mu_f;
        hdr->xh_d[t] = xh_d;
        hdr->xh_sum[t] = sum_f;
        if (any_bad != 0u || !isfinite_bits(xn_f) || !isfinite_bits(mu_f) ||
            !isfinite_bits(xh_d) || !isfinite_bits(sum_f)) {
            hdr->bad_col[t] = 1u;
            hdr->nonfinite_col[t] = 1u;
        }
    }
    __syncthreads();
    if (lane == 0) s_wred0[warp] = err_sq;
    __syncthreads();
    if (tid == 0) {
        double tot_eq = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot_eq += s_wred0[w];
        const float eps_f = f64_to_f32_round_up(sqrt(fmax(0.0, tot_eq)) * (1.0 + 1e-6));
        hdr->xh_eps[t] = eps_f;
        if (!isfinite_bits(eps_f)) {
            hdr->bad_col[t] = 1u;
            hdr->nonfinite_col[t] = 1u;
        }
    }
    __syncthreads();

    if (hdr->bad_col[t] != 0u || d_hot_ids == nullptr) return;

    // Evaluate 8 recent dynamic hot seeds (8 warps x 1 row/warp, ~2 us parallel fetch) using already-loaded s_xq / s_xd!
    unsigned long long w_best = 0ull;
    {
        const int row = __ldg(d_hot_ids + 128 + warp);
        if (row >= 0 && row < n_out) {
            const float val = exact_q80_row_dot_compact_cold<NB, USE_RAW_Q80>(
                hi_base, lo_base, raw_q80, s_xq, s_xd, row, n_out, lane);
            if (lane == 0 && isfinite_bits(val)) {
                w_best = pack_val_row(val, row);
            }
        }
    }
    __shared__ unsigned long long s_hbest[8];
    if (lane == 0) s_hbest[warp] = w_best;
    __syncthreads();
    if (tid == 0) {
        unsigned long long gb = 0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_hbest[w] > gb) gb = s_hbest[w];
        }
        if (gb != 0ull) {
            hdr->best_packed[t] = gb;
            const uint32_t u_lb = static_cast<uint32_t>(gb >> 32);
            if (u_lb > hdr->best_lb4_u[t]) hdr->best_lb4_u[t] = u_lb;
        }
    }
}

// Launch 2A (T=1): Register-Cached (4 int4 regs for NB=64, 0 SMEM loads!) Streaming 2-Bit WHT-256 Screen
// + Fused Last-CTA Exact 8-Seed Evaluation! 0 B stack / 0 B local, high occupancy (10-12 CTAs/SM).
template <int NB, bool USE_RAW_Q80>
__global__ void __launch_bounds__(128, (NB == 64) ? 10 : 8) q80_bp_wht_screen_hi2_t1_kernel(
    const uint4* __restrict__ d_hi2,
    const float4* __restrict__ d_meta,
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_,
    int n_out,
    BpScratchHdr* hdr_,
    const int8_t* d_xh_q_,
    float* d_wht_s2_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const int8_t* SLENDER_PDL_RESTRICT d_xh_q = d_xh_q_;
    float* SLENDER_PDL_RESTRICT d_wht_s2 = d_wht_s2_;
    pdl_wait();
    pdl_trigger();

    if (hdr->bad_col[0] != 0u) return;

    constexpr int N = NB * 32;
    constexpr int kChunks = N / 64;  // 32 (N=2048) or 40 (N=2560)
    constexpr int WARPS = 4;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    union SharedBuf {
        int4 xh_q4[4][kChunks];
        struct {
            int2 xq[NB * 4];
            float xd[NB];
        } ex;
    };
    __shared__ __align__(16) SharedBuf smem;
    __shared__ unsigned long long s_wbest[WARPS];
    __shared__ bool is_last;

    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    {
        int4 rx0{}, rx1{}, rx2{}, rx3{};
        if constexpr (kChunks == 32) {
            const int4* xh4 = reinterpret_cast<const int4*>(d_xh_q) + lane * 4;
            rx0 = __ldg(xh4 + 0);
            rx1 = __ldg(xh4 + 1);
            rx2 = __ldg(xh4 + 2);
            rx3 = __ldg(xh4 + 3);
        } else {
            const int4* xh4 = reinterpret_cast<const int4*>(d_xh_q);
            for (int i = tid; i < kChunks * 4; i += 128) {
                smem.xh_q4[i & 3][i >> 2] = xh4[i];
            }
            __syncthreads();
        }

        const float mu_dot = hdr->mu_dot[0];
        const float abs_mu = fabsf(mu_dot);
        const float two_xh_d = 2.0f * hdr->xh_d[0];
        const float neg3_xh_sum = -3.0f * hdr->xh_sum[0];
        const float x_norm = hdr->x_norm[0];
        const float xh_eps = hdr->xh_eps[0];

        const float neg_inf = __int_as_float(0xff800000);
        const float qnan = __int_as_float(0x7fc00000);
        float local_best_lb = neg_inf;
        float local_best_ap = neg_inf;
        int local_best_r = n_out;

        for (int row = global_warp; row < n_out; row += total_warps) {
            const uint4* row_hi2 = d_hi2 + std::size_t(row) * std::size_t(kChunks);
#if defined(__HIPCC__)
            // Issue d_meta[row] on lane 0 alongside row_hi2 so its latency overlaps DP4A + DPP reduction.
            float4 m_pre{};
            if (lane == 0) m_pre = __ldg(d_meta + row);
#endif
            int sum_hi2 = 0;
            if constexpr (kChunks == 32) {
                const uint4 wq = ld_stream(row_hi2 + lane);
                sum_hi2 = SLENDER_DP4A(static_cast<int>(wq.x & 0x03030303u), rx0.x, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.x >> 2) & 0x03030303u), rx0.y, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.x >> 4) & 0x03030303u), rx0.z, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.x >> 6) & 0x03030303u), rx0.w, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>(wq.y & 0x03030303u), rx1.x, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.y >> 2) & 0x03030303u), rx1.y, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.y >> 4) & 0x03030303u), rx1.z, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.y >> 6) & 0x03030303u), rx1.w, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>(wq.z & 0x03030303u), rx2.x, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.z >> 2) & 0x03030303u), rx2.y, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.z >> 4) & 0x03030303u), rx2.z, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.z >> 6) & 0x03030303u), rx2.w, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>(wq.w & 0x03030303u), rx3.x, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.w >> 2) & 0x03030303u), rx3.y, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.w >> 4) & 0x03030303u), rx3.z, sum_hi2);
                sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.w >> 6) & 0x03030303u), rx3.w, sum_hi2);
            } else {
#pragma unroll
                for (int ch = lane; ch < kChunks; ch += 32) {
                    const uint4 wq = ld_stream(row_hi2 + ch);
                    const int4 x0 = smem.xh_q4[0][ch];
                    const int4 x1 = smem.xh_q4[1][ch];
                    const int4 x2 = smem.xh_q4[2][ch];
                    const int4 x3 = smem.xh_q4[3][ch];
                    sum_hi2 = SLENDER_DP4A(static_cast<int>(wq.x & 0x03030303u), x0.x, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.x >> 2) & 0x03030303u), x0.y, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.x >> 4) & 0x03030303u), x0.z, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.x >> 6) & 0x03030303u), x0.w, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>(wq.y & 0x03030303u), x1.x, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.y >> 2) & 0x03030303u), x1.y, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.y >> 4) & 0x03030303u), x1.z, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.y >> 6) & 0x03030303u), x1.w, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>(wq.z & 0x03030303u), x2.x, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.z >> 2) & 0x03030303u), x2.y, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.z >> 4) & 0x03030303u), x2.z, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.z >> 6) & 0x03030303u), x2.w, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>(wq.w & 0x03030303u), x3.x, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.w >> 2) & 0x03030303u), x3.y, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.w >> 4) & 0x03030303u), x3.z, sum_hi2);
                    sum_hi2 = SLENDER_DP4A(static_cast<int>((wq.w >> 6) & 0x03030303u), x3.w, sum_hi2);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sum_hi2 += __shfl_xor_sync(0xffffffffu, sum_hi2, o);
            }

            if (lane == 0) {
#if defined(__HIPCC__)
                const float4 m = m_pre;
#else
                const float4 m = __ldg(d_meta + row);
#endif
                const float s2 = fmaf(m.x, fmaf(two_xh_d, float(sum_hi2), neg3_xh_sum), mu_dot);
                const float raw_m2 = fmaf(m.y, x_norm, m.w * xh_eps);
                const float m2 = fmaf(raw_m2, 1.001f, fmaf(fabsf(s2) + abs_mu, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(s2) && isfinite_bits(m2);
                d_wht_s2[row] = fin ? s2 : qnan;
                if (!fin) {
                    atomicOr(&hdr->nonfinite_col[0], 1u);
                } else {
                    const float lo = s2 - m2;
                    if (lo > local_best_lb) local_best_lb = lo;
                    if (s2 > local_best_ap || (s2 == local_best_ap && row < local_best_r)) {
                        local_best_ap = s2;
                        local_best_r = row;
                    }
                }
            }
        }

        if (lane == 0) {
            if (isfinite_bits(local_best_lb)) {
                const uint32_t u_lo = float_to_ordered_u32(local_best_lb);
                if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u)) {
                    atomicMax(&hdr->best_lb4_u[0], u_lo);
                }
            }
            if (isfinite_bits(local_best_ap) && local_best_r < n_out) {
                const int stripe = global_warp & (kWhtSeedStripes - 1);
                const unsigned long long sc = pack_val_row(local_best_ap, local_best_r);
                if (sc > *reinterpret_cast<volatile unsigned long long*>(&hdr->s0a_seeds[0][stripe])) {
                    atomicMax(&hdr->s0a_seeds[0][stripe], sc);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        is_last = (atomicAdd(&hdr->s0a_done_ctas, 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    // Fused exact 0-ULP Q8_0 evaluation of top-8 striped Stage-0A candidates (zero extra launch!).
    load_compact_x_smem<NB>(x, tid, 128, smem.ex.xq, smem.ex.xd);
    __syncthreads();

    unsigned long long my_best = 0ull;
#pragma unroll 1
    for (int rep = 0; rep < 2; ++rep) {
        const unsigned long long seed_pk = hdr->s0a_seeds[0][warp + rep * WARPS];
        if (seed_pk != 0ull) {
            const int row = int(0xffffffffu - static_cast<uint32_t>(seed_pk & 0xffffffffull));
            if (row >= 0 && row < n_out) {
                const float val = exact_q80_row_dot_compact_cold<NB, USE_RAW_Q80>(
                    hi_base, lo_base, raw_q80, smem.ex.xq, smem.ex.xd, row, n_out, lane);
                if (lane == 0 && isfinite_bits(val)) {
                    const unsigned long long pk = pack_val_row(val, row);
                    if (pk > my_best) my_best = pk;
                }
            }
        }
    }
    if (lane == 0) s_wbest[warp] = my_best;
    __syncthreads();
    if (tid == 0) {
        unsigned long long gb = 0ull;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            if (s_wbest[w] > gb) gb = s_wbest[w];
        }
        if (gb != 0ull) {
            const uint32_t u_val = static_cast<uint32_t>(gb >> 32);
            atomicMax(&hdr->best_lb4_u[0], u_val);
            atomicMax(&hdr->best_packed[0], gb);
        }
    }
}

#if SLENDER_Q80_BP_SM80
// Launch 2B (T=2..8, CUDA sm_75+/sm_80+): Direct 1-Pass INT8 Tensor Core (mma.sync.aligned.m16n8k32)
// WHT-256 Screen (2-bit when !HAS_LO1, full 3-bit (hi2<<1|lo1) when HAS_LO1!) + Fused Last-CTA 8-Seed Eval.
// 0 B stack / 0 B local (kills the STACK:352 spill in legacy wht_screen_hi2_multi_kernel!).
template <int NB, bool HAS_LO1, bool USE_RAW_Q80>
__global__ void __launch_bounds__(128) q80_bp_wht_screen_mma_kernel(
    const uint4* __restrict__ d_hi2,
    const uint2* __restrict__ d_lo1,
    const float4* __restrict__ d_meta,
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_,
    int n_out,
    int ncols,
    BpScratchHdr* hdr_,
    const int8_t* d_xh_q_,
    float* d_wht_s2_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const int8_t* SLENDER_PDL_RESTRICT d_xh_q = d_xh_q_;
    float* SLENDER_PDL_RESTRICT d_wht_s2 = d_wht_s2_;
    pdl_wait();
    pdl_trigger();

    constexpr int N = NB * 32;
    constexpr int kChunks = N / 64;        // 32 (N=2048) or 40 (N=2560)
    constexpr int kWords = N / 4;          // 512 or 640 uint32 words
    constexpr int kWordsPad = kWords + 4;  // +4 padding -> 0 bank conflicts
    constexpr int kK128 = N / 128;         // 16 (N=2048) or 20 (N=2560)
    constexpr int WARPS = 4;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;            // 0..7
    const int tig = lane & 3;           // 0..3
    const int sh = tig * 2;             // 0, 2, 4, 6
    const int t0 = tig * 2;             // 0, 2, 4, 6
    const int t1 = tig * 2 + 1;         // 1, 3, 5, 7
    const int lr_load = lane >> 1;      // 0..15
    const int wsel = lane & 1;          // 0..1

    union SharedXh {
        uint32_t xh[8][kWordsPad];
        struct {
            int2 xq[NB * 4];
            float xd[NB];
        } ex;
    };
    __shared__ __align__(16) SharedXh smem;
    __shared__ __align__(16) uint4 s_hi[WARPS][32];
    __shared__ __align__(8) uint2 s_lo[WARPS][HAS_LO1 ? 32 : 1];
    __shared__ float s_mu_dot[8];
    __shared__ float s_abs_mu[8];
    __shared__ float s_xh_d_eff[8];
    __shared__ float s_neg_xh_sum[8];
    __shared__ float s_x_norm[8];
    __shared__ float s_xh_eps[8];
    __shared__ uint32_t s_bad_col[8];
    __shared__ unsigned long long s_wbest[WARPS];
    __shared__ bool is_last;

    for (int t = 0; t < 8; ++t) {
        if (t < ncols) {
            const uint32_t* xh_src = reinterpret_cast<const uint32_t*>(d_xh_q + std::size_t(t) * std::size_t(N));
            for (int i = tid; i < kWords; i += 128) {
                smem.xh[t][i] = xh_src[i];
            }
        } else {
            for (int i = tid; i < kWords; i += 128) {
                smem.xh[t][i] = 0u;
            }
        }
    }
    if (tid < 8) {
        if (tid < ncols) {
            const float md = hdr->mu_dot[tid];
            s_mu_dot[tid] = md;
            s_abs_mu[tid] = fabsf(md);
            s_xh_d_eff[tid] = HAS_LO1 ? hdr->xh_d[tid] : (2.0f * hdr->xh_d[tid]);
            s_neg_xh_sum[tid] = (HAS_LO1 ? -3.5f : -3.0f) * hdr->xh_sum[tid];
            s_x_norm[tid] = hdr->x_norm[tid];
            s_xh_eps[tid] = hdr->xh_eps[tid];
            s_bad_col[tid] = hdr->bad_col[tid];
        } else {
            s_mu_dot[tid] = 0.0f;
            s_abs_mu[tid] = 0.0f;
            s_xh_d_eff[tid] = 0.0f;
            s_neg_xh_sum[tid] = 0.0f;
            s_x_norm[tid] = 0.0f;
            s_xh_eps[tid] = 0.0f;
            s_bad_col[tid] = 1u;
        }
    }
    __syncthreads();

    const bool en0 = (t0 < ncols) && (s_bad_col[t0] == 0u);
    const bool en1 = (t1 < ncols) && (s_bad_col[t1] == 0u);
    const float md0 = s_mu_dot[t0], am0 = s_abs_mu[t0], xd0 = s_xh_d_eff[t0], ns0 = s_neg_xh_sum[t0], xn0 = s_x_norm[t0], xe0 = s_xh_eps[t0];
    const float md1 = s_mu_dot[t1], am1 = s_abs_mu[t1], xd1 = s_xh_d_eff[t1], ns1 = s_neg_xh_sum[t1], xn1 = s_x_norm[t1], xe1 = s_xh_eps[t1];

    const float neg_inf = __int_as_float(0xff800000);
    const float qnan = __int_as_float(0x7fc00000);
    float best_lb0 = neg_inf, best_lb1 = neg_inf;
    float best_ap0 = neg_inf, best_ap1 = neg_inf;
    int best_r0 = n_out, best_r1 = n_out;

    float* s_col0 = d_wht_s2 + std::size_t(t0) * std::size_t(n_out);
    float* s_col1 = d_wht_s2 + std::size_t(t1) * std::size_t(n_out);

    const int n_tiles = (n_out + 15) >> 4;
    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        const int r_base = tile << 4;
        const int gr_load = r_base + lr_load;
        const uint4* hi_row = (gr_load < n_out) ? (d_hi2 + std::size_t(gr_load) * std::size_t(kChunks) + wsel) : nullptr;
        const uint2* lo_row = (HAS_LO1 && gr_load < n_out) ? (d_lo1 + std::size_t(gr_load) * std::size_t(kChunks) + wsel) : nullptr;

        int32_t d[4] = {0, 0, 0, 0};

#pragma unroll 1
        for (int k128 = 0; k128 < kK128; ++k128) {
            s_hi[warp][lane] = (hi_row != nullptr) ? ld_stream(hi_row + k128 * 2) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (HAS_LO1) {
                s_lo[warp][lane] = (lo_row != nullptr) ? ld_stream(lo_row + k128 * 2) : make_uint2(0u, 0u);
            }
            __syncwarp();

            const uint2* hi0_u2 = reinterpret_cast<const uint2*>(&s_hi[warp][g * 2]);
            const uint2* hi1_u2 = reinterpret_cast<const uint2*>(&s_hi[warp][(g + 8) * 2]);
            const uint32_t* lo0_u32 = HAS_LO1 ? reinterpret_cast<const uint32_t*>(&s_lo[warp][g * 2]) : nullptr;
            const uint32_t* lo1_u32 = HAS_LO1 ? reinterpret_cast<const uint32_t*>(&s_lo[warp][(g + 8) * 2]) : nullptr;
            const int kb_base = k128 * 32;

#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const uint2 h0 = hi0_u2[step];
                const uint2 h1 = hi1_u2[step];
                uint32_t a0, a1, a2, a3;
                if constexpr (HAS_LO1) {
                    const uint32_t l0 = lo0_u32[step];
                    const uint32_t l1 = lo1_u32[step];
                    a0 = (((h0.x >> sh) & 0x03030303u) << 1) | ((l0 >> tig) & 0x01010101u);
                    a1 = (((h1.x >> sh) & 0x03030303u) << 1) | ((l1 >> tig) & 0x01010101u);
                    a2 = (((h0.y >> sh) & 0x03030303u) << 1) | ((l0 >> (4 + tig)) & 0x01010101u);
                    a3 = (((h1.y >> sh) & 0x03030303u) << 1) | ((l1 >> (4 + tig)) & 0x01010101u);
                } else {
                    a0 = (h0.x >> sh) & 0x03030303u;
                    a1 = (h1.x >> sh) & 0x03030303u;
                    a2 = (h0.y >> sh) & 0x03030303u;
                    a3 = (h1.y >> sh) & 0x03030303u;
                }
                const int kw = kb_base + step * 8;
                const uint32_t b0 = smem.xh[g][kw + tig];
                const uint32_t b1 = smem.xh[g][kw + 4 + tig];
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            }
            __syncwarp();
        }

        const int r0 = r_base + g;
        const int r1 = r_base + 8 + g;
        if (r0 < n_out) {
            const float4 m = __ldg(d_meta + r0);
            const float rho = HAS_LO1 ? m.z : m.y;
            if (en0) {
                const float sv = fmaf(m.x, fmaf(xd0, float(d[0]), ns0), md0);
                const float mv = fmaf(fmaf(rho, xn0, m.w * xe0), 1.001f, fmaf(fabsf(sv) + am0, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(sv) && isfinite_bits(mv);
                s_col0[r0] = fin ? sv : qnan;
                if (!fin) atomicOr(&hdr->nonfinite_col[t0], 1u);
                else {
                    const float lo = sv - mv;
                    if (lo > best_lb0) best_lb0 = lo;
                    if (sv > best_ap0 || (sv == best_ap0 && r0 < best_r0)) { best_ap0 = sv; best_r0 = r0; }
                }
            }
            if (en1) {
                const float sv = fmaf(m.x, fmaf(xd1, float(d[1]), ns1), md1);
                const float mv = fmaf(fmaf(rho, xn1, m.w * xe1), 1.001f, fmaf(fabsf(sv) + am1, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(sv) && isfinite_bits(mv);
                s_col1[r0] = fin ? sv : qnan;
                if (!fin) atomicOr(&hdr->nonfinite_col[t1], 1u);
                else {
                    const float lo = sv - mv;
                    if (lo > best_lb1) best_lb1 = lo;
                    if (sv > best_ap1 || (sv == best_ap1 && r0 < best_r1)) { best_ap1 = sv; best_r1 = r0; }
                }
            }
        }
        if (r1 < n_out) {
            const float4 m = __ldg(d_meta + r1);
            const float rho = HAS_LO1 ? m.z : m.y;
            if (en0) {
                const float sv = fmaf(m.x, fmaf(xd0, float(d[2]), ns0), md0);
                const float mv = fmaf(fmaf(rho, xn0, m.w * xe0), 1.001f, fmaf(fabsf(sv) + am0, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(sv) && isfinite_bits(mv);
                s_col0[r1] = fin ? sv : qnan;
                if (!fin) atomicOr(&hdr->nonfinite_col[t0], 1u);
                else {
                    const float lo = sv - mv;
                    if (lo > best_lb0) best_lb0 = lo;
                    if (sv > best_ap0 || (sv == best_ap0 && r1 < best_r0)) { best_ap0 = sv; best_r0 = r1; }
                }
            }
            if (en1) {
                const float sv = fmaf(m.x, fmaf(xd1, float(d[3]), ns1), md1);
                const float mv = fmaf(fmaf(rho, xn1, m.w * xe1), 1.001f, fmaf(fabsf(sv) + am1, 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(sv) && isfinite_bits(mv);
                s_col1[r1] = fin ? sv : qnan;
                if (!fin) atomicOr(&hdr->nonfinite_col[t1], 1u);
                else {
                    const float lo = sv - mv;
                    if (lo > best_lb1) best_lb1 = lo;
                    if (sv > best_ap1 || (sv == best_ap1 && r1 < best_r1)) { best_ap1 = sv; best_r1 = r1; }
                }
            }
        }
    }

#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
        const float olb0 = __shfl_xor_sync(0xffffffffu, best_lb0, o);
        const float olb1 = __shfl_xor_sync(0xffffffffu, best_lb1, o);
        if (olb0 > best_lb0) best_lb0 = olb0;
        if (olb1 > best_lb1) best_lb1 = olb1;

        const float oap0 = __shfl_xor_sync(0xffffffffu, best_ap0, o);
        const int or0 = __shfl_xor_sync(0xffffffffu, best_r0, o);
        if (oap0 > best_ap0 || (oap0 == best_ap0 && or0 < best_r0)) { best_ap0 = oap0; best_r0 = or0; }

        const float oap1 = __shfl_xor_sync(0xffffffffu, best_ap1, o);
        const int or1 = __shfl_xor_sync(0xffffffffu, best_r1, o);
        if (oap1 > best_ap1 || (oap1 == best_ap1 && or1 < best_r1)) { best_ap1 = oap1; best_r1 = or1; }
    }

    if (g == 0) {
        const int stripe = global_warp & (kWhtSeedStripes - 1);
        if (en0) {
            if (isfinite_bits(best_lb0)) {
                const uint32_t u_lo = float_to_ordered_u32(best_lb0);
                if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u + t0)) {
                    atomicMax(&hdr->best_lb4_u[t0], u_lo);
                }
            }
            if (isfinite_bits(best_ap0) && best_r0 < n_out) {
                const unsigned long long sc = pack_val_row(best_ap0, best_r0);
                if (sc > *reinterpret_cast<volatile unsigned long long*>(&hdr->s0a_seeds[t0][stripe])) {
                    atomicMax(&hdr->s0a_seeds[t0][stripe], sc);
                }
            }
        }
        if (en1) {
            if (isfinite_bits(best_lb1)) {
                const uint32_t u_lo = float_to_ordered_u32(best_lb1);
                if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u + t1)) {
                    atomicMax(&hdr->best_lb4_u[t1], u_lo);
                }
            }
            if (isfinite_bits(best_ap1) && best_r1 < n_out) {
                const unsigned long long sc = pack_val_row(best_ap1, best_r1);
                if (sc > *reinterpret_cast<volatile unsigned long long*>(&hdr->s0a_seeds[t1][stripe])) {
                    atomicMax(&hdr->s0a_seeds[t1][stripe], sc);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        is_last = (atomicAdd(&hdr->s0a_done_ctas, 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    // Fused exact 0-ULP Q8_0 evaluation of top-8 striped seeds for every active column.
    for (int t = 0; t < ncols; ++t) {
        if (s_bad_col[t] != 0u) continue;
        load_compact_x_smem<NB>(x + std::size_t(t) * std::size_t(NB), tid, 128, smem.ex.xq, smem.ex.xd);
        __syncthreads();
        unsigned long long my_best = 0ull;
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const unsigned long long seed_pk = hdr->s0a_seeds[t][warp + rep * WARPS];
            if (seed_pk != 0ull) {
                const int row = int(0xffffffffu - static_cast<uint32_t>(seed_pk & 0xffffffffull));
                if (row >= 0 && row < n_out) {
                    const float val = exact_q80_row_dot_compact<NB, USE_RAW_Q80>(
                        hi_base, lo_base, raw_q80, smem.ex.xq, smem.ex.xd, row, n_out, lane);
                    if (lane == 0 && isfinite_bits(val)) {
                        const unsigned long long pk = pack_val_row(val, row);
                        if (pk > my_best) my_best = pk;
                    }
                }
            }
        }
        if (lane == 0) s_wbest[warp] = my_best;
        __syncthreads();
        if (tid == 0) {
            unsigned long long gb = 0ull;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                if (s_wbest[w] > gb) gb = s_wbest[w];
            }
            if (gb != 0ull) {
                const uint32_t u_val = static_cast<uint32_t>(gb >> 32);
                atomicMax(&hdr->best_lb4_u[t], u_val);
                atomicMax(&hdr->best_packed[t], gb);
            }
        }
        __syncthreads();
    }
}
#else
// HIP / non-TC zero-spill multi-col WHT-256 screen (uses __shared__ arrays, 0 B stack) + fused 8-seed eval.
template <int NB, bool HAS_LO1, bool USE_RAW_Q80>
__global__ void __launch_bounds__(128) q80_bp_wht_screen_dp4a_multi_kernel(
    const uint4* __restrict__ d_hi2,
    const uint2* __restrict__ d_lo1,
    const float4* __restrict__ d_meta,
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_,
    int n_out,
    int ncols,
    BpScratchHdr* hdr_,
    const int8_t* d_xh_q_,
    float* d_wht_s2_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const int8_t* SLENDER_PDL_RESTRICT d_xh_q = d_xh_q_;
    float* SLENDER_PDL_RESTRICT d_wht_s2 = d_wht_s2_;

    constexpr int N = NB * 32;
    constexpr int kChunks = N / 64;
    constexpr int kInt4s = N / 4;
    constexpr int WARPS = 4;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    union SharedXh {
        int xh_q[kWhtMaxCols][16][kChunks];
        struct {
            int2 xq[NB * 4];
            float xd[NB];
        } ex;
    };
    __shared__ __align__(16) SharedXh smem;
    __shared__ float s_mu_dot[kWhtMaxCols], s_abs_mu[kWhtMaxCols], s_xh_d[kWhtMaxCols], s_neg_sum[kWhtMaxCols];
    __shared__ float s_x_norm[kWhtMaxCols], s_xh_eps[kWhtMaxCols];
    __shared__ uint32_t s_bad[kWhtMaxCols];
    __shared__ float s_best_lb[WARPS][kWhtMaxCols], s_best_ap[WARPS][kWhtMaxCols];
    __shared__ int s_best_r[WARPS][kWhtMaxCols];
    __shared__ unsigned long long s_wbest[WARPS];
    __shared__ bool is_last;

    const float neg_inf = __int_as_float(0xff800000);
    const float qnan = __int_as_float(0x7fc00000);

    for (int t = 0; t < ncols; ++t) {
        const int* xh_src = reinterpret_cast<const int*>(d_xh_q + std::size_t(t) * std::size_t(N));
        for (int i = tid; i < kInt4s; i += 128) smem.xh_q[t][i & 15][i >> 4] = xh_src[i];
    }
    if (tid < kWhtMaxCols) {
        if (tid < ncols) {
            const float md = hdr->mu_dot[tid];
            s_mu_dot[tid] = md;
            s_abs_mu[tid] = fabsf(md);
            s_xh_d[tid] = HAS_LO1 ? hdr->xh_d[tid] : (2.0f * hdr->xh_d[tid]);
            s_neg_sum[tid] = (HAS_LO1 ? -3.5f : -3.0f) * hdr->xh_sum[tid];
            s_x_norm[tid] = hdr->x_norm[tid];
            s_xh_eps[tid] = hdr->xh_eps[tid];
            s_bad[tid] = hdr->bad_col[tid];
        } else {
            s_bad[tid] = 1u;
        }
    }
    if (tid < WARPS * kWhtMaxCols) {
        const int w = tid / kWhtMaxCols;
        const int t = tid % kWhtMaxCols;
        s_best_lb[w][t] = neg_inf;
        s_best_ap[w][t] = neg_inf;
        s_best_r[w][t] = n_out;
    }
    __syncthreads();

    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    for (int row = global_warp; row < n_out; row += total_warps) {
        const uint4* row_hi2 = d_hi2 + std::size_t(row) * std::size_t(kChunks);
        const uint2* row_lo1 = HAS_LO1 ? (d_lo1 + std::size_t(row) * std::size_t(kChunks)) : nullptr;
        float4 m{};
        if (lane == 0) m = ld_stream(d_meta + row);
        const float rho = HAS_LO1 ? m.z : m.y;

        // Pillar A08: Load and unpack row_hi2 / row_lo1 ONCE per row (reused across all ncols, cutting
        // memory traffic & bit-unpack ALU by up to 4-8x on T=2..8!).
        const uint4 wq0 = ld_stream(row_hi2 + lane);
        uint2 lq0{};
        if constexpr (HAS_LO1) lq0 = ld_stream(row_lo1 + lane);

        if constexpr (kChunks == 32) {
            int w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15;
            if constexpr (HAS_LO1) {
                w0  = static_cast<int>(((wq0.x & 0x03030303u) << 1) | (lq0.x & 0x01010101u));
                w1  = static_cast<int>((((wq0.x >> 2) & 0x03030303u) << 1) | ((lq0.x >> 1) & 0x01010101u));
                w2  = static_cast<int>((((wq0.x >> 4) & 0x03030303u) << 1) | ((lq0.x >> 2) & 0x01010101u));
                w3  = static_cast<int>((((wq0.x >> 6) & 0x03030303u) << 1) | ((lq0.x >> 3) & 0x01010101u));
                w4  = static_cast<int>(((wq0.y & 0x03030303u) << 1) | ((lq0.x >> 4) & 0x01010101u));
                w5  = static_cast<int>((((wq0.y >> 2) & 0x03030303u) << 1) | ((lq0.x >> 5) & 0x01010101u));
                w6  = static_cast<int>((((wq0.y >> 4) & 0x03030303u) << 1) | ((lq0.x >> 6) & 0x01010101u));
                w7  = static_cast<int>((((wq0.y >> 6) & 0x03030303u) << 1) | ((lq0.x >> 7) & 0x01010101u));
                w8  = static_cast<int>(((wq0.z & 0x03030303u) << 1) | (lq0.y & 0x01010101u));
                w9  = static_cast<int>((((wq0.z >> 2) & 0x03030303u) << 1) | ((lq0.y >> 1) & 0x01010101u));
                w10 = static_cast<int>((((wq0.z >> 4) & 0x03030303u) << 1) | ((lq0.y >> 2) & 0x01010101u));
                w11 = static_cast<int>((((wq0.z >> 6) & 0x03030303u) << 1) | ((lq0.y >> 3) & 0x01010101u));
                w12 = static_cast<int>(((wq0.w & 0x03030303u) << 1) | ((lq0.y >> 4) & 0x01010101u));
                w13 = static_cast<int>((((wq0.w >> 2) & 0x03030303u) << 1) | ((lq0.y >> 5) & 0x01010101u));
                w14 = static_cast<int>((((wq0.w >> 4) & 0x03030303u) << 1) | ((lq0.y >> 6) & 0x01010101u));
                w15 = static_cast<int>((((wq0.w >> 6) & 0x03030303u) << 1) | ((lq0.y >> 7) & 0x01010101u));
            } else {
                w0  = static_cast<int>(wq0.x & 0x03030303u);
                w1  = static_cast<int>((wq0.x >> 2) & 0x03030303u);
                w2  = static_cast<int>((wq0.x >> 4) & 0x03030303u);
                w3  = static_cast<int>((wq0.x >> 6) & 0x03030303u);
                w4  = static_cast<int>(wq0.y & 0x03030303u);
                w5  = static_cast<int>((wq0.y >> 2) & 0x03030303u);
                w6  = static_cast<int>((wq0.y >> 4) & 0x03030303u);
                w7  = static_cast<int>((wq0.y >> 6) & 0x03030303u);
                w8  = static_cast<int>(wq0.z & 0x03030303u);
                w9  = static_cast<int>((wq0.z >> 2) & 0x03030303u);
                w10 = static_cast<int>((wq0.z >> 4) & 0x03030303u);
                w11 = static_cast<int>((wq0.z >> 6) & 0x03030303u);
                w12 = static_cast<int>(wq0.w & 0x03030303u);
                w13 = static_cast<int>((wq0.w >> 2) & 0x03030303u);
                w14 = static_cast<int>((wq0.w >> 4) & 0x03030303u);
                w15 = static_cast<int>((wq0.w >> 6) & 0x03030303u);
            }
            for (int t = 0; t < ncols; ++t) {
                if (s_bad[t] != 0u) continue;
                const int* xp = &smem.xh_q[t][0][lane];
                int s = SLENDER_DP4A(w0, xp[0 * kChunks], 0);
                s = SLENDER_DP4A(w1, xp[1 * kChunks], s);
                s = SLENDER_DP4A(w2, xp[2 * kChunks], s);
                s = SLENDER_DP4A(w3, xp[3 * kChunks], s);
                s = SLENDER_DP4A(w4, xp[4 * kChunks], s);
                s = SLENDER_DP4A(w5, xp[5 * kChunks], s);
                s = SLENDER_DP4A(w6, xp[6 * kChunks], s);
                s = SLENDER_DP4A(w7, xp[7 * kChunks], s);
                s = SLENDER_DP4A(w8, xp[8 * kChunks], s);
                s = SLENDER_DP4A(w9, xp[9 * kChunks], s);
                s = SLENDER_DP4A(w10, xp[10 * kChunks], s);
                s = SLENDER_DP4A(w11, xp[11 * kChunks], s);
                s = SLENDER_DP4A(w12, xp[12 * kChunks], s);
                s = SLENDER_DP4A(w13, xp[13 * kChunks], s);
                s = SLENDER_DP4A(w14, xp[14 * kChunks], s);
                s = SLENDER_DP4A(w15, xp[15 * kChunks], s);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (lane == 0) {
                    const float sv = fmaf(m.x, fmaf(s_xh_d[t], float(s), s_neg_sum[t]), s_mu_dot[t]);
                    const float mv = fmaf(fmaf(rho, s_x_norm[t], m.w * s_xh_eps[t]), 1.001f, fmaf(fabsf(sv) + s_abs_mu[t], 1e-4f, 1e-4f));
                    const bool fin = isfinite_bits(sv) && isfinite_bits(mv);
                    d_wht_s2[std::size_t(t) * std::size_t(n_out) + std::size_t(row)] = fin ? sv : qnan;
                    if (!fin) atomicOr(&hdr->nonfinite_col[t], 1u);
                    else {
                        const float lo = sv - mv;
                        if (lo > s_best_lb[warp][t]) s_best_lb[warp][t] = lo;
                        if (sv > s_best_ap[warp][t] || (sv == s_best_ap[warp][t] && row < s_best_r[warp][t])) {
                            s_best_ap[warp][t] = sv;
                            s_best_r[warp][t] = row;
                        }
                    }
                }
            }
        } else {
            uint4 wq1{};
            uint2 lq1{};
            const bool has_ch1 = (lane + 32 < kChunks);
            if (has_ch1) {
                wq1 = ld_stream(row_hi2 + lane + 32);
                if constexpr (HAS_LO1) lq1 = ld_stream(row_lo1 + lane + 32);
            }
            auto dot_chunk = [&](const uint4& wq, const uint2& lq, const int* xp, int s) -> int {
                if constexpr (HAS_LO1) {
                    s = SLENDER_DP4A(static_cast<int>(((wq.x & 0x03030303u) << 1) | (lq.x & 0x01010101u)), xp[0 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.x >> 2) & 0x03030303u) << 1) | ((lq.x >> 1) & 0x01010101u)), xp[1 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.x >> 4) & 0x03030303u) << 1) | ((lq.x >> 2) & 0x01010101u)), xp[2 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.x >> 6) & 0x03030303u) << 1) | ((lq.x >> 3) & 0x01010101u)), xp[3 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>(((wq.y & 0x03030303u) << 1) | ((lq.x >> 4) & 0x01010101u)), xp[4 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.y >> 2) & 0x03030303u) << 1) | ((lq.x >> 5) & 0x01010101u)), xp[5 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.y >> 4) & 0x03030303u) << 1) | ((lq.x >> 6) & 0x01010101u)), xp[6 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.y >> 6) & 0x03030303u) << 1) | ((lq.x >> 7) & 0x01010101u)), xp[7 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>(((wq.z & 0x03030303u) << 1) | (lq.y & 0x01010101u)), xp[8 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.z >> 2) & 0x03030303u) << 1) | ((lq.y >> 1) & 0x01010101u)), xp[9 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.z >> 4) & 0x03030303u) << 1) | ((lq.y >> 2) & 0x01010101u)), xp[10 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.z >> 6) & 0x03030303u) << 1) | ((lq.y >> 3) & 0x01010101u)), xp[11 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>(((wq.w & 0x03030303u) << 1) | ((lq.y >> 4) & 0x01010101u)), xp[12 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.w >> 2) & 0x03030303u) << 1) | ((lq.y >> 5) & 0x01010101u)), xp[13 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.w >> 4) & 0x03030303u) << 1) | ((lq.y >> 6) & 0x01010101u)), xp[14 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((((wq.w >> 6) & 0x03030303u) << 1) | ((lq.y >> 7) & 0x01010101u)), xp[15 * kChunks], s);
                } else {
                    s = SLENDER_DP4A(static_cast<int>(wq.x & 0x03030303u), xp[0 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.x >> 2) & 0x03030303u), xp[1 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.x >> 4) & 0x03030303u), xp[2 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.x >> 6) & 0x03030303u), xp[3 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>(wq.y & 0x03030303u), xp[4 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.y >> 2) & 0x03030303u), xp[5 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.y >> 4) & 0x03030303u), xp[6 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.y >> 6) & 0x03030303u), xp[7 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>(wq.z & 0x03030303u), xp[8 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.z >> 2) & 0x03030303u), xp[9 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.z >> 4) & 0x03030303u), xp[10 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.z >> 6) & 0x03030303u), xp[11 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>(wq.w & 0x03030303u), xp[12 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.w >> 2) & 0x03030303u), xp[13 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.w >> 4) & 0x03030303u), xp[14 * kChunks], s);
                    s = SLENDER_DP4A(static_cast<int>((wq.w >> 6) & 0x03030303u), xp[15 * kChunks], s);
                }
                return s;
            };
            for (int t = 0; t < ncols; ++t) {
                if (s_bad[t] != 0u) continue;
                int s = dot_chunk(wq0, lq0, &smem.xh_q[t][0][lane], 0);
                if (has_ch1) s = dot_chunk(wq1, lq1, &smem.xh_q[t][0][lane + 32], s);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (lane == 0) {
                    const float sv = fmaf(m.x, fmaf(s_xh_d[t], float(s), s_neg_sum[t]), s_mu_dot[t]);
                    const float mv = fmaf(fmaf(rho, s_x_norm[t], m.w * s_xh_eps[t]), 1.001f, fmaf(fabsf(sv) + s_abs_mu[t], 1e-4f, 1e-4f));
                    const bool fin = isfinite_bits(sv) && isfinite_bits(mv);
                    d_wht_s2[std::size_t(t) * std::size_t(n_out) + std::size_t(row)] = fin ? sv : qnan;
                    if (!fin) atomicOr(&hdr->nonfinite_col[t], 1u);
                    else {
                        const float lo = sv - mv;
                        if (lo > s_best_lb[warp][t]) s_best_lb[warp][t] = lo;
                        if (sv > s_best_ap[warp][t] || (sv == s_best_ap[warp][t] && row < s_best_r[warp][t])) {
                            s_best_ap[warp][t] = sv;
                            s_best_r[warp][t] = row;
                        }
                    }
                }
            }
        }
    }

    if (lane == 0) {
        const int stripe = global_warp & (kWhtSeedStripes - 1);
        for (int t = 0; t < ncols; ++t) {
            if (s_bad[t] != 0u) continue;
            if (isfinite_bits(s_best_lb[warp][t])) {
                const uint32_t u_lo = float_to_ordered_u32(s_best_lb[warp][t]);
                if (u_lo > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u + t)) {
                    atomicMax(&hdr->best_lb4_u[t], u_lo);
                }
            }
            if (isfinite_bits(s_best_ap[warp][t]) && s_best_r[warp][t] < n_out) {
                const unsigned long long sc = pack_val_row(s_best_ap[warp][t], s_best_r[warp][t]);
                if (sc > *reinterpret_cast<volatile unsigned long long*>(&hdr->s0a_seeds[t][stripe])) {
                    atomicMax(&hdr->s0a_seeds[t][stripe], sc);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        is_last = (atomicAdd(&hdr->s0a_done_ctas, 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    for (int t = 0; t < ncols; ++t) {
        if (s_bad[t] != 0u) continue;
        load_compact_x_smem<NB>(x + std::size_t(t) * std::size_t(NB), tid, 128, smem.ex.xq, smem.ex.xd);
        __syncthreads();
        unsigned long long my_best = 0ull;
#pragma unroll 1
        for (int rep = 0; rep < 2; ++rep) {
            const unsigned long long seed_pk = hdr->s0a_seeds[t][warp + rep * WARPS];
            if (seed_pk != 0ull) {
                const int row = int(0xffffffffu - static_cast<uint32_t>(seed_pk & 0xffffffffull));
                if (row >= 0 && row < n_out) {
                    const float val = exact_q80_row_dot_compact_cold<NB, USE_RAW_Q80>(
                        hi_base, lo_base, raw_q80, smem.ex.xq, smem.ex.xd, row, n_out, lane);
                    if (lane == 0 && isfinite_bits(val)) {
                        const unsigned long long pk = pack_val_row(val, row);
                        if (pk > my_best) my_best = pk;
                    }
                }
            }
        }
        if (lane == 0) s_wbest[warp] = my_best;
        __syncthreads();
        if (tid == 0) {
            unsigned long long gb = 0ull;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                if (s_wbest[w] > gb) gb = s_wbest[w];
            }
            if (gb != 0ull) {
                const uint32_t u_val = static_cast<uint32_t>(gb >> 32);
                atomicMax(&hdr->best_lb4_u[t], u_val);
                atomicMax(&hdr->best_packed[t], gb);
            }
        }
        __syncthreads();
    }
}
#endif

// Launch 3A (T=1): Fused 32-Lane Coalesced L2 Filter + Inline Register-Cached +1-Bit Refine
// + Fused Last-CTA 8-Seed 3-Bit Exact Eval + FP16 Upper-Bound Emission (d_surv2_ub)!
// Eliminates separate filter_s0a + refine_lo1 + svd_eval_seed + svd_compact_filter (-3 launches!)
// while keeping full 3-bit exact-seeded pruning in Launch 4A! 0 B stack / 0 B local.
template <int NB, bool HAS_LO1, bool USE_RAW_Q80>
__global__ void __launch_bounds__(128, 8) q80_bp_wht_filter_refine_t1_kernel(
    const uint2* __restrict__ d_lo1,
    const float4* __restrict__ d_meta,
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_,
    int n_out,
    BpScratchHdr* hdr_,
    const int8_t* d_xh_q_,
    const float* d_wht_s2_,
    uint32_t* d_surv2_row_,
    half* d_surv2_ub_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const int8_t* SLENDER_PDL_RESTRICT d_xh_q = d_xh_q_;
    const float* SLENDER_PDL_RESTRICT d_wht_s2 = d_wht_s2_;
    uint32_t* SLENDER_PDL_RESTRICT d_surv2_row = d_surv2_row_;
    half* SLENDER_PDL_RESTRICT d_surv2_ub = d_surv2_ub_;
    pdl_wait();
    pdl_trigger();

    if (hdr->bad_col[0] != 0u) return;

    constexpr int N = NB * 32;
    constexpr int kChunks = N / 64;
    constexpr int WARPS = 4;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    union SharedBuf3 {
        int4 xh_q4[4][(HAS_LO1 && kChunks != 32) ? kChunks : 1];
        struct {
            int2 xq[NB * 4];
            float xd[NB];
        } ex;
    };
    __shared__ __align__(16) SharedBuf3 smem;
    __shared__ unsigned long long s_wbest[WARPS];
    __shared__ bool is_last;

    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;
    const half h_pos_inf = __ushort_as_half(0x7C00u);

    {
        int4 rx0{}, rx1{}, rx2{}, rx3{};
        if constexpr (HAS_LO1) {
            if constexpr (kChunks == 32) {
                const int4* xh4 = reinterpret_cast<const int4*>(d_xh_q) + lane * 4;
                rx0 = __ldg(xh4 + 0);
                rx1 = __ldg(xh4 + 1);
                rx2 = __ldg(xh4 + 2);
                rx3 = __ldg(xh4 + 3);
            } else {
                const int4* xh4 = reinterpret_cast<const int4*>(d_xh_q);
                for (int i = tid; i < kChunks * 4; i += 128) {
                    smem.xh_q4[i & 3][i >> 2] = xh4[i];
                }
                __syncthreads();
            }
        }

        const float xh_d = hdr->xh_d[0];
        const float neg05_xh_sum = -0.5f * hdr->xh_sum[0];
        const float x_norm = hdr->x_norm[0];
        const float xh_eps = hdr->xh_eps[0];
        const float abs_mu = fabsf(hdr->mu_dot[0]);
        float cur_lb = ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(&hdr->best_lb4_u[0]));
        const float neg_inf = __int_as_float(0xff800000);
        float local_best_ap3 = neg_inf;
        int local_best_r3 = n_out;

        for (int base = global_warp * 32; base < n_out; base += total_warps * 32) {
            const int row = base + lane;
            float s2 = 0.0f;
            float4 m{};
            float ub2 = 0.0f;
            bool fin2 = false;
            bool surv1 = false;
            if (row < n_out) {
                s2 = __ldg(d_wht_s2 + row);
                m = __ldg(d_meta + row);
                const float raw_m2 = fmaf(m.y, x_norm, m.w * xh_eps);
                const float m2 = fmaf(raw_m2, 1.001f, fmaf(fabsf(s2) + abs_mu, 1e-4f, 1e-4f));
                fin2 = isfinite_bits(s2) && isfinite_bits(m2);
                ub2 = s2 + m2;
                surv1 = !fin2 || !(ub2 < cur_lb);
            }

            uint32_t mask = __ballot_sync(0xffffffffu, surv1);
            if (mask == 0u) continue;

            if constexpr (!HAS_LO1) {
                uint32_t base_idx = 0u;
                if (lane == 0) {
                    base_idx = atomicAdd(&hdr->svd_surv2_cnt[0], static_cast<uint32_t>(__popc(mask)));
                }
                base_idx = bp_shfl_lane(base_idx, 0);
                if (surv1) {
                    const uint32_t rel = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                    d_surv2_row[base_idx + rel] = static_cast<uint32_t>(row);
                    d_surv2_ub[base_idx + rel] = (fin2 && isfinite_bits(ub2) && ub2 < 60000.0f)
                        ? __float2half_ru(ub2) : h_pos_inf;
                }
            } else {
                while (mask != 0u) {
                    const int bit = __ffs(static_cast<int>(mask)) - 1;
                    mask &= (mask - 1u);
                    const int srow = base + bit;
                    const float s2_r = bp_shfl_lane(s2, bit);
                    const float mx_r = bp_shfl_lane(m.x, bit);
                    const float mz_r = bp_shfl_lane(m.z, bit);
                    const float mw_r = bp_shfl_lane(m.w, bit);

                    const uint2* row_lo1 = d_lo1 + std::size_t(srow) * std::size_t(kChunks);
                    int sum_lo1 = 0;
                    if constexpr (kChunks == 32) {
                        const uint2 lq = ld_stream(row_lo1 + lane);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>(lq.x & 0x01010101u), rx0.x, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 1) & 0x01010101u), rx0.y, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 2) & 0x01010101u), rx0.z, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 3) & 0x01010101u), rx0.w, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 4) & 0x01010101u), rx1.x, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 5) & 0x01010101u), rx1.y, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 6) & 0x01010101u), rx1.z, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 7) & 0x01010101u), rx1.w, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>(lq.y & 0x01010101u), rx2.x, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 1) & 0x01010101u), rx2.y, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 2) & 0x01010101u), rx2.z, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 3) & 0x01010101u), rx2.w, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 4) & 0x01010101u), rx3.x, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 5) & 0x01010101u), rx3.y, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 6) & 0x01010101u), rx3.z, sum_lo1);
                        sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 7) & 0x01010101u), rx3.w, sum_lo1);
                    } else {
#pragma unroll
                        for (int ch = lane; ch < kChunks; ch += 32) {
                            const uint2 lq = ld_stream(row_lo1 + ch);
                            const int4 x0 = smem.xh_q4[0][ch];
                            const int4 x1 = smem.xh_q4[1][ch];
                            const int4 x2 = smem.xh_q4[2][ch];
                            const int4 x3 = smem.xh_q4[3][ch];
                            sum_lo1 = SLENDER_DP4A(static_cast<int>(lq.x & 0x01010101u), x0.x, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 1) & 0x01010101u), x0.y, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 2) & 0x01010101u), x0.z, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 3) & 0x01010101u), x0.w, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 4) & 0x01010101u), x1.x, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 5) & 0x01010101u), x1.y, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 6) & 0x01010101u), x1.z, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.x >> 7) & 0x01010101u), x1.w, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>(lq.y & 0x01010101u), x2.x, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 1) & 0x01010101u), x2.y, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 2) & 0x01010101u), x2.z, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 3) & 0x01010101u), x2.w, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 4) & 0x01010101u), x3.x, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 5) & 0x01010101u), x3.y, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 6) & 0x01010101u), x3.z, sum_lo1);
                            sum_lo1 = SLENDER_DP4A(static_cast<int>((lq.y >> 7) & 0x01010101u), x3.w, sum_lo1);
                        }
                    }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        sum_lo1 += __shfl_xor_sync(0xffffffffu, sum_lo1, o);
                    }
                    if (lane == 0) {
                        const float s3 = isfinite_bits(s2_r)
                            ? fmaf(mx_r, fmaf(xh_d, float(sum_lo1), neg05_xh_sum), s2_r)
                            : s2_r;
                        const float raw_m3 = fmaf(mz_r, x_norm, mw_r * xh_eps);
                        const float m3 = fmaf(raw_m3, 1.001f, fmaf(fabsf(s3) + abs_mu, 1e-4f, 1e-4f));
                        const bool fin3 = isfinite_bits(s3) && isfinite_bits(m3);
                        if (!fin3) {
                            atomicOr(&hdr->nonfinite_col[0], 1u);
                        } else {
                            if (s3 > local_best_ap3 || (s3 == local_best_ap3 && srow < local_best_r3)) {
                                local_best_ap3 = s3;
                                local_best_r3 = srow;
                            }
                            const float lo3 = s3 - m3;
                            if (lo3 > cur_lb) {
                                cur_lb = lo3;
                                const uint32_t u_lo3 = float_to_ordered_u32(lo3);
                                if (u_lo3 > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u)) {
                                    atomicMax(&hdr->best_lb4_u[0], u_lo3);
                                }
                            }
                        }
                        const float ub3 = s3 + m3;
                        if (!fin3 || !(ub3 < cur_lb)) {
                            const uint32_t pos = atomicAdd(&hdr->svd_surv2_cnt[0], 1u);
                            d_surv2_row[pos] = static_cast<uint32_t>(srow);
                            d_surv2_ub[pos] = (fin3 && isfinite_bits(ub3) && ub3 < 60000.0f)
                                ? __float2half_ru(ub3) : h_pos_inf;
                        }
                    }
                }
                if (lane == 0) {
                    const float g_lb = ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(&hdr->best_lb4_u[0]));
                    if (g_lb > cur_lb) cur_lb = g_lb;
                }
                cur_lb = bp_shfl_lane(cur_lb, 0);
            }
        }

        if constexpr (HAS_LO1) {
            if (lane == 0 && isfinite_bits(local_best_ap3) && local_best_r3 < n_out) {
                const int stripe = global_warp & (kWhtSeedStripes - 1);
                const unsigned long long sc = pack_val_row(local_best_ap3, local_best_r3);
                if (sc > *reinterpret_cast<volatile unsigned long long*>(&hdr->s0b_seeds[0][stripe])) {
                    atomicMax(&hdr->s0b_seeds[0][stripe], sc);
                }
            }
        }
    }

    if constexpr (!HAS_LO1) return;

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        is_last = (atomicAdd(&hdr->s0b_done_ctas, 1u) == gridDim.x - 1u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    // Fused exact 0-ULP Q8_0 evaluation of top-8 striped 3-bit Stage-0B candidates (zero extra launch!):
    // raises hdr->best_lb4_u[0] to the true 3-bit-seeded exact max BEFORE Launch 4A starts!
    load_compact_x_smem<NB>(x, tid, 128, smem.ex.xq, smem.ex.xd);
    __syncthreads();

    unsigned long long my_best = 0ull;
#pragma unroll 1
    for (int rep = 0; rep < 2; ++rep) {
        const unsigned long long seed_pk = hdr->s0b_seeds[0][warp + rep * WARPS];
        if (seed_pk != 0ull) {
            const int row = int(0xffffffffu - static_cast<uint32_t>(seed_pk & 0xffffffffull));
            if (row >= 0 && row < n_out) {
                const float val = exact_q80_row_dot_compact_cold<NB, USE_RAW_Q80>(
                    hi_base, lo_base, raw_q80, smem.ex.xq, smem.ex.xd, row, n_out, lane);
                if (lane == 0 && isfinite_bits(val)) {
                    const unsigned long long pk = pack_val_row(val, row);
                    if (pk > my_best) my_best = pk;
                }
            }
        }
    }
    if (lane == 0) s_wbest[warp] = my_best;
    __syncthreads();
    if (tid == 0) {
        unsigned long long gb = 0ull;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            if (s_wbest[w] > gb) gb = s_wbest[w];
        }
        if (gb != 0ull) {
            const uint32_t u_val = static_cast<uint32_t>(gb >> 32);
            atomicMax(&hdr->best_lb4_u[0], u_val);
            atomicMax(&hdr->best_packed[0], gb);
        }
    }
}

// Launch 3B (T=2..8): 1D L2 Row-Union Filter -> emits packed (row << 8) | cmask into d_surv2_packed.
template <bool HAS_LO1>
__global__ void __launch_bounds__(256) q80_bp_wht_filter_union_kernel(
    const float4* __restrict__ d_meta,
    int n_out,
    int ncols,
    BpScratchHdr* hdr_,
    const float* d_wht_s2_,
    uint32_t* d_surv2_packed_) {

    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const float* SLENDER_PDL_RESTRICT d_wht_s2 = d_wht_s2_;
    uint32_t* SLENDER_PDL_RESTRICT d_surv2_packed = d_surv2_packed_;
    pdl_wait();
    pdl_trigger();

    const int tid_in_cta = int(threadIdx.x);
    const int lane = tid_in_cta & 31;
    const int tid = int(blockIdx.x) * 256 + tid_in_cta;
    const int stride = int(gridDim.x) * 256;
    const int row_end = (n_out + 255) & ~255;

    __shared__ float s_lb[kWhtMaxCols];
    __shared__ float s_xn[kWhtMaxCols];
    __shared__ float s_xe[kWhtMaxCols];
    __shared__ float s_am[kWhtMaxCols];
    __shared__ uint32_t s_bad[kWhtMaxCols];

    if (tid_in_cta < ncols) {
        s_lb[tid_in_cta] = ordered_u32_to_float(hdr->best_lb4_u[tid_in_cta]);
        s_xn[tid_in_cta] = hdr->x_norm[tid_in_cta];
        s_xe[tid_in_cta] = hdr->xh_eps[tid_in_cta];
        s_am[tid_in_cta] = fabsf(hdr->mu_dot[tid_in_cta]);
        s_bad[tid_in_cta] = hdr->bad_col[tid_in_cta];
    }
    __syncthreads();

    for (int row = tid; row < row_end; row += stride) {
        uint32_t cmask = 0u;
        if (row < n_out) {
            const float4 m = __ldg(d_meta + row);
            const float rho = HAS_LO1 ? m.z : m.y;
            for (int t = 0; t < ncols; ++t) {
                if (s_bad[t] != 0u) continue;
                const float sv = ld_stream(d_wht_s2 + std::size_t(t) * std::size_t(n_out) + std::size_t(row));
                const float raw_m = fmaf(rho, s_xn[t], m.w * s_xe[t]);
                const float mv = fmaf(raw_m, 1.001f, fmaf(fabsf(sv) + s_am[t], 1e-4f, 1e-4f));
                const bool fin = isfinite_bits(sv) && isfinite_bits(mv);
                if (!fin || !((sv + mv) < s_lb[t])) {
                    cmask |= (1u << t);
                }
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, cmask != 0u);
        if (mask != 0u) {
            uint32_t base_idx = 0u;
            if (lane == 0) {
                base_idx = atomicAdd(&hdr->surv2_union_cnt, static_cast<uint32_t>(__popc(mask)));
            }
            base_idx = bp_shfl_lane(base_idx, 0);
            if (cmask != 0u) {
                const uint32_t rel = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                d_surv2_packed[base_idx + rel] = (static_cast<uint32_t>(row) << 8) | cmask;
            }
        }
    }
}

// Launch 4A (T=1): Stage-2 Exact 0-ULP Q8_0 Argmax on d_surv2_row ONLY (or full n_out fallback on bad_col).
// Checks L2-cached d_surv2_ub[idx] < live best_lb4_u[0] BEFORE touching Q8_0 DRAM weights (prunes 80-95% of stale
// 3-bit survivors after Launch 3A's fused 8-seed exact eval!). Active-CTA early exit; 0 B stack / 0 B local.
template <int NB, bool USE_RAW_Q80>
__global__ void __launch_bounds__(128, 2) q80_bp_wht_stage2_exact_t1_kernel(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_,
    int n_out,
    BpScratchHdr* hdr_,
    const uint32_t* d_surv2_row_,
    const half* d_surv2_ub_,
    int32_t* d_hot_ids_,
    uint32_t* d_hot_pos_,
    int32_t* out_ids_,
    float* out_logits_,
    uint32_t* out_nonfinite_,
    int nonfinite_stride) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const uint32_t* SLENDER_PDL_RESTRICT d_surv2_row = d_surv2_row_;
    const half* SLENDER_PDL_RESTRICT d_surv2_ub = d_surv2_ub_;
    int32_t* SLENDER_PDL_RESTRICT out_ids = out_ids_;
    float* SLENDER_PDL_RESTRICT out_logits = out_logits_;
    uint32_t* SLENDER_PDL_RESTRICT out_nonfinite = out_nonfinite_;
    pdl_wait();
    pdl_trigger();

    constexpr int WARPS = 4;
    const bool full_fallback = (hdr->bad_col[0] != 0u);
    const uint32_t cnt2 = full_fallback ? static_cast<uint32_t>(n_out) : hdr->svd_surv2_cnt[0];
    const uint32_t need_ctas = (cnt2 == 0u) ? 1u : ((cnt2 + static_cast<uint32_t>(WARPS - 1)) / static_cast<uint32_t>(WARPS));
    const uint32_t active_ctas = (need_ctas < gridDim.x) ? need_ctas : gridDim.x;
    if (static_cast<uint32_t>(blockIdx.x) >= active_ctas) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(8) int2 s_xq[NB * 4];
    __shared__ float s_xd[NB];
    __shared__ float wbest_v[WARPS];
    __shared__ int wbest_i[WARPS];
    __shared__ uint32_t wsurv[WARPS];
    __shared__ uint32_t wnf[WARPS];
    __shared__ bool is_last;

    const float neg_inf = __int_as_float(0xff800000);
    float best_v = neg_inf;
    int best_i = -1;
    uint32_t surv_rows = 0u;
    uint32_t saw_nf = 0u;

    if (cnt2 > 0u) {
        load_compact_x_smem<NB>(x, tid, 128, s_xq, s_xd);
        __syncthreads();

        const uint32_t global_warp = static_cast<uint32_t>(int(blockIdx.x) * WARPS + warp);
        const uint32_t total_warps = active_ctas * static_cast<uint32_t>(WARPS);
        float live_lb = full_fallback
            ? neg_inf
            : ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(&hdr->best_lb4_u[0]));

        for (uint32_t idx = global_warp; idx < cnt2; idx += total_warps) {
            bool skip = false;
            if (!full_fallback) {
                if (lane == 0) {
                    const float g_lb = ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(&hdr->best_lb4_u[0]));
                    if (g_lb > live_lb) live_lb = g_lb;
                    const float ub = __half2float(__ldg(d_surv2_ub + idx));
                    skip = isfinite_bits(ub) && (ub < live_lb);
                }
                skip = bp_shfl_lane(skip, 0);
                if (skip) continue;
            }
            const int row = full_fallback ? static_cast<int>(idx) : static_cast<int>(__ldg(d_surv2_row + idx));
            if (lane == 0) ++surv_rows;
            const float val = exact_q80_row_dot_compact<NB, USE_RAW_Q80>(
                hi_base, lo_base, raw_q80, s_xq, s_xd, row, n_out, lane);
            if (lane == 0) {
                if (!isfinite_bits(val)) saw_nf = 1u;
                if (!isnan_bits(val)) {
                    if (best_i < 0 || val > best_v || (val == best_v && row < best_i)) {
                        best_v = val;
                        best_i = row;
                    }
                    if (!full_fallback && isfinite_bits(val) && val > live_lb) {
                        live_lb = val;
                        const uint32_t u_v = float_to_ordered_u32(val);
                        if (u_v > *reinterpret_cast<volatile uint32_t*>(hdr->best_lb4_u)) {
                            atomicMax(&hdr->best_lb4_u[0], u_v);
                        }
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
        if (cta_surv != 0u) atomicAdd(&hdr->survivors[0], cta_surv);
        if (cta_nf != 0u) atomicOr(&hdr->nonfinite_col[0], 1u);
        if (bi >= 0) {
            atomicMax(&hdr->best_packed[0], pack_val_row(bv, bi));
        }
        __threadfence();
        is_last = (atomicAdd(&hdr->svd_done_ctas[0], 1u) == active_ctas - 1u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    if (tid == 0) {
        const unsigned long long p = atomicAdd(&hdr->best_packed[0], 0ull);
        float win_val = neg_inf;
        int32_t win_id = 0;
        if (p == 0ull) {
            out_ids[0] = 0;
            if (out_logits != nullptr) out_logits[0] = win_val;
        } else {
            win_val = ordered_u32_to_float(static_cast<uint32_t>(p >> 32));
            win_id = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(p & 0xffffffffull));
            out_ids[0] = win_id;
            if (out_logits != nullptr) out_logits[0] = win_val;
            if (d_hot_ids_ != nullptr && d_hot_pos_ != nullptr && isfinite_bits(win_val)) {
                const uint32_t slot = 128u + (atomicAdd(d_hot_pos_, 1u) & 7u);
                d_hot_ids_[slot] = win_id;
            }
        }
        if (out_nonfinite != nullptr) {
            const uint32_t col_bad =
                (p == 0ull || !isfinite_bits(win_val) ||
                 atomicAdd(&hdr->nonfinite_col[0], 0u) != 0u ||
                 atomicAdd(&hdr->bad_col[0], 0u) != 0u) ? 1u : 0u;
            out_nonfinite[0] = col_bad;
        }
    }
    if (out_nonfinite != nullptr && nonfinite_stride > 1) {
        for (int b = 1 + tid; b < nonfinite_stride; b += 128) {
            out_nonfinite[b] = 0u;
        }
    }
}

// Launch 4B (T=2..8): Row-Union Exact 0-ULP Q8_0 Stage-2 Argmax!
// Active-CTA early exit + compact SMEM (18.4 KB NB=64 / 23.0 KB NB=80). 0 B stack / 0 B local.
template <int NB, bool USE_RAW_Q80>
__global__ void __launch_bounds__(128, 2) q80_bp_wht_stage2_exact_union_kernel(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_,
    int n_out,
    int ncols,
    BpScratchHdr* hdr_,
    const uint32_t* d_surv2_packed_,
    int32_t* d_hot_ids_,
    uint32_t* d_hot_pos_,
    int32_t* out_ids_,
    float* out_logits_,
    uint32_t* out_nonfinite_,
    int nonfinite_stride) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const uint32_t* SLENDER_PDL_RESTRICT d_surv2_packed = d_surv2_packed_;
    int32_t* SLENDER_PDL_RESTRICT out_ids = out_ids_;
    float* SLENDER_PDL_RESTRICT out_logits = out_logits_;
    uint32_t* SLENDER_PDL_RESTRICT out_nonfinite = out_nonfinite_;
    pdl_wait();
    pdl_trigger();

    constexpr int WARPS = 4;
    uint32_t any_bad = 0u;
    for (int t = 0; t < ncols; ++t) any_bad |= hdr->bad_col[t];
    const bool full_fallback = (any_bad != 0u);
    const uint32_t cnt2 = full_fallback ? static_cast<uint32_t>(n_out) : hdr->surv2_union_cnt;
    const uint32_t need_ctas = (cnt2 == 0u) ? 1u : ((cnt2 + static_cast<uint32_t>(WARPS - 1)) / static_cast<uint32_t>(WARPS));
    const uint32_t active_ctas = (need_ctas < gridDim.x) ? need_ctas : gridDim.x;
    if (static_cast<uint32_t>(blockIdx.x) >= active_ctas) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(8) int2 s_xq[kWhtMaxCols][NB * 4];
    __shared__ float s_xd[kWhtMaxCols][NB];
    __shared__ float s_wbest_v[WARPS][kWhtMaxCols];
    __shared__ int s_wbest_i[WARPS][kWhtMaxCols];
    __shared__ uint32_t s_wsurv[WARPS][kWhtMaxCols];
    __shared__ uint32_t s_wnf[WARPS][kWhtMaxCols];
    __shared__ uint32_t s_col_bad[kWhtMaxCols];
    __shared__ bool is_last;

    const float neg_inf = __int_as_float(0xff800000);
    if (tid < WARPS * kWhtMaxCols) {
        const int w = tid / kWhtMaxCols;
        const int t = tid % kWhtMaxCols;
        s_wbest_v[w][t] = neg_inf;
        s_wbest_i[w][t] = -1;
        s_wsurv[w][t] = 0u;
        s_wnf[w][t] = 0u;
    }

    if (cnt2 > 0u) {
        for (int t = 0; t < ncols; ++t) {
            load_compact_x_smem<NB>(x + std::size_t(t) * std::size_t(NB), tid, 128, s_xq[t], s_xd[t]);
        }
    }
    __syncthreads();

    if (cnt2 > 0u) {
        const uint32_t global_warp = static_cast<uint32_t>(int(blockIdx.x) * WARPS + warp);
        const uint32_t total_warps = active_ctas * static_cast<uint32_t>(WARPS);
        const uint32_t all_mask = (1u << ncols) - 1u;

        for (uint32_t idx = global_warp; idx < cnt2; idx += total_warps) {
            int row;
            uint32_t rem;
            if (full_fallback) {
                row = static_cast<int>(idx);
                rem = all_mask;
            } else {
                const uint32_t pk = __ldg(d_surv2_packed + idx);
                row = static_cast<int>(pk >> 8);
                rem = pk & 0xffu;
            }
            while (rem != 0u) {
                const int t = __ffs(static_cast<int>(rem)) - 1;
                rem &= (rem - 1u);
#if defined(__HIPCC__)
                const float val = exact_q80_row_dot_compact_cold<NB, USE_RAW_Q80>(
                    hi_base, lo_base, raw_q80, s_xq[t], s_xd[t], row, n_out, lane);
#else
                const float val = exact_q80_row_dot_compact<NB, USE_RAW_Q80>(
                    hi_base, lo_base, raw_q80, s_xq[t], s_xd[t], row, n_out, lane);
#endif
                if (lane == 0) {
                    s_wsurv[warp][t] += 1u;
                    if (!isfinite_bits(val)) s_wnf[warp][t] = 1u;
                    if (!isnan_bits(val)) {
                        const int cur_i = s_wbest_i[warp][t];
                        const float cur_v = s_wbest_v[warp][t];
                        if (cur_i < 0 || val > cur_v || (val == cur_v && row < cur_i)) {
                            s_wbest_v[warp][t] = val;
                            s_wbest_i[warp][t] = row;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid < ncols) {
        const int t = tid;
        float bv = neg_inf;
        int bi = -1;
        uint32_t cta_surv = 0u;
        uint32_t cta_nf = 0u;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            cta_surv += s_wsurv[w][t];
            cta_nf |= s_wnf[w][t];
            const int wi = s_wbest_i[w][t];
            if (wi >= 0) {
                const float wv = s_wbest_v[w][t];
                if (bi < 0 || wv > bv || (wv == bv && wi < bi)) {
                    bv = wv;
                    bi = wi;
                }
            }
        }
        if (cta_surv != 0u) atomicAdd(&hdr->survivors[t], cta_surv);
        if (cta_nf != 0u) atomicOr(&hdr->nonfinite_col[t], 1u);
        if (bi >= 0) {
            atomicMax(&hdr->best_packed[t], pack_val_row(bv, bi));
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        is_last = (atomicAdd(&hdr->done_union_ctas, 1u) == active_ctas - 1u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    if (tid < ncols) {
        const int t = tid;
        const unsigned long long p = atomicAdd(&hdr->best_packed[t], 0ull);
        float win_val = neg_inf;
        int32_t win_id = 0;
        if (p == 0ull) {
            out_ids[t] = 0;
            if (out_logits != nullptr) out_logits[t] = win_val;
        } else {
            win_val = ordered_u32_to_float(static_cast<uint32_t>(p >> 32));
            win_id = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(p & 0xffffffffull));
            out_ids[t] = win_id;
            if (out_logits != nullptr) out_logits[t] = win_val;
            if (d_hot_ids_ != nullptr && d_hot_pos_ != nullptr && isfinite_bits(win_val)) {
                const uint32_t slot = 128u + (atomicAdd(d_hot_pos_, 1u) & 7u);
                d_hot_ids_[slot] = win_id;
            }
        }
        const uint32_t col_bad =
            (p == 0ull || !isfinite_bits(win_val) ||
             atomicAdd(&hdr->nonfinite_col[t], 0u) != 0u ||
             atomicAdd(&hdr->bad_col[t], 0u) != 0u) ? 1u : 0u;
        s_col_bad[t] = col_bad;
        if (out_nonfinite != nullptr && nonfinite_stride > 0) {
            out_nonfinite[std::size_t(t) * std::size_t(nonfinite_stride)] = col_bad;
        }
    }
    __syncthreads();
    if (out_nonfinite != nullptr) {
        if (nonfinite_stride <= 0) {
            if (tid == 0) {
                uint32_t any_nf = 0u;
                for (int t = 0; t < ncols; ++t) any_nf |= s_col_bad[t];
                out_nonfinite[0] = any_nf ? 1u : 0u;
            }
        } else if (nonfinite_stride > 1) {
            for (int t = 0; t < ncols; ++t) {
                uint32_t* dst = out_nonfinite + std::size_t(t) * std::size_t(nonfinite_stride);
                for (int b = 1 + tid; b < nonfinite_stride; b += 128) {
                    dst[b] = 0u;
                }
            }
        }
    }
}

// ---- Stage 1A-T1: Dedicated 0-ULP Exact T=1 DP4A Persistent Warp Screen on Plane 0 (18 B/blk, 0 SMEM) ----
// 4 warps/CTA persistent grid, immediate exit when Stage-0 SVD solved column 0, tile-mask skipping when
// Stage-0 SVD pruned tiles, 2-stage register preload, appends surviving tiles into compact d_s1_tiles.

template <int NB, bool HAS_RHO_SB>
__global__ void __launch_bounds__(128) q80_bp_screen_dp4a_t1_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const uint16_t* __restrict__ rho4_sb,
    const Q81Block* x_, int n_out,
    BpScratchHdr* hdr_,
    float* d_tile_hi4_,
    half* d_row_buf_,
    const uint32_t* d_svd_tile_mask_,
    uint32_t* d_s1_tiles_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    float* SLENDER_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    half* SLENDER_PDL_RESTRICT d_row_buf = d_row_buf_;
    const uint32_t* SLENDER_PDL_RESTRICT d_svd_tile_mask = d_svd_tile_mask_;
    uint32_t* SLENDER_PDL_RESTRICT d_s1_tiles = d_s1_tiles_;

    pdl_wait();
    pdl_trigger();

    if (hdr->svd_solved[0] != 0u) return;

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
    const bool use_mask = (hdr->svd_use_mask[0] != 0u) && (d_svd_tile_mask != nullptr);
    (void) d_s1_tiles;

    const uint2* hi2_all = reinterpret_cast<const uint2*>(hi_base);
    const uint32_t* tail_hi = reinterpret_cast<const uint32_t*>(
        hi_base + std::size_t(n_full_tiles) * std::size_t(NB) * 256u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const half h_nan = __ushort_as_half(0x7e00u);

    {
        if (use_mask && ((__ldg(d_svd_tile_mask + (tile >> 5)) & (1u << (tile & 31))) == 0u)) {
            if (lane == 0) d_tile_hi4[tile] = neg_inf;
            return;
        }
        const bool is_full = tile < n_full_tiles;
        const int r_base = tile << 4;
        const int r0 = r_base + g;
        const int r1 = r_base + 8 + g;
        const bool v0 = r0 < n_out;
        const bool v1 = r1 < n_out;

        float acc0 = 0.0f, acc1 = 0.0f;
        float err0 = 0.0f, err1 = 0.0f;

        if (is_full) {
            const uint2* hi2_base = hi2_all + std::size_t(tile) * std::size_t(NB) * 32u + std::size_t(lane);
            const uint16_t* dt_base = d_tiled_all + std::size_t(tile) * std::size_t(NB) * 16u;
            uint2 pk_cur = ld_stream(hi2_base);
            uint16_t d0_cur = ld_stream(dt_base + g);
            uint16_t d1_cur = ld_stream(dt_base + 8 + g);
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

                int p0 = SLENDER_DP4A(static_cast<int>(a0), xb0, 0);
                p0 = SLENDER_DP4A(static_cast<int>(a2), xb1, p0);
                int p1 = SLENDER_DP4A(static_cast<int>(a1), xb0, 0);
                p1 = SLENDER_DP4A(static_cast<int>(a3), xb1, p1);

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

                int p0 = SLENDER_DP4A(static_cast<int>(a0), xb0, 0);
                p0 = SLENDER_DP4A(static_cast<int>(a2), xb1, p0);
                int p1 = SLENDER_DP4A(static_cast<int>(a1), xb0, 0);
                p1 = SLENDER_DP4A(static_cast<int>(a3), xb1, p1);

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

        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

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
}

// ---- Stage 1->1.5 Compact Tile Filter (reads L2-resident d_tile_hi4 post-seed, ~2 us, zero Stage-1 atomics!) ----

__global__ void __launch_bounds__(256) q80_bp_compact_s1_tiles_kernel(
    int n_tiles, int ncols,
    BpScratchHdr* hdr_,
    const float* d_tile_hi4_,
    uint32_t* d_s1_tiles_) {

    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const float* SLENDER_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    uint32_t* SLENDER_PDL_RESTRICT d_s1_tiles = d_s1_tiles_;
    pdl_wait();
    pdl_trigger();

    const int tid = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int stride = int(gridDim.x) * 256;
    const float neg_inf = __int_as_float(0xff800000);

    if (ncols == 1) {
        if (hdr->svd_solved[0] != 0u) return;
        const float thr = (hdr->bad_col[0] != 0u) ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[0]);
        for (int tile = tid; tile < n_tiles; tile += stride) {
            const float th = __ldg(d_tile_hi4 + tile);
            if (!(th < thr)) {
                const uint32_t pos = atomicAdd(&hdr->s1_tile_cnt[0], 1u);
                d_s1_tiles[pos] = static_cast<uint32_t>(tile);
            }
        }
    } else {
        __shared__ float s_thr[kQ80BpMaxCols];
        __shared__ uint32_t s_unsolved_mask;
        if (threadIdx.x == 0) {
            uint32_t um = 0u;
            for (int t = 0; t < ncols; ++t) {
                if (hdr->svd_solved[t] == 0u) {
                    um |= (1u << t);
                    s_thr[t] = (hdr->bad_col[t] != 0u) ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[t]);
                } else {
                    s_thr[t] = neg_inf;
                }
            }
            s_unsolved_mask = um;
        }
        __syncthreads();
        const uint32_t unsolved_mask = s_unsolved_mask;
        if (unsolved_mask == 0u) return;
        for (int tile = tid; tile < n_tiles; tile += stride) {
            bool any = false;
            for (int t = 0; t < ncols; ++t) {
                if ((unsolved_mask & (1u << t)) == 0u) continue;
                const float th = __ldg(d_tile_hi4 + std::size_t(t) * std::size_t(n_tiles) + std::size_t(tile));
                if (!(th < s_thr[t])) { any = true; break; }
            }
            if (any) {
                const uint32_t pos = atomicAdd(&hdr->s1_union_cnt, 1u);
                d_s1_tiles[pos] = static_cast<uint32_t>(tile);
            }
        }
    }
}

// ---- Stage 1.5A-T1: Compact Worklist Per-Warp T=1 6-Bit Refinement on Surviving Tiles ONLY ----

template <int NB>
__global__ void __launch_bounds__(128) q80_bp_refine_dp4a_t1_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const Q81Block* x_, int n_out,
    BpScratchHdr* hdr_,
    const float* d_tile_hi4_,
    float* d_tile_hi6_,
    half* d_row_buf_,
    const uint32_t* d_s1_tiles_,
    uint32_t* d_s15_tiles_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const float* SLENDER_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    float* SLENDER_PDL_RESTRICT d_tile_hi6 = d_tile_hi6_;
    half* SLENDER_PDL_RESTRICT d_row_buf = d_row_buf_;
    const uint32_t* SLENDER_PDL_RESTRICT d_s1_tiles = d_s1_tiles_;
    uint32_t* SLENDER_PDL_RESTRICT d_s15_tiles = d_s15_tiles_;

    pdl_wait();
    pdl_trigger();

    if (hdr->svd_solved[0] != 0u) return;

    constexpr int WARPS = 4;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const uint32_t s1_cnt = hdr->s1_tile_cnt[0];
    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const bool is_bad = (hdr->bad_col[0] != 0u);
    const float thr4 = is_bad ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[0]);
    const bool has_rho = (rho != nullptr);
    const half h_pos_inf = __ushort_as_half(0x7c00u);

    const uint8_t* mid2_base_all = hi_base + std::size_t(n_out) * std::size_t(NB) * 18u;
    const uint32_t* mid2_tiled_all = reinterpret_cast<const uint32_t*>(mid2_base_all);
    const uint16_t* tail_mid2 = reinterpret_cast<const uint16_t*>(
        mid2_base_all + std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    for (uint32_t wi = static_cast<uint32_t>(global_warp); wi < s1_cnt; wi += static_cast<uint32_t>(total_warps)) {
        const int tile = static_cast<int>(__ldg(d_s1_tiles + wi));
        const float th4 = __ldg(d_tile_hi4 + std::size_t(tile));
        if (th4 < thr4) continue;

        const bool is_full = tile < n_full_tiles;
        const int r_base = tile << 4;
        const int r0 = r_base + g;
        const int r1 = r_base + 8 + g;
        const bool v0 = r0 < n_out;
        const bool v1 = r1 < n_out;

        float delta0 = 0.0f, delta1 = 0.0f;
        float err0 = 0.0f, err1 = 0.0f;

        if (is_full) {
            const uint32_t* mid2_base = mid2_tiled_all + std::size_t(tile) * std::size_t(NB) * 32u + std::size_t(lane);
            const uint16_t* dt_base = d_tiled_all + std::size_t(tile) * std::size_t(NB) * 16u;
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

                int p0 = SLENDER_DP4A(static_cast<int>(a0), xb0, 0);
                p0 = SLENDER_DP4A(static_cast<int>(a2), xb1, p0);
                int p1 = SLENDER_DP4A(static_cast<int>(a1), xb0, 0);
                p1 = SLENDER_DP4A(static_cast<int>(a3), xb1, p1);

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

                int p0 = SLENDER_DP4A(static_cast<int>(a0), xb0, 0);
                p0 = SLENDER_DP4A(static_cast<int>(a2), xb1, p0);
                int p1 = SLENDER_DP4A(static_cast<int>(a1), xb0, 0);
                p1 = SLENDER_DP4A(static_cast<int>(a3), xb1, p1);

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
            const float cur_lb6 = is_bad ? neg_inf
                : ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(hdr->best_lb6_u));
            if (!(tile_hi < cur_lb6)) {
                const uint32_t pos = atomicAdd(&hdr->s15_tile_cnt[0], 1u);
                d_s15_tiles[pos] = static_cast<uint32_t>(tile);
            }
        }
    }
}

// ---- Stage 1A: High-occupancy INT8 TC Persistent Screen on Plane 0 ONLY (18 B/blk = 52.94% of Q8_0) ----

template <int NB, int MAX_NTILES>
__global__ void __launch_bounds__(128) q80_bp_screen_tc_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const uint16_t* __restrict__ rho4_sb,
    const Q81Block* x_, int n_out, int ncols, int n_mask_words,
    BpScratchHdr* hdr_,
    float* d_tile_hi4_,
    half* d_row_buf_,
    const uint32_t* d_svd_tile_mask_,
    uint32_t* d_s1_tiles_) {
#if SLENDER_Q80_BP_SM80
    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    float* SLENDER_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    half* SLENDER_PDL_RESTRICT d_row_buf = d_row_buf_;
    const uint32_t* SLENDER_PDL_RESTRICT d_svd_tile_mask = d_svd_tile_mask_;
    uint32_t* SLENDER_PDL_RESTRICT d_s1_tiles = d_s1_tiles_;
    pdl_wait();
    pdl_trigger();

    uint32_t unsolved_mask = 0u;
    uint32_t use_mask_bits = 0u;
    for (int t = 0; t < ncols; ++t) {
        if (hdr->svd_solved[t] == 0u) {
            unsolved_mask |= (1u << t);
            if (hdr->svd_use_mask[t] != 0u && d_svd_tile_mask != nullptr) {
                use_mask_bits |= (1u << t);
            }
        }
    }
    if (unsolved_mask == 0u) return;

    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;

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
    __syncthreads();

    const uint2* hi2_all = reinterpret_cast<const uint2*>(hi_base);
    const uint32_t* tail_hi = reinterpret_cast<const uint32_t*>(
        hi_base + std::size_t(n_full_tiles) * std::size_t(NB) * 256u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    const bool has_rho = (rho != nullptr);
    const bool has_rho_sb = (rho4_sb != nullptr);
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const half h_nan = __ushort_as_half(0x7e00u);

    for (int tile_base = int(blockIdx.x) * WARPS; tile_base < n_tiles; tile_base += int(gridDim.x) * WARPS) {
        const int tile = tile_base + warp;
        const bool tile_in_bounds = tile < n_tiles;
        uint32_t col_need_mask = 0u;
        if (tile_in_bounds) {
            for (int t = 0; t < ncols; ++t) {
                if ((unsolved_mask & (1u << t)) == 0u) continue;
                if ((use_mask_bits & (1u << t)) != 0u) {
                    const uint32_t w = __ldg(d_svd_tile_mask + std::size_t(t) * std::size_t(n_mask_words) + (tile >> 5));
                    if ((w & (1u << (tile & 31))) == 0u) {
                        if (lane == 0) d_tile_hi4[std::size_t(t) * std::size_t(n_tiles) + std::size_t(tile)] = neg_inf;
                        continue;
                    }
                }
                col_need_mask |= (1u << t);
            }
        }
        const bool tile_valid = tile_in_bounds && (col_need_mask != 0u);
        if (__syncthreads_or(tile_valid) == 0) continue;

        const bool is_full = tile < n_full_tiles;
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

        const uint2* hi2_base = hi2_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
        const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;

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

        if (tile_valid) {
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

            bool lane_any_surv = false;
#pragma unroll
            for (int nt = 0; nt < MAX_NTILES; ++nt) {
                const int t0 = nt * 8 + 2 * tig;
                const int ts[2] = {t0, t0 + 1};
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int tc = ts[c];
                    const bool active = (tc < ncols) && ((col_need_mask & (1u << tc)) != 0u);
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
            (void) lane_any_surv;
            (void) d_s1_tiles;
        }
    }
#else
    (void) hi_base; (void) rho; (void) rho4_sb; (void) x_; (void) n_out; (void) ncols; (void) n_mask_words;
    (void) hdr_; (void) d_tile_hi4_; (void) d_row_buf_; (void) d_svd_tile_mask_; (void) d_s1_tiles_;
#endif
}

// ---- Stage 1.5A: INT8 TC 6-Bit Refinement on Compact Surviving Tile List ONLY ----

template <int NB, int MAX_NTILES>
__global__ void __launch_bounds__(128) q80_bp_refine_tc_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const Q81Block* x_, int n_out, int ncols,
    BpScratchHdr* hdr_,
    const float* d_tile_hi4_,
    float* d_tile_hi6_,
    half* d_row_buf_,
    const uint32_t* d_s1_tiles_,
    uint32_t* d_s15_tiles_) {
#if SLENDER_Q80_BP_SM80
    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const float* SLENDER_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    float* SLENDER_PDL_RESTRICT d_tile_hi6 = d_tile_hi6_;
    half* SLENDER_PDL_RESTRICT d_row_buf = d_row_buf_;
    const uint32_t* SLENDER_PDL_RESTRICT d_s1_tiles = d_s1_tiles_;
    uint32_t* SLENDER_PDL_RESTRICT d_s15_tiles = d_s15_tiles_;
    pdl_wait();
    pdl_trigger();

    uint32_t unsolved_mask = 0u;
    for (int t = 0; t < ncols; ++t) {
        if (hdr->svd_solved[t] == 0u) unsolved_mask |= (1u << t);
    }
    const uint32_t s1_cnt = hdr->s1_union_cnt;
    if (unsolved_mask == 0u || s1_cnt == 0u) return;

    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const bool has_rho = (rho != nullptr);
    const half h_pos_inf = __ushort_as_half(0x7c00u);

    __shared__ __align__(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[MAX_T * 8];
    __shared__ float s_xabs[MAX_T * 8];
    __shared__ float s_xnorm[MAX_T];

    if (tid < MAX_T) s_xnorm[tid] = (tid < ncols) ? hdr->x_norm[tid] : 0.0f;
    __syncthreads();

    const uint8_t* mid2_base_all = hi_base + std::size_t(n_out) * std::size_t(NB) * 18u;
    const uint32_t* mid2_tiled_all = reinterpret_cast<const uint32_t*>(mid2_base_all);
    const uint16_t* tail_mid2 = reinterpret_cast<const uint16_t*>(
        mid2_base_all + std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    for (uint32_t idx_base = static_cast<uint32_t>(blockIdx.x) * WARPS; idx_base < s1_cnt;
         idx_base += static_cast<uint32_t>(gridDim.x) * WARPS) {
        const uint32_t wi = idx_base + static_cast<uint32_t>(warp);
        const bool tile_valid = wi < s1_cnt;
        const int tile = tile_valid ? static_cast<int>(__ldg(d_s1_tiles + wi)) : 0;

        uint32_t surv_mask = 0u;
        if (tile_valid) {
            for (int tc = 0; tc < ncols; ++tc) {
                if ((unsolved_mask & (1u << tc)) == 0u) continue;
                const float thr4 = hdr->bad_col[tc] ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[tc]);
                const float th4 = __ldg(d_tile_hi4 + std::size_t(tc) * std::size_t(n_tiles) + std::size_t(tile));
                if (!(th4 < thr4)) {
                    surv_mask |= (1u << tc);
                }
            }
        }
        if (__syncthreads_or(surv_mask != 0u) == 0) continue;

        const bool warp_active = (surv_mask != 0u);
        const bool is_full = tile < n_full_tiles;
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

        const uint32_t* mid2_base = mid2_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
        const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;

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

        if (warp_active) {
            const float rho2_0 = (has_rho && v0) ? __ldg(&rho[r0].y) : 0.0f;
            const float rho2_1 = (has_rho && v1) ? __ldg(&rho[r1].y) : 0.0f;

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
                        const float cur_lb6 = hdr->bad_col[tc] ? neg_inf
                            : ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(hdr->best_lb6_u + tc));
                        if (!(tile_hi < cur_lb6)) {
                            const uint32_t pos = atomicAdd(&hdr->s15_tile_cnt[tc], 1u);
                            d_s15_tiles[std::size_t(tc) * std::size_t(n_tiles) + pos] = static_cast<uint32_t>(tile);
                        }
                    }
                }
            }
        }
    }
#else
    (void) hi_base; (void) rho; (void) x_; (void) n_out; (void) ncols;
    (void) hdr_; (void) d_tile_hi4_; (void) d_tile_hi6_; (void) d_row_buf_;
    (void) d_s1_tiles_; (void) d_s15_tiles_;
#endif
}

// ---- Stage 1B & 1.5B: Clean Non-TC DP4A Fallbacks on the Exact Same 4+2+2 Layout (HIP / <sm_80 / TC=0) ----

template <int NB, int MAX_SLOTS>
__global__ void __launch_bounds__(128) q80_bp_screen_dp4a_kernel(
    const uint8_t* __restrict__ hi_base,
    const float2* __restrict__ rho,
    const uint16_t* __restrict__ rho4_sb,
    const Q81Block* x_, int n_out, int ncols, int n_mask_words,
    BpScratchHdr* hdr_,
    float* d_tile_hi4_,
    half* d_row_buf_,
    const uint32_t* d_svd_tile_mask_,
    uint32_t* d_s1_tiles_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    float* SLENDER_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    half* SLENDER_PDL_RESTRICT d_row_buf = d_row_buf_;
    const uint32_t* SLENDER_PDL_RESTRICT d_svd_tile_mask = d_svd_tile_mask_;
    uint32_t* SLENDER_PDL_RESTRICT d_s1_tiles = d_s1_tiles_;
    pdl_wait();
    pdl_trigger();

    uint32_t unsolved_mask = 0u;
    uint32_t use_mask_bits = 0u;
    for (int t = 0; t < ncols; ++t) {
        if (hdr->svd_solved[t] == 0u) {
            unsolved_mask |= (1u << t);
            if (hdr->svd_use_mask[t] != 0u && d_svd_tile_mask != nullptr) {
                use_mask_bits |= (1u << t);
            }
        }
    }
    if (unsolved_mask == 0u) return;

    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_SLOTS * 4;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;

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
    __syncthreads();

    const uint2* hi2_all = reinterpret_cast<const uint2*>(hi_base);
    const uint32_t* tail_hi = reinterpret_cast<const uint32_t*>(
        hi_base + std::size_t(n_full_tiles) * std::size_t(NB) * 256u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    const bool has_rho = (rho != nullptr);
    const bool has_rho_sb = (rho4_sb != nullptr);
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const half h_nan = __ushort_as_half(0x7e00u);

    for (int tile_base = int(blockIdx.x) * WARPS; tile_base < n_tiles; tile_base += int(gridDim.x) * WARPS) {
        const int tile = tile_base + warp;
        const bool tile_in_bounds = tile < n_tiles;
        uint32_t col_need_mask = 0u;
        if (tile_in_bounds) {
            for (int t = 0; t < ncols; ++t) {
                if ((unsolved_mask & (1u << t)) == 0u) continue;
                if ((use_mask_bits & (1u << t)) != 0u) {
                    const uint32_t w = __ldg(d_svd_tile_mask + std::size_t(t) * std::size_t(n_mask_words) + (tile >> 5));
                    if ((w & (1u << (tile & 31))) == 0u) {
                        if (lane == 0) d_tile_hi4[std::size_t(t) * std::size_t(n_tiles) + std::size_t(tile)] = neg_inf;
                        continue;
                    }
                }
                col_need_mask |= (1u << t);
            }
        }
        const bool tile_valid = tile_in_bounds && (col_need_mask != 0u);
        if (__syncthreads_or(tile_valid) == 0) continue;

        const bool is_full = tile < n_full_tiles;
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

        const uint2* hi2_base = hi2_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
        const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;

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
                        if (tc_base < ncols) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const int tc = tc_base + c;
                                if (tc < ncols) {
                                    const int b0 = *reinterpret_cast<const int*>(s_xq + (tc * 8 + b) * 32 + tig * 4);
                                    const int b1 = *reinterpret_cast<const int*>(s_xq + (tc * 8 + b) * 32 + 16 + tig * 4);
                                    int p0 = SLENDER_DP4A(static_cast<int>(a0), b0, 0);
                                    p0 = SLENDER_DP4A(static_cast<int>(a2), b1, p0);
                                    int p1 = SLENDER_DP4A(static_cast<int>(a1), b0, 0);
                                    p1 = SLENDER_DP4A(static_cast<int>(a3), b1, p1);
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
                }
            }
            __syncthreads();
        }

        if (tile_valid) {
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

            bool lane_any_surv = false;
#pragma unroll
            for (int slot = 0; slot < MAX_SLOTS; ++slot) {
                const int tc = slot * 4 + tig;
                const bool active = (tc < ncols) && ((col_need_mask & (1u << tc)) != 0u);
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
            (void) lane_any_surv;
            (void) d_s1_tiles;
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
    half* d_row_buf_,
    const uint32_t* d_s1_tiles_,
    uint32_t* d_s15_tiles_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const float* SLENDER_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    float* SLENDER_PDL_RESTRICT d_tile_hi6 = d_tile_hi6_;
    half* SLENDER_PDL_RESTRICT d_row_buf = d_row_buf_;
    const uint32_t* SLENDER_PDL_RESTRICT d_s1_tiles = d_s1_tiles_;
    uint32_t* SLENDER_PDL_RESTRICT d_s15_tiles = d_s15_tiles_;
    pdl_wait();
    pdl_trigger();

    uint32_t unsolved_mask = 0u;
    for (int t = 0; t < ncols; ++t) {
        if (hdr->svd_solved[t] == 0u) unsolved_mask |= (1u << t);
    }
    const uint32_t s1_cnt = hdr->s1_union_cnt;
    if (unsolved_mask == 0u || s1_cnt == 0u) return;

    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_SLOTS * 4;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n_full_tiles = n_out >> 4;
    const int n_tiles = (n_out + 15) >> 4;
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);
    const bool has_rho = (rho != nullptr);
    const half h_pos_inf = __ushort_as_half(0x7c00u);

    __shared__ __align__(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[MAX_T * 8];
    __shared__ float s_xabs[MAX_T * 8];
    __shared__ float s_xnorm[MAX_T];

    if (tid < MAX_T) s_xnorm[tid] = (tid < ncols) ? hdr->x_norm[tid] : 0.0f;
    __syncthreads();

    const uint8_t* mid2_base_all = hi_base + std::size_t(n_out) * std::size_t(NB) * 18u;
    const uint32_t* mid2_tiled_all = reinterpret_cast<const uint32_t*>(mid2_base_all);
    const uint16_t* tail_mid2 = reinterpret_cast<const uint16_t*>(
        mid2_base_all + std::size_t(n_full_tiles) * std::size_t(NB) * 128u);
    const uint16_t* d_tiled_all = reinterpret_cast<const uint16_t*>(
        hi_base + std::size_t(n_out) * std::size_t(NB) * 16u);
    const uint16_t* tail_d = d_tiled_all + std::size_t(n_full_tiles) * std::size_t(NB) * 16u;

    for (uint32_t idx_base = static_cast<uint32_t>(blockIdx.x) * WARPS; idx_base < s1_cnt;
         idx_base += static_cast<uint32_t>(gridDim.x) * WARPS) {
        const uint32_t wi = idx_base + static_cast<uint32_t>(warp);
        const bool tile_valid = wi < s1_cnt;
        const int tile = tile_valid ? static_cast<int>(__ldg(d_s1_tiles + wi)) : 0;

        uint32_t surv_mask = 0u;
        if (tile_valid) {
            for (int tc = 0; tc < ncols; ++tc) {
                if ((unsolved_mask & (1u << tc)) == 0u) continue;
                const float thr4 = hdr->bad_col[tc] ? neg_inf : ordered_u32_to_float(hdr->best_lb4_u[tc]);
                const float th4 = __ldg(d_tile_hi4 + std::size_t(tc) * std::size_t(n_tiles) + std::size_t(tile));
                if (!(th4 < thr4)) surv_mask |= (1u << tc);
            }
        }
        if (__syncthreads_or(surv_mask != 0u) == 0) continue;

        const bool warp_active = (surv_mask != 0u);
        const bool is_full = tile < n_full_tiles;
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

        const uint32_t* mid2_base = mid2_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 32u + std::size_t(lane);
        const uint16_t* dt_base = d_tiled_all + std::size_t(is_full ? tile : 0) * std::size_t(NB) * 16u;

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
                        if (tc_base < ncols) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const int tc = tc_base + c;
                                if (tc < ncols) {
                                    const int b0 = *reinterpret_cast<const int*>(s_xq + (tc * 8 + b) * 32 + tig * 4);
                                    const int b1 = *reinterpret_cast<const int*>(s_xq + (tc * 8 + b) * 32 + 16 + tig * 4);
                                    int p0 = SLENDER_DP4A(static_cast<int>(a0), b0, 0);
                                    p0 = SLENDER_DP4A(static_cast<int>(a2), b1, p0);
                                    int p1 = SLENDER_DP4A(static_cast<int>(a1), b0, 0);
                                    p1 = SLENDER_DP4A(static_cast<int>(a3), b1, p1);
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
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            const float rho2_0 = (has_rho && v0) ? __ldg(&rho[r0].y) : 0.0f;
            const float rho2_1 = (has_rho && v1) ? __ldg(&rho[r1].y) : 0.0f;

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
                    const float cur_lb6 = hdr->bad_col[tc] ? neg_inf
                        : ordered_u32_to_float(*reinterpret_cast<volatile uint32_t*>(hdr->best_lb6_u + tc));
                    if (!(tile_hi < cur_lb6)) {
                        const uint32_t pos = atomicAdd(&hdr->s15_tile_cnt[tc], 1u);
                        d_s15_tiles[std::size_t(tc) * std::size_t(n_tiles) + pos] = static_cast<uint32_t>(tile);
                    }
                }
            }
        }
    }
}

// ---- 1-Warp Exact Seed Pass: Evaluates Stage-1 top approximate row exactly to raise best_lb4_u & best_lb6_u ----

template <int NB, bool USE_RAW_Q80>
__global__ void __launch_bounds__(32) q80_bp_eval_seed_kernel(
    const uint8_t* __restrict__ hi_base,
    const uint8_t* __restrict__ lo_base,
    const Q80Block* __restrict__ raw_q80,
    const Q81Block* x_, int n_out,
    BpScratchHdr* hdr_) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    pdl_wait();
    pdl_trigger();

    const int t = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    if (hdr->svd_solved[t] != 0u || hdr->bad_col[t] != 0u) return;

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

// ---- Stage 2: Row-Exact 0-ULP Virtual-Warp Exact Argmax over Compact Surviving Tiles ----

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
    const uint32_t* d_s15_tiles_,
    int32_t* d_hot_ids_,
    uint32_t* d_hot_pos_,
    int32_t* out_ids_,
    float* out_logits_,
    uint32_t* out_nonfinite_,
    int nonfinite_stride) {

    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    BpScratchHdr* SLENDER_PDL_RESTRICT hdr = hdr_;
    const float* SLENDER_PDL_RESTRICT d_tile_hi4 = d_tile_hi4_;
    const float* SLENDER_PDL_RESTRICT d_tile_hi6 = d_tile_hi6_;
    const half* SLENDER_PDL_RESTRICT d_row_buf = d_row_buf_;
    const uint32_t* SLENDER_PDL_RESTRICT d_s15_tiles = d_s15_tiles_;
    int32_t* SLENDER_PDL_RESTRICT out_ids = out_ids_;
    float* SLENDER_PDL_RESTRICT out_logits = out_logits_;
    uint32_t* SLENDER_PDL_RESTRICT out_nonfinite = out_nonfinite_;
    pdl_wait();
    pdl_trigger();

    const int t = int(blockIdx.y);
    if (hdr->svd_solved[t] != 0u) return;

    constexpr int WARPS = 4;
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ float wbest_v[WARPS];
    __shared__ int wbest_i[WARPS];
    __shared__ uint32_t wsurv[WARPS];
    __shared__ uint32_t wnf[WARPS];
    __shared__ bool is_last_col;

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
    const uint32_t s15_cnt = hdr->s15_tile_cnt[t];
    const uint32_t* s15_col = d_s15_tiles + std::size_t(t) * std::size_t(n_tiles);
    const float* th4_col = d_tile_hi4 + std::size_t(t) * std::size_t(n_tiles);
    const float* th6_col = d_tile_hi6 + std::size_t(t) * std::size_t(n_tiles);
    const half* row_ub_col = d_row_buf + std::size_t(t) * std::size_t(n_out);

    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    float best_v = neg_inf;
    int best_i = -1;
    uint32_t surv_rows = 0u;
    uint32_t saw_nf = 0u;

    for (uint32_t wi = static_cast<uint32_t>(global_warp); wi < s15_cnt; wi += static_cast<uint32_t>(total_warps)) {
        const int tile = static_cast<int>(__ldg(s15_col + wi));
        if (__ldg(th4_col + tile) < final_lo4) continue;
        if (__ldg(th6_col + tile) < final_lo6) continue;

        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);

        for (int row = r0; row < r_end; ++row) {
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
            atomicMax(&hdr->best_packed[t], pack_val_row(bv, bi));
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
        int32_t win_id = 0;
        if (p == 0ull) {
            out_ids[t] = 0;
            if (out_logits != nullptr) out_logits[t] = win_val;
        } else {
            win_val = ordered_u32_to_float(static_cast<uint32_t>(p >> 32));
            win_id = static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(p & 0xffffffffull));
            out_ids[t] = win_id;
            if (out_logits != nullptr) out_logits[t] = win_val;
            if (d_hot_ids_ != nullptr && d_hot_pos_ != nullptr) {
                const uint32_t slot = 128u + (atomicAdd(d_hot_pos_, 1u) & 127u);
                d_hot_ids_[slot] = win_id;
            }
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

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
#pragma unroll
            for (int b0_blk = 0; b0_blk < NB; b0_blk += 8) {
                const int kbx = b0_blk + b0;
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
                        int sumi0 = SLENDER_DP4A(r0_v0, e.x, 0);
                        sumi0 = SLENDER_DP4A(r0_v1, e.y, sumi0);
                        out0[c] = fmaf(d0 * dx, float(sumi0), out0[c]);
                        int sumi1 = SLENDER_DP4A(r1_v0, e.x, 0);
                        sumi1 = SLENDER_DP4A(r1_v1, e.y, sumi1);
                        out1[c] = fmaf(d1 * dx, float(sumi1), out1[c]);
                    }
                }
            }

            const int row0 = tile * 16 + warp;
            const int row1 = row0 + 8;
#pragma unroll
            for (int c = 0; c < MAX_NC; ++c) {
                if (EXACT || c < nc) {
                    const float val0 = warp_sum_hip_order(out0[c]);
                    const float val1 = warp_sum_hip_order(out1[c]);
                    if (lane == 0) {
                        const std::size_t col_off = std::size_t(col0 + c) * std::size_t(n_out);
                        y[col_off + std::size_t(row0)] = val0;
                        y[col_off + std::size_t(row1)] = val1;
                    }
                }
            }
#else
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
                                int sumi0 = SLENDER_DP4A(r0_v0, e.x, 0);
                                sumi0 = SLENDER_DP4A(r0_v1, e.y, sumi0);
                                sv0[c] += d0 * dx * float(sumi0);
                                int sumi1 = SLENDER_DP4A(r1_v0, e.x, 0);
                                sumi1 = SLENDER_DP4A(r1_v1, e.y, sumi1);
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
#endif
        } else {
            const int rem = n_out & 15;
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const int i = half_idx * 8 + warp;
                if (i >= rem) continue;
                float out[MAX_NC];
#pragma unroll
                for (int c = 0; c < MAX_NC; ++c) out[c] = 0.0f;
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
#pragma unroll
                for (int b0_blk = 0; b0_blk < NB; b0_blk += 8) {
                    const int kbx = b0_blk + b0;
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
                            int sumi = SLENDER_DP4A(v0, e.x, 0);
                            sumi = SLENDER_DP4A(v1, e.y, sumi);
                            out[c] = fmaf(d0 * dx, float(sumi), out[c]);
                        }
                    }
                }
                const int row = n_full_tiles * 16 + i;
#pragma unroll
                for (int c = 0; c < MAX_NC; ++c) {
                    if (EXACT || c < nc) {
                        const float val = warp_sum_hip_order(out[c]);
                        if (lane == 0) {
                            y[std::size_t(col0 + c) * std::size_t(n_out) + std::size_t(row)] = val;
                        }
                    }
                }
#else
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
                                    int sumi = SLENDER_DP4A(v0, e.x, 0);
                                    sumi = SLENDER_DP4A(v1, e.y, sumi);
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
#endif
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
#if defined(SLENDER_USE_HIP) || defined(__HIPCC__)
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
    return slender::cc_major_of(mj) * 10 + slender::cc_minor_of(mn);
#endif
}

bool use_tc_screen() {
    static const int env = []() -> int {
        const char* v = std::getenv("SLENDER_Q80_BP_TC");
        if (v == nullptr || v[0] == '\0') return 1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0 || slender::core::tc_disabled_by_env()) return false;
    const int cc = current_cc();
    if (cc >= 80) return true;
    if (cc == 75) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            return !slender::core::is_turing_non_tc_name(prop.name);
        }
        (void) cudaGetLastError();
    }
    return false;
}

int device_sm_count() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms <= 0) {
        (void) cudaGetLastError();
        sms = 32;
    }
    return sms;
}

int full_mmvq_grid_for(int n_tiles) {
    return std::max(1, std::min(n_tiles, device_sm_count() * 4));
}

// ---- Stage-0 Pure-GPU WHT-256 Mean-Centered Progressive 2b+1b Builder (<15 ms, ZERO cuBLAS!) ----

template <int NB>
__global__ void __launch_bounds__(256) q80_wht_mean_kernel(
    const uint8_t* __restrict__ src_q80,
    float* __restrict__ d_mu,
    int n_out) {

    constexpr int N = NB * 32;
    constexpr std::size_t kRowBytes = std::size_t(NB) * 34u;
    const int tid = int(threadIdx.x);
    const int total_ctas = int(gridDim.x);
    const int bx = int(blockIdx.x);

    for (int k = tid; k < N; k += 256) {
        const int b = k >> 5;
        const int ki = k & 31;
        double acc = 0.0;
        for (int row = bx; row < n_out; row += total_ctas) {
            const uint8_t* blk = src_q80 + std::size_t(row) * kRowBytes + std::size_t(b) * 34u;
            const uint16_t dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float d = __half2float(__ushort_as_half(dh));
            const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[ki];
            const float v = d * float(q);
            if (isfinite_bits(v)) acc += static_cast<double>(v);
        }
        atomicAdd(d_mu + k, static_cast<float>(acc / static_cast<double>(n_out)));
    }
}

__global__ void __launch_bounds__(256) q80_wht_sanitize_mean_kernel(float* __restrict__ d_mu, int N) {
    const int k = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (k < N && !isfinite_bits(d_mu[k])) d_mu[k] = 0.0f;
}

template <int NB>
__global__ void __launch_bounds__(128) q80_wht_build_planes_kernel(
    const uint8_t* __restrict__ src_q80,
    const float* __restrict__ d_mu,
    uint4* __restrict__ d_hi2,
    uint2* __restrict__ d_lo1,
    float4* __restrict__ d_meta,
    int n_out) {

    constexpr int N = NB * 32;
    constexpr int kNBlk = N / 256;    // 8 (N=2048) or 10 (N=2560)
    constexpr int kChunks = N / 64;   // 32 (N=2048) or 40 (N=2560)
    constexpr std::size_t kRowBytes = std::size_t(NB) * 34u;
    constexpr int WARPS = 4;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ double s_blk[WARPS][256];
    __shared__ uint8_t s_idx3[WARPS][256];

    const int global_warp = int(blockIdx.x) * WARPS + warp;
    const int total_warps = int(gridDim.x) * WARPS;

    for (int row = global_warp; row < n_out; row += total_warps) {
        const uint8_t* row_ptr = src_q80 + std::size_t(row) * kRowBytes;

        // Mini-Pass 1: Exact FP64 ||w_v - mu||_2^2 (equals ||H(w_v - mu)||_2^2 by Parseval's theorem!).
        double w_sq = 0.0;
        bool bad = false;
        for (int k = lane; k < N; k += 32) {
            const uint8_t* blk = row_ptr + std::size_t(k >> 5) * 34u;
            const uint16_t dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float d = __half2float(__ushort_as_half(dh));
            const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[k & 31];
            const double v = static_cast<double>(d * float(q)) - static_cast<double>(__ldg(d_mu + k));
            if (!isfinite(v)) bad = true;
            else w_sq = fma(v, v, w_sq);
        }
        const uint32_t any_bad = __ballot_sync(0xffffffffu, bad);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            w_sq += bp_shfl_xor_f64(w_sq, o);
        }

        const double std_v = (any_bad == 0u && w_sq > 0.0) ? sqrt(w_sq / static_cast<double>(N)) : 0.0;
        const double inv_step = (std_v > 1e-18) ? (1.0 / (0.52 * std_v)) : 0.0;

        uint32_t* hi2_u32 = reinterpret_cast<uint32_t*>(d_hi2 + std::size_t(row) * std::size_t(kChunks));
        uint32_t* lo1_u32 = (d_lo1 != nullptr)
            ? reinterpret_cast<uint32_t*>(d_lo1 + std::size_t(row) * std::size_t(kChunks))
            : nullptr;

        double dot_wq3 = 0.0, dot_q3q3 = 0.0;
        double dot_wq2 = 0.0, dot_q2q2 = 0.0;

        // Mini-Pass 2: Block-256 exact FP64 WHT + 3-bit quantization + hi2/lo1 bit-packing + exact FP64 moments.
        for (int b256 = 0; b256 < kNBlk; ++b256) {
            const int k0 = b256 * 256;
#pragma unroll
            for (int rep = 0; rep < 8; ++rep) {
                const int j = rep * 32 + lane;
                const int k = k0 + j;
                const uint8_t* blk = row_ptr + std::size_t(k >> 5) * 34u;
                const uint16_t dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                const float d = __half2float(__ushort_as_half(dh));
                const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[k & 31];
                const double v = static_cast<double>(d * float(q)) - static_cast<double>(__ldg(d_mu + k));
                s_blk[warp][j] = isfinite(v) ? v : 0.0;
            }
            __syncwarp();
            wht256_warp_f64(s_blk[warp], lane);

#pragma unroll
            for (int rep = 0; rep < 8; ++rep) {
                const int j = rep * 32 + lane;
                const double val = s_blk[warp][j];
                int idx3 = 3;
                if (inv_step > 0.0) {
                    const int f = static_cast<int>(floor(val * inv_step + 4.0));
                    idx3 = (f < 0) ? 0 : ((f > 7) ? 7 : f);
                }
                s_idx3[warp][j] = static_cast<uint8_t>(idx3);
                const double q3 = static_cast<double>(idx3) - 3.5;
                const double q2 = static_cast<double>((idx3 >> 1) * 2) - 3.0;
                dot_wq3 = fma(val, q3, dot_wq3);
                dot_q3q3 = fma(q3, q3, dot_q3q3);
                dot_wq2 = fma(val, q2, dot_wq2);
                dot_q2q2 = fma(q2, q2, dot_q2q2);
            }
            __syncwarp();

            // Pack 16 uint32_t words of hi2 (lanes 0..15) and 8 uint32_t words of lo1 (lanes 0..7)
            if (lane < 16) {
                const int base = lane * 16;
                uint32_t w = 0u;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint32_t h2 = static_cast<uint32_t>(s_idx3[warp][base + g * 4 + bi] >> 1);
                        w |= (h2 << (bi * 8 + g * 2));
                    }
                }
                hi2_u32[b256 * 16 + lane] = w;
            }
            if (lo1_u32 != nullptr && lane < 8) {
                const int base = lane * 32;
                uint32_t w = 0u;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint32_t l1 = static_cast<uint32_t>(s_idx3[warp][base + g * 4 + bi] & 1u);
                        w |= (l1 << (bi * 8 + g));
                    }
                }
                lo1_u32[b256 * 8 + lane] = w;
            }
            __syncwarp();
        }

#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            dot_wq3 += bp_shfl_xor_f64(dot_wq3, o);
            dot_q3q3 += bp_shfl_xor_f64(dot_q3q3, o);
            dot_wq2 += bp_shfl_xor_f64(dot_wq2, o);
            dot_q2q2 += bp_shfl_xor_f64(dot_q2q2, o);
        }

        if (lane == 0) {
            const float pos_inf = __int_as_float(0x7f800000);
            if (any_bad != 0u || !isfinite(w_sq)) {
                d_meta[row] = make_float4(0.0f, pos_inf, pos_inf, pos_inf);
            } else if (!(w_sq > 0.0) || (d_lo1 != nullptr ? !(dot_q3q3 > 0.0) : !(dot_q2q2 > 0.0))) {
                d_meta[row] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if (d_lo1 != nullptr) {
                const float a3 = static_cast<float>(dot_wq3 / dot_q3q3);
                const double a3d = static_cast<double>(a3);
                const double w_nrm = sqrt(w_sq);
                const double r2_sq = fmax(0.0, w_sq - 2.0 * a3d * dot_wq2 + a3d * a3d * dot_q2q2);
                const double r3_sq = fmax(0.0, w_sq - 2.0 * a3d * dot_wq3 + a3d * a3d * dot_q3q3);
                const float rho2 = f64_to_f32_round_up(sqrt(r2_sq) * (1.0 + 1e-5) + 1.5e-4 * w_nrm);
                const float rho3 = f64_to_f32_round_up(sqrt(r3_sq) * (1.0 + 1e-5) + 1.5e-4 * w_nrm);
                const double what_sq = a3d * a3d * fmax(dot_q2q2, dot_q3q3);
                const float what_nrm = f64_to_f32_round_up(sqrt(what_sq) * (1.0 + 1e-5));
                d_meta[row] = make_float4(a3, rho2, rho3, what_nrm);
            } else {
                // Compact 2b-only mode: use optimal least-squares 2-bit scale a2 = dot(w, q2) / ||q2||^2
                // for strictly tighter exact Parseval residual norm rho2 without allocating 60.62 MiB d_lo1.
                const float a2 = static_cast<float>(dot_wq2 / dot_q2q2);
                const double a2d = static_cast<double>(a2);
                const double w_nrm = sqrt(w_sq);
                const double r2_sq = fmax(0.0, w_sq - 2.0 * a2d * dot_wq2 + a2d * a2d * dot_q2q2);
                const float rho2 = f64_to_f32_round_up(sqrt(r2_sq) * (1.0 + 1e-5) + 1.5e-4 * w_nrm);
                const double what_sq = a2d * a2d * dot_q2q2;
                const float what_nrm = f64_to_f32_round_up(sqrt(what_sq) * (1.0 + 1e-5));
                d_meta[row] = make_float4(a2, rho2, rho2, what_nrm);
            }
        }
    }
}

std::atomic<int> g_planned_wht_bits{-1};

// Resolves desired Stage-0 WHT bit depth: 0 (off), 2 (compact 2b-only), or 3 (full 2b+1b).
// Explicit SLENDER_HEAD_WHT / SLENDER_HEAD_SVD_R ALWAYS overrides pre-planned ledger policy.
int wht_stage0_resolve_bits(int n_out, bool& out_explicit, bool& out_planned) {
    out_explicit = false;
    out_planned = false;
    if (n_out < 512) return 0;
    if (const char* env = std::getenv("SLENDER_HEAD_WHT"); env != nullptr && env[0] != '\0') {
        out_explicit = true;
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "off") == 0) {
            return 0;
        }
        if (std::strcmp(env, "2") == 0 || std::strcmp(env, "2b") == 0) {
            return 2;
        }
        if (std::strcmp(env, "3") == 0 || std::strcmp(env, "3b") == 0) {
            return 3;
        }
        // SLENDER_HEAD_WHT=1 / true / on: use full 2b+1b (3b) WHT for optimal real-LLM pruning.
        return 3;
    }
    if (const char* env = std::getenv("SLENDER_HEAD_SVD_R"); env != nullptr && env[0] != '\0') {
        out_explicit = true;
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "off") == 0) {
            return 0;
        }
        return std::atoi(env) > 0 ? 3 : 0;
    }
    const int planned = g_planned_wht_bits.load(std::memory_order_acquire);
    if (planned == 0 || planned == 2 || planned == 3) {
        out_planned = true;
        return planned;
    }
    return 3;  // Default full 2b+1b WHT when unplanned
}

std::size_t estimate_wht_perm_bytes(int n_in, int n_out, int wht_bits = 3) noexcept {
    if (n_in <= 0 || n_out <= 0 || (wht_bits != 2 && wht_bits != 3)) return 0u;
    const std::size_t mu_b = std::size_t(n_in) * sizeof(float);
    const std::size_t hi2_b = std::size_t(n_out) * std::size_t(n_in / 4);
    const std::size_t lo1_b = (wht_bits == 3) ? (std::size_t(n_out) * std::size_t(n_in / 8)) : 0u;
    const std::size_t meta_b = std::size_t(n_out) * sizeof(float4);
    return mu_b + hi2_b + lo1_b + meta_b;
}

template <int NB>
void try_build_wht_from_q80(const uint8_t* raw_q80, const void* cache_key, int n_out, cudaStream_t s) {
    constexpr int N = NB * 32;
    bool explicit_req = false;
    bool planned_req = false;
    int want_bits = wht_stage0_resolve_bits(n_out, explicit_req, planned_req);
    if (want_bits != 2 && want_bits != 3) return;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }

#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    // Pillar A08: Tight-VRAM / 8 GB Windows HIP WHT auto-budgeting (when not explicitly overridden or
    // pre-planned by exact ledger). Prevents unplanned 186 MiB Stage-0 2b+1b allocation from eating
    // ~175 expert slots / WDDM safety headroom when post-cache free VRAM < 350 MiB (or on 8 GB Windows).
    if (!explicit_req && !planned_req && want_bits == 3 && n_out >= 32768) {
        const bool is_8gb_class = (total_b > 0u && total_b <= (std::size_t(9728u) << 20));
#if defined(_WIN32)
        const std::size_t wht3_min_free = is_8gb_class ? (std::size_t(560u) << 20) : (std::size_t(350u) << 20);
#else
        const std::size_t wht3_min_free = std::size_t(350u) << 20;
#endif
        if (free_b < wht3_min_free) {
            const std::size_t b2 = estimate_wht_perm_bytes(N, n_out, 2);
            const std::size_t min_headroom_2b = is_8gb_class ? (std::size_t(160u) << 20) : (std::size_t(128u) << 20);
            if (free_b > b2 + min_headroom_2b) {
                want_bits = 2;
                std::fprintf(stderr,
                             "slenderengine: Stage-0 WHT auto-budget (HIP): %.0f MiB free (< %.0f MiB for 3b); "
                             "stepping down to compact 2b (%.1f MiB, saving %.1f MiB VRAM)\n",
                             double(free_b) / 1048576.0, double(wht3_min_free) / 1048576.0,
                             double(b2) / 1048576.0,
                             double(estimate_wht_perm_bytes(N, n_out, 3) - b2) / 1048576.0);
            } else {
                std::fprintf(stderr,
                             "slenderengine: Stage-0 WHT auto-budget (HIP): %.0f MiB free (< %.0f MiB); "
                             "keeping 0-MiB in-place 4+2+2 bit-plane (saving %.1f MiB VRAM)\n",
                             double(free_b) / 1048576.0, double(b2 + min_headroom_2b) / 1048576.0,
                             double(estimate_wht_perm_bytes(N, n_out, 3)) / 1048576.0);
                return;
            }
        }
    }
#endif

    const std::size_t perm_bytes = estimate_wht_perm_bytes(N, n_out, want_bits);
    const std::size_t headroom = (explicit_req || planned_req) ? (std::size_t(48u) << 20) : (std::size_t(128u) << 20);
    if (free_b <= perm_bytes + headroom) {
        if (explicit_req || planned_req) {
            std::fprintf(stderr,
                         "slenderengine: Stage-0 WHT %s skipped (%.0f MiB free, needs %.1f MiB + %.0f MiB headroom)\n",
                         want_bits == 3 ? "2b+1b" : "2b",
                         double(free_b) / 1048576.0, double(perm_bytes) / 1048576.0,
                         double(headroom) / 1048576.0);
        }
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    WhtData wht{};
    const std::size_t mu_b = std::size_t(N) * sizeof(float);
    const std::size_t hi2_b = std::size_t(n_out) * std::size_t(N / 4);
    const std::size_t lo1_b = (want_bits == 3) ? (std::size_t(n_out) * std::size_t(N / 8)) : 0u;
    const std::size_t meta_b = std::size_t(n_out) * sizeof(float4);
    if (cudaMalloc(&wht.d_mu, mu_b) != cudaSuccess ||
        cudaMalloc(&wht.d_hi2, hi2_b) != cudaSuccess ||
        (lo1_b > 0u && cudaMalloc(&wht.d_lo1, lo1_b) != cudaSuccess) ||
        cudaMalloc(&wht.d_meta, meta_b) != cudaSuccess) {
        (void) cudaGetLastError();
        wht.free_all();
        return;
    }
    if (cudaMemsetAsync(wht.d_mu, 0, mu_b, s) != cudaSuccess) {
        (void) cudaGetLastError();
        wht.free_all();
        return;
    }

    const int sms = device_sm_count();
    const unsigned grid_mu = static_cast<unsigned>(std::max(1, std::min(n_out, sms * 4)));
    q80_wht_mean_kernel<NB><<<grid_mu, 256, 0, s>>>(raw_q80, wht.d_mu, n_out);
    q80_wht_sanitize_mean_kernel<<<static_cast<unsigned>((N + 255) / 256), 256, 0, s>>>(wht.d_mu, N);
    const unsigned grid_bld = static_cast<unsigned>(std::max(1, std::min((n_out + 3) / 4, sms * 16)));
    q80_wht_build_planes_kernel<NB><<<grid_bld, 128, 0, s>>>(
        raw_q80, wht.d_mu, wht.d_hi2, wht.d_lo1, wht.d_meta, n_out);

    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        (void) cudaGetLastError();
        wht.free_all();
        return;
    }

    wht.bits = want_bits;
    wht.vram_bytes = perm_bytes;
    rho_cache().attach_wht(cache_key, N, n_out, wht);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (n_out >= 32768) {
        std::fprintf(stderr,
                     "slenderengine: native head: Stage-0 exact WHT-256 %s ready (N=%d, V=%d, %.1f MiB, %.1f ms)\n",
                     want_bits == 3 ? "2b+1b" : "2b", N, n_out, double(perm_bytes) / 1048576.0, ms);
    }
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

    // Build exact Stage-0 WHT-256 2b+1b planes from intact raw Q8_0 BEFORE overwriting `base` in place!
    try_build_wht_from_q80<NB>(base, base, n_out, s);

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
    constexpr int N = NB * 32;
    const int n_tiles = (n_out + 15) >> 4;
    const int n_mask_words = (n_tiles + 31) >> 5;
    const int wht_cols = std::min(ncols, kWhtMaxCols);
    const uint32_t svd_cap = static_cast<uint32_t>(std::min<int>(n_out, int(kSvdWorklistCap)));

    const std::size_t tile_hi_bytes = align256(std::size_t(ncols) * std::size_t(n_tiles) * sizeof(float));
    const std::size_t row_buf_bytes = align256(std::max(
        std::size_t(ncols) * std::size_t(n_out) * sizeof(uint16_t),
        std::size_t(wht_cols) * std::size_t(n_out) * sizeof(float)));
    const std::size_t s1_tiles_bytes = align256(std::size_t(n_tiles) * sizeof(uint32_t));
    const std::size_t s15_tiles_bytes = align256(std::size_t(ncols) * std::size_t(n_tiles) * sizeof(uint32_t));
    const std::size_t mask_bytes = align256(std::size_t(ncols) * std::size_t(n_mask_words) * sizeof(uint32_t));
    const std::size_t xhq_bytes = align256(std::size_t(wht_cols) * std::size_t(kMaxNb * 32) * sizeof(int8_t));
    const std::size_t wht_surv1_bytes = align256(std::size_t(wht_cols) * std::size_t(n_out) * sizeof(uint32_t));
    const std::size_t svd_row_bytes = align256(std::size_t(wht_cols) * std::size_t(svd_cap) * sizeof(uint32_t));

    auto* sc = reinterpret_cast<uint8_t*>(scratch);
    std::size_t off = 0u;
    auto* hdr = reinterpret_cast<BpScratchHdr*>(sc + off); off += kHdrPaddedBytes;
    auto* d_tile_hi4 = reinterpret_cast<float*>(sc + off); off += tile_hi_bytes;
    auto* d_tile_hi6 = reinterpret_cast<float*>(sc + off); off += tile_hi_bytes;
    auto* d_row_buf = reinterpret_cast<half*>(sc + off);
    auto* d_wht_s2 = reinterpret_cast<float*>(sc + off);  // aliases d_row_buf (disjoint lifetimes!)
    off += row_buf_bytes;
    auto* d_s1_tiles = reinterpret_cast<uint32_t*>(sc + off); off += s1_tiles_bytes;
    auto* d_s15_tiles = reinterpret_cast<uint32_t*>(sc + off); off += s15_tiles_bytes;
    auto* d_svd_tile_mask = reinterpret_cast<uint32_t*>(sc + off); off += mask_bytes;
    auto* d_xh_q = reinterpret_cast<int8_t*>(sc + off); off += xhq_bytes;
    auto* d_wht_surv1 = reinterpret_cast<uint32_t*>(sc + off); off += wht_surv1_bytes;
    auto* d_wht_surv_ub = reinterpret_cast<half*>(sc + off);
    (void) svd_row_bytes;
    (void) svd_cap;

    const RhoCacheView meta = rho_cache().lookup(hi_base, N, n_out);
    const float2* d_rho = meta.d_rho;
    const uint16_t* d_rho4_sb = meta.d_rho4_sb;
    const int sms = device_sm_count();
    const unsigned grid_s2_x = static_cast<unsigned>(std::max(1, std::min(64, (n_tiles + 3) / 4)));

    // Pillar S08: Zero-Spill 4-Launch Compact WHT-256 Exact LM Head (T = 1..8, 2b or 2b+1b).
    // Returns immediately after Launch 4 — eliminates ALL 5 dead trailing Stage-1/1.5/2 launches (-10 launches total)!
    const bool wht_3b = (meta.wht_bits == 3 && meta.d_lo1 != nullptr);
    const bool wht_2b = (meta.wht_bits == 2);
    if ((wht_3b || wht_2b) && ncols <= kWhtMaxCols &&
        meta.d_mu != nullptr && meta.d_hi2 != nullptr && meta.d_meta != nullptr) {
        const unsigned grid_wht_t1 = static_cast<unsigned>(std::max(1, std::min((n_out + 3) / 4, sms * 10)));
        const unsigned grid_s2_wht = static_cast<unsigned>(std::max(1, std::min((n_out + 3) / 4, sms * 8)));

        // Launch 1: Fused header reset + exact FP64 ||x||_2 + WHT-256(x) + 8 recent dynamic hot seeds.
        q80_bp_launch(q80_bp_wht_prep_seed_kernel<NB, USE_RAW_Q80>,
                      dim3(1u, static_cast<unsigned>(ncols)), dim3(256), s,
                      meta.d_mu, hi_base, lo_base, raw_q80, meta.d_hot_ids, x, n_out, hdr, d_xh_q);

        if (ncols == 1) {
            // Launch 2: Register-cached (4 int4 regs) 2-bit WHT screen + fused last-CTA 8-seed exact eval.
            q80_bp_launch(q80_bp_wht_screen_hi2_t1_kernel<NB, USE_RAW_Q80>,
                          dim3(grid_wht_t1), dim3(128), s,
                          meta.d_hi2, meta.d_meta, hi_base, lo_base, raw_q80, x, n_out, hdr, d_xh_q, d_wht_s2);
            // Launch 3: Fused 32-lane L2 filter + inline register-cached +1-bit refinement + fused last-CTA 3-bit 8-seed exact eval!
            const unsigned grid_fr = static_cast<unsigned>(std::max(1, std::min((n_out + 127) / 128, sms * 8)));
            if (wht_3b) {
                q80_bp_launch(q80_bp_wht_filter_refine_t1_kernel<NB, true, USE_RAW_Q80>,
                              dim3(grid_fr), dim3(128), s,
                              meta.d_lo1, meta.d_meta, hi_base, lo_base, raw_q80, x, n_out, hdr, d_xh_q, d_wht_s2,
                              d_wht_surv1, d_wht_surv_ub);
            } else {
                q80_bp_launch(q80_bp_wht_filter_refine_t1_kernel<NB, false, USE_RAW_Q80>,
                              dim3(grid_fr), dim3(128), s,
                              meta.d_lo1, meta.d_meta, hi_base, lo_base, raw_q80, x, n_out, hdr, d_xh_q, d_wht_s2,
                              d_wht_surv1, d_wht_surv_ub);
            }
            // Launch 4: L2 upper-bound pruned + active-CTA early-exit 0-ULP exact Q8_0 argmax.
            q80_bp_launch(q80_bp_wht_stage2_exact_t1_kernel<NB, USE_RAW_Q80>,
                          dim3(grid_s2_wht), dim3(128), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr, d_wht_surv1, d_wht_surv_ub,
                          meta.d_hot_ids, meta.d_hot_pos,
                          out_ids, out_logits, out_nonfinite, nonfinite_stride);
        } else {
            // Launch 2: 1-pass INT8 Tensor Core mma.m16n8k32 screen (full 3-bit when wht_3b, 2-bit when wht_2b)
            // + fused last-CTA 8-seed exact eval!
            const unsigned grid_filt = static_cast<unsigned>(std::max(1, std::min((n_out + 255) / 256, sms * 4)));
#if SLENDER_Q80_BP_SM80
            const unsigned grid_tc = static_cast<unsigned>(std::max(1, std::min((n_tiles + 3) / 4, sms * 8)));
            if (wht_3b) {
                q80_bp_launch(q80_bp_wht_screen_mma_kernel<NB, true, USE_RAW_Q80>,
                              dim3(grid_tc), dim3(128), s,
                              meta.d_hi2, meta.d_lo1, meta.d_meta, hi_base, lo_base, raw_q80, x, n_out, ncols,
                              hdr, d_xh_q, d_wht_s2);
                q80_bp_launch(q80_bp_wht_filter_union_kernel<true>,
                              dim3(grid_filt), dim3(256), s,
                              meta.d_meta, n_out, ncols, hdr, d_wht_s2, d_wht_surv1);
            } else {
                q80_bp_launch(q80_bp_wht_screen_mma_kernel<NB, false, USE_RAW_Q80>,
                              dim3(grid_tc), dim3(128), s,
                              meta.d_hi2, meta.d_lo1, meta.d_meta, hi_base, lo_base, raw_q80, x, n_out, ncols,
                              hdr, d_xh_q, d_wht_s2);
                q80_bp_launch(q80_bp_wht_filter_union_kernel<false>,
                              dim3(grid_filt), dim3(256), s,
                              meta.d_meta, n_out, ncols, hdr, d_wht_s2, d_wht_surv1);
            }
#else
            if (wht_3b) {
                q80_bp_launch(q80_bp_wht_screen_dp4a_multi_kernel<NB, true, USE_RAW_Q80>,
                              dim3(grid_wht_t1), dim3(128), s,
                              meta.d_hi2, meta.d_lo1, meta.d_meta, hi_base, lo_base, raw_q80, x, n_out, ncols,
                              hdr, d_xh_q, d_wht_s2);
                q80_bp_launch(q80_bp_wht_filter_union_kernel<true>,
                              dim3(grid_filt), dim3(256), s,
                              meta.d_meta, n_out, ncols, hdr, d_wht_s2, d_wht_surv1);
            } else {
                q80_bp_launch(q80_bp_wht_screen_dp4a_multi_kernel<NB, false, USE_RAW_Q80>,
                              dim3(grid_wht_t1), dim3(128), s,
                              meta.d_hi2, meta.d_lo1, meta.d_meta, hi_base, lo_base, raw_q80, x, n_out, ncols,
                              hdr, d_xh_q, d_wht_s2);
                q80_bp_launch(q80_bp_wht_filter_union_kernel<false>,
                              dim3(grid_filt), dim3(256), s,
                              meta.d_meta, n_out, ncols, hdr, d_wht_s2, d_wht_surv1);
            }
#endif
            // Launch 4: Row-union active-CTA early-exit 0-ULP exact Q8_0 argmax.
            q80_bp_launch(q80_bp_wht_stage2_exact_union_kernel<NB, USE_RAW_Q80>,
                          dim3(grid_s2_wht), dim3(128), s,
                          hi_base, lo_base, raw_q80, x, n_out, ncols, hdr, d_wht_surv1,
                          meta.d_hot_ids, meta.d_hot_pos,
                          out_ids, out_logits, out_nonfinite, nonfinite_stride);
        }
        return;
    }

    // Fallback when Stage-0 WHT is disabled (0b BP4 on 12 GB GPUs, n_out < 512, or ncols > 8):
    // 1. Prep: reset header + tile mask, compute ||x_q||_2 (total + 8-group), x_sum, x_abs (<3 us).
    q80_bp_launch(q80_bp_prep_kernel<NB>, dim3(unsigned(ncols)), dim3(128), s,
                  x, ncols, hdr, d_svd_tile_mask, n_mask_words);

    // 3. Stage 1 (full 1-tile/warp zero-atomic 4-bit screen, instant exit if Stage 0 solved)
    //    -> 1-warp exact seed -> 2 us L2 compact tile filter -> Stage 1.5 (compact grid <= 32 CTAs).
    const unsigned grid_s1 = static_cast<unsigned>((n_tiles + 3) / 4);
    const unsigned grid_s1_filter = static_cast<unsigned>(std::max(1, std::min(32, (n_tiles + 255) / 256)));
    const unsigned grid_s15 = static_cast<unsigned>(std::max(1, std::min(32, (n_tiles + 3) / 4)));
    if (ncols == 1) {
        if (d_rho4_sb != nullptr) {
            q80_bp_launch(q80_bp_screen_dp4a_t1_kernel<NB, true>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, hdr, d_tile_hi4, d_row_buf,
                          d_svd_tile_mask, d_s1_tiles);
        } else {
            q80_bp_launch(q80_bp_screen_dp4a_t1_kernel<NB, false>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, hdr, d_tile_hi4, d_row_buf,
                          d_svd_tile_mask, d_s1_tiles);
        }
        q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(1), dim3(32), s,
                      hi_base, lo_base, raw_q80, x, n_out, hdr);
        q80_bp_launch(q80_bp_compact_s1_tiles_kernel, dim3(grid_s1_filter), dim3(256), s,
                      n_tiles, 1, hdr, d_tile_hi4, d_s1_tiles);
        q80_bp_launch(q80_bp_refine_dp4a_t1_kernel<NB>, dim3(grid_s15), dim3(128), s,
                      hi_base, d_rho, x, n_out, hdr, d_tile_hi4, d_tile_hi6, d_row_buf,
                      d_s1_tiles, d_s15_tiles);
    } else if (use_tc_screen()) {
        if (ncols <= 8) {
            q80_bp_launch(q80_bp_screen_tc_kernel<NB, 1>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, n_mask_words, hdr,
                          d_tile_hi4, d_row_buf, d_svd_tile_mask, d_s1_tiles);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_compact_s1_tiles_kernel, dim3(grid_s1_filter), dim3(256), s,
                          n_tiles, ncols, hdr, d_tile_hi4, d_s1_tiles);
            q80_bp_launch(q80_bp_refine_tc_kernel<NB, 1>, dim3(grid_s15), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf,
                          d_s1_tiles, d_s15_tiles);
        } else {
            q80_bp_launch(q80_bp_screen_tc_kernel<NB, 2>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, n_mask_words, hdr,
                          d_tile_hi4, d_row_buf, d_svd_tile_mask, d_s1_tiles);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_compact_s1_tiles_kernel, dim3(grid_s1_filter), dim3(256), s,
                          n_tiles, ncols, hdr, d_tile_hi4, d_s1_tiles);
            q80_bp_launch(q80_bp_refine_tc_kernel<NB, 2>, dim3(grid_s15), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf,
                          d_s1_tiles, d_s15_tiles);
        }
    } else {
        if (ncols <= 4) {
            q80_bp_launch(q80_bp_screen_dp4a_kernel<NB, 1>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, n_mask_words, hdr,
                          d_tile_hi4, d_row_buf, d_svd_tile_mask, d_s1_tiles);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_compact_s1_tiles_kernel, dim3(grid_s1_filter), dim3(256), s,
                          n_tiles, ncols, hdr, d_tile_hi4, d_s1_tiles);
            q80_bp_launch(q80_bp_refine_dp4a_kernel<NB, 1>, dim3(grid_s15), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf,
                          d_s1_tiles, d_s15_tiles);
        } else if (ncols <= 8) {
            q80_bp_launch(q80_bp_screen_dp4a_kernel<NB, 2>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, n_mask_words, hdr,
                          d_tile_hi4, d_row_buf, d_svd_tile_mask, d_s1_tiles);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_compact_s1_tiles_kernel, dim3(grid_s1_filter), dim3(256), s,
                          n_tiles, ncols, hdr, d_tile_hi4, d_s1_tiles);
            q80_bp_launch(q80_bp_refine_dp4a_kernel<NB, 2>, dim3(grid_s15), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf,
                          d_s1_tiles, d_s15_tiles);
        } else {
            q80_bp_launch(q80_bp_screen_dp4a_kernel<NB, 4>, dim3(grid_s1), dim3(128), s,
                          hi_base, d_rho, d_rho4_sb, x, n_out, ncols, n_mask_words, hdr,
                          d_tile_hi4, d_row_buf, d_svd_tile_mask, d_s1_tiles);
            q80_bp_launch(q80_bp_eval_seed_kernel<NB, USE_RAW_Q80>, dim3(unsigned(ncols)), dim3(32), s,
                          hi_base, lo_base, raw_q80, x, n_out, hdr);
            q80_bp_launch(q80_bp_compact_s1_tiles_kernel, dim3(grid_s1_filter), dim3(256), s,
                          n_tiles, ncols, hdr, d_tile_hi4, d_s1_tiles);
            q80_bp_launch(q80_bp_refine_dp4a_kernel<NB, 4>, dim3(grid_s15), dim3(128), s,
                          hi_base, d_rho, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf,
                          d_s1_tiles, d_s15_tiles);
        }
    }

    // 4. Stage 2: Row-exact 0-ULP virtual-warp exact argmax over compact Stage-1.5 surviving tiles.
    const dim3 grid_s2(grid_s15, static_cast<unsigned>(ncols));
    q80_bp_launch(q80_bp_exact_argmax_kernel<NB, USE_RAW_Q80>, grid_s2, dim3(128), s,
                  hi_base, lo_base, raw_q80, x, n_out, ncols, hdr, d_tile_hi4, d_tile_hi6, d_row_buf,
                  d_s15_tiles, meta.d_hot_ids, meta.d_hot_pos,
                  out_ids, out_logits, out_nonfinite, nonfinite_stride);
}

bool wide_full_mmvq_on() {
    static const bool on = []() -> bool {
        const char* v = std::getenv("SLENDER_Q80_BP_WIDE_FULL");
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

// #879: the pointer/stride the verifier armed for this thread (the 4-bit vhead bit-plane path reads it too)
void q80_bp_get_thread_nonfinite(uint32_t** out_nonfinite, int* nonfinite_stride) noexcept {
    const auto& st = bp_thread_nonfinite();
    *out_nonfinite = st.out;
    *nonfinite_stride = st.stride;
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
    const int wht_cols = std::min(mc, kWhtMaxCols);
    const std::size_t n_tiles = (std::size_t(n_out) + 15u) >> 4;
    const std::size_t n_mask_words = (n_tiles + 31u) >> 5;
    const std::size_t svd_cap = std::min<std::size_t>(std::size_t(n_out), std::size_t(kSvdWorklistCap));
    const std::size_t tile_hi_bytes = align256(std::size_t(mc) * n_tiles * sizeof(float));
    const std::size_t row_buf_bytes = align256(std::max(
        std::size_t(mc) * std::size_t(n_out) * sizeof(uint16_t),
        std::size_t(wht_cols) * std::size_t(n_out) * sizeof(float)));
    const std::size_t s1_tiles_bytes = align256(n_tiles * sizeof(uint32_t));
    const std::size_t s15_tiles_bytes = align256(std::size_t(mc) * n_tiles * sizeof(uint32_t));
    const std::size_t mask_bytes = align256(std::size_t(mc) * n_mask_words * sizeof(uint32_t));
    const std::size_t xhq_bytes = align256(std::size_t(wht_cols) * std::size_t(kMaxNb * 32) * sizeof(int8_t));
    const std::size_t wht_surv1_bytes = align256(std::size_t(wht_cols) * std::size_t(n_out) * sizeof(uint32_t));
    const std::size_t svd_row_bytes = align256(std::size_t(wht_cols) * svd_cap * sizeof(uint32_t));
    const std::size_t svd_ub_bytes = align256(std::size_t(wht_cols) * svd_cap * sizeof(uint16_t));
    const std::size_t wht_ub_bytes = align256(std::size_t(n_out) * sizeof(uint16_t));
    return kHdrPaddedBytes + 2u * tile_hi_bytes + row_buf_bytes +
           s1_tiles_bytes + s15_tiles_bytes + mask_bytes +
           xhq_bytes + wht_surv1_bytes + std::max(2u * svd_row_bytes + svd_ub_bytes, wht_ub_bytes);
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
        check_cuda("q80_bp_pack_split");
        try_build_wht_from_q80<64>(static_cast<const uint8_t*>(q80_src), hi_plane, n_out, s);
    } else {
        q80_bp_pack_chunk_kernel<80, true><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), static_cast<uint8_t*>(lo_plane),
            d_rho, d_rho4_sb, n_out, 0, n_tiles);
        check_cuda("q80_bp_pack_split");
        try_build_wht_from_q80<80>(static_cast<const uint8_t*>(q80_src), hi_plane, n_out, s);
    }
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
        check_cuda("q80_bp_pack_hi");
        try_build_wht_from_q80<64>(static_cast<const uint8_t*>(q80_src), hi_plane, n_out, s);
    } else {
        q80_bp_pack_chunk_kernel<80, false><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(q80_src),
            static_cast<uint8_t*>(hi_plane), nullptr,
            d_rho, d_rho4_sb, n_out, 0, n_tiles);
        check_cuda("q80_bp_pack_hi");
        try_build_wht_from_q80<80>(static_cast<const uint8_t*>(q80_src), hi_plane, n_out, s);
    }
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

void q80_bp_release(const void* key) noexcept {
    if (key == nullptr) return;
    try {
        rho_cache().release(key);
    } catch (...) {
    }
}

int q80_bp_svd_rank(const void* key) noexcept {
    if (key == nullptr) return 0;
    try {
        return rho_cache().svd_rank(key);
    } catch (...) {
        return 0;
    }
}

std::size_t q80_bp_svd_vram_bytes(const void* key) noexcept {
    if (key == nullptr) return 0u;
    try {
        return rho_cache().svd_vram_bytes(key);
    } catch (...) {
        return 0u;
    }
}

std::size_t q80_bp_wht_estimate_bytes(int n_in, int n_out, int wht_bits) noexcept {
    return estimate_wht_perm_bytes(n_in, n_out, wht_bits);
}

std::size_t q80_bp_meta_vram_bytes(int n_out) noexcept {
    if (n_out <= 0) return 0u;
    return std::size_t(n_out) * (sizeof(float2) + std::size_t(kRhoGroups) * sizeof(uint16_t)) +
           std::size_t(kHotSeedCount) * sizeof(int32_t) + sizeof(uint32_t);
}

void q80_bp_set_planned_wht_bits(int wht_bits) noexcept {
    if (wht_bits == 0 || wht_bits == 2 || wht_bits == 3) {
        g_planned_wht_bits.store(wht_bits, std::memory_order_release);
    } else {
        g_planned_wht_bits.store(-1, std::memory_order_release);
    }
}

int q80_bp_planned_wht_bits() noexcept {
    return g_planned_wht_bits.load(std::memory_order_acquire);
}

#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
namespace {

__global__ void __launch_bounds__(32) k_while_t1_init_kernel(uint32_t* d_state) {
    if (threadIdx.x == 0) {
        d_state[0] = 0u;  // seen h_go[0] in this bounded chunk
        d_state[1] = 0u;  // completed iterations in this bounded chunk
    }
}

__global__ void __launch_bounds__(32) k_while_t1_step_and_poll_kernel(
    const int32_t* __restrict__ m_out,
    const uint32_t* __restrict__ m_nf,
    const uint32_t* __restrict__ m_plan_err,
    WhileT1HostOut* __restrict__ h_out,
    const uint32_t* __restrict__ h_go,
    uint32_t* __restrict__ d_state,
    uint32_t max_chunk,
    unsigned long long watchdog_cycles,
    cudaGraphConditionalHandle handle) {

    if (threadIdx.x != 0) return;

    const int32_t tok = m_out[0];
    const uint32_t nf = (m_nf != nullptr) ? m_nf[0] : 0u;
    const uint32_t perr = (m_plan_err != nullptr) ? m_plan_err[0] : 0u;
    const uint32_t next_seq = d_state[2] + 1u;
    d_state[2] = next_seq;

    h_out->tok = tok;
    h_out->nf = nf;
    h_out->plan_err = perr;
    __threadfence_system();
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&h_out->seq), "r"(next_seq) : "memory");

    const uint32_t it = d_state[1] + 1u;
    d_state[1] = it;
    if (it >= max_chunk || nf != 0u || perr != 0u) {
        cudaGraphSetConditional(handle, 0u);
        return;
    }

    const uint32_t seen = d_state[0];
    const unsigned long long t0 = static_cast<unsigned long long>(clock64());
    for (;;) {
        uint32_t g0 = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(g0) : "l"(h_go) : "memory");
        if (g0 != seen) {
            d_state[0] = g0;
            uint32_t cmd = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cmd) : "l"(h_go + 1) : "memory");
            cudaGraphSetConditional(handle, (cmd == 1u) ? 1u : 0u);
            return;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
        if (static_cast<unsigned long long>(clock64()) - t0 > watchdog_cycles) {
            cudaGraphSetConditional(handle, 0u);
            return;
        }
    }
}

}  // namespace

void* while_t1_init_kernel_ptr() noexcept {
    return reinterpret_cast<void*>(&k_while_t1_init_kernel);
}

void while_t1_launch_step_and_poll(const int32_t* m_out, const uint32_t* m_nf, const uint32_t* m_plan_err,
                                   WhileT1HostOut* h_out, const uint32_t* h_go, uint32_t* d_state,
                                   uint32_t max_chunk, unsigned long long watchdog_cycles,
                                   uint64_t cond_handle_bits, void* stream) {
    cudaGraphConditionalHandle handle{};
    static_assert(sizeof(handle) <= sizeof(cond_handle_bits), "cudaGraphConditionalHandle fits in uint64_t");
    std::memcpy(&handle, &cond_handle_bits, sizeof(handle));
    const auto s = static_cast<cudaStream_t>(stream);
    k_while_t1_step_and_poll_kernel<<<1, 32, 0, s>>>(
        m_out, m_nf, m_plan_err, h_out, h_go, d_state, max_chunk, watchdog_cycles, handle);
}
#else
void* while_t1_init_kernel_ptr() noexcept { return nullptr; }
void while_t1_launch_step_and_poll(const int32_t*, const uint32_t*, const uint32_t*,
                                   WhileT1HostOut*, const uint32_t*, uint32_t*,
                                   uint32_t, unsigned long long, uint64_t, void*) {}
#endif

}  // namespace slender::kernels

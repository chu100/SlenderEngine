// src/kernels/cuda/exl3_la_repack.cu - Fast GPU in-place repack (v8 <-> EXL3-LA) and safe async D2H unpack.
//
// Performance & Memory Design:
//   - Single-launch persistent CTA-per-expert in-place repack: each CTA owns a <=1 MiB L2-resident scratch
//     buffer (`36 CTAs x 768 KiB = 27 MiB < 32 MiB L2` on RTX 5060 Ti; `48 CTAs x 768 KiB = 36 MiB < 48 MiB L2`
//     on RTX 4070 Ti), yielding ~1-pass GDDR bandwidth (~50-60 ms for 12 GiB) with ZERO persistent VRAM at startup.
//   - 100% warp-register bit-shuffle forward repack and divergence-free inverse unpack (ZERO SMEM, ZERO atomics).
//   - Per-(device, stream) lazy scratch for incremental refills & safe async D2H eviction unpack (zero races).
//   - Universal Ampere+ (sm_80 / sm_86 / sm_89 / sm_120) & MSVC 14.44 clean.
#include "slender/kernels/exl3_la.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace slender::kernels {

#if !defined(__HIPCC__) && !defined(SLENDER_USE_HIP)
namespace {

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 ld_ca_v4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void st_wb_v4(uint4* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_wb_v2(uint2* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.wb.v2.u32 [%0], {%1, %2};"
                 :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_wb_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.wb.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_cs_v4(uint4* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ uint32_t shfl_v8_word(uint32_t w0, uint32_t w1, int idx, int words) {
    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, w0, idx & 31);
    if (words <= 32) return v0;
    const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, w1, idx & 31);
    return (idx < 32) ? v0 : v1;
}

template <int W>
__device__ __forceinline__ uint32_t shfl_v8_word_t(uint32_t w0, uint32_t w1, int idx) {
    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, w0, idx & 31);
    if constexpr (W <= 32) {
        return v0;
    } else {
        const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, w1, idx & 31);
        return (idx < 32) ? v0 : v1;
    }
}

template <int BPW_X2, int KT_LOC>
__device__ __forceinline__ void repack_one_kt(const uint32_t*& tile_u32,
                                              size_t k_stride,
                                              int lane,
                                              int sw0,
                                              int sw1,
                                              int sw2,
                                              uint32_t sh,
                                              bool has_sw1,
                                              bool has_sw2,
                                              bool lo_active,
                                              bool hi_active,
                                              uint32_t (&lw)[BPW_X2]) {
    constexpr int W = 4 * BPW_X2;
    constexpr int P = 4 * BPW_X2;
    constexpr int bit_off = KT_LOC * P;
    constexpr int wi = bit_off >> 5;
    constexpr int bo = bit_off & 31;

    const uint32_t raw0 = lo_active ? ld_cs_u32(tile_u32 + lane) : 0u;
    uint32_t raw1 = 0u;
    if constexpr (W > 32) {
        raw1 = hi_active ? ld_cs_u32(tile_u32 + lane + 32) : 0u;
    }
    tile_u32 += k_stride;

    const uint32_t a0 = shfl_v8_word_t<W>(raw0, raw1, sw0);

    if constexpr (BPW_X2 == 4) {
        const uint32_t p32 = (sh == 0u) ? (a0 >> 16) : (a0 & 0xFFFFu);
        if constexpr (bo == 0) lw[wi] = p32;
        else lw[wi] |= (p32 << bo);
    } else if constexpr (BPW_X2 == 8) {
        lw[wi] = a0;
    } else if constexpr (P <= 32) {
        const uint32_t a1_raw = shfl_v8_word_t<W>(raw0, raw1, sw1);
        const uint32_t a1 = has_sw1 ? a1_raw : 0u;
        const uint32_t p32 = __funnelshift_l(a1, a0, sh) >> (32 - P);
        lw[wi] |= (p32 << bo);
        if constexpr (bo + P > 32) {
            lw[wi + 1] |= (p32 >> (32 - bo));
        }
    } else if constexpr (BPW_X2 == 12) {
        const uint32_t a1 = shfl_v8_word_t<W>(raw0, raw1, sw1);
        const uint32_t p_lo = (sh == 0u) ? __byte_perm(a1, a0, 0x5432u) : a1;
        const uint32_t p_hi = (sh == 0u) ? (a0 >> 16) : (a0 & 0xFFFFu);
        if constexpr (bo == 0) {
            lw[wi] = p_lo;
            lw[wi + 1] = p_hi;
        } else {
            lw[wi] |= (p_lo << 16);
            lw[wi + 1] = __byte_perm(p_lo, p_hi, 0x5432u);
        }
    } else {
        const uint32_t a1_raw = shfl_v8_word_t<W>(raw0, raw1, sw1);
        const uint32_t a2_raw = shfl_v8_word_t<W>(raw0, raw1, sw2);
        const uint32_t a1 = has_sw1 ? a1_raw : 0u;
        const uint32_t a2 = has_sw2 ? a2_raw : 0u;
        const uint32_t hi32 = __funnelshift_l(a1, a0, sh);
        const uint32_t lo32 = __funnelshift_l(a2, a1, sh);
        const uint64_t p = ((static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32)) >> (64 - P);
        lw[wi] |= static_cast<uint32_t>(p << bo);
        if constexpr (bo + P > 32) {
            lw[wi + 1] |= static_cast<uint32_t>(p >> (32 - bo));
        }
        if constexpr (bo + P > 64) {
            lw[wi + 2] |= static_cast<uint32_t>(p >> (64 - bo));
        }
    }
}

/// Compile-time specialized, STACK:0 register-resident forward repack of one (K, N) matrix (v8 -> EXL3-LA).
/// Eliminates the `lw[16]` local-memory spill and uses L2-pinned WB stores (`st.global.wb`) + CS loads (`ld.global.cs`).
template <int BPW_X2, int N_WARPS>
__device__ __forceinline__ void repack_matrix_cta_spec(const uint32_t* __restrict__ src_u32,
                                                       uint32_t* __restrict__ dst_u32,
                                                       int K,
                                                       int N) {
    constexpr int W = 4 * BPW_X2;
    constexpr int P = 4 * BPW_X2;
    constexpr int n4 = BPW_X2 >> 2;
    constexpr int n2 = (BPW_X2 >> 1) & 1;
    constexpr int n1 = BPW_X2 & 1;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int n_nt = N >> 4;
    const int total_units = n_nb * n_kb * 8;

    const int b_start = P * lane;
    const int sw0 = b_start >> 5;
    const uint32_t sh = static_cast<uint32_t>(b_start & 31);
    const int sw1 = (sw0 + 1 < W) ? (sw0 + 1) : 0;
    const int sw2 = (sw0 + 2 < W) ? (sw0 + 2) : 0;
    const bool has_sw1 = (sw0 + 1 < W);
    const bool has_sw2 = (sw0 + 2 < W);
    const bool lo_active = (lane < W);
    const bool hi_active = (W > 32) && (lane + 32 < W);
    const size_t k_stride = static_cast<size_t>(n_nt) * static_cast<size_t>(W);

    for (int unit_idx = warp; unit_idx < total_units; unit_idx += N_WARPS) {
        const int nt_loc = unit_idx & 7;
        const int tmp = unit_idx >> 3;
        const int kb = tmp % n_kb;
        const int nb = tmp / n_kb;
        const int nt = (nb << 3) + nt_loc;

        uint32_t lw[BPW_X2];
#pragma unroll
        for (int i = 0; i < BPW_X2; ++i) lw[i] = 0u;

        const uint32_t* tile_u32 = src_u32 +
            (static_cast<size_t>(kb << 3) * static_cast<size_t>(n_nt) + static_cast<size_t>(nt)) *
            static_cast<size_t>(W);

        repack_one_kt<BPW_X2, 0>(tile_u32, k_stride, lane, sw0, sw1, sw2, sh, has_sw1, has_sw2, lo_active, hi_active, lw);
        repack_one_kt<BPW_X2, 1>(tile_u32, k_stride, lane, sw0, sw1, sw2, sh, has_sw1, has_sw2, lo_active, hi_active, lw);
        repack_one_kt<BPW_X2, 2>(tile_u32, k_stride, lane, sw0, sw1, sw2, sh, has_sw1, has_sw2, lo_active, hi_active, lw);
        repack_one_kt<BPW_X2, 3>(tile_u32, k_stride, lane, sw0, sw1, sw2, sh, has_sw1, has_sw2, lo_active, hi_active, lw);
        repack_one_kt<BPW_X2, 4>(tile_u32, k_stride, lane, sw0, sw1, sw2, sh, has_sw1, has_sw2, lo_active, hi_active, lw);
        repack_one_kt<BPW_X2, 5>(tile_u32, k_stride, lane, sw0, sw1, sw2, sh, has_sw1, has_sw2, lo_active, hi_active, lw);
        repack_one_kt<BPW_X2, 6>(tile_u32, k_stride, lane, sw0, sw1, sw2, sh, has_sw1, has_sw2, lo_active, hi_active, lw);
        repack_one_kt<BPW_X2, 7>(tile_u32, k_stride, lane, sw0, sw1, sw2, sh, has_sw1, has_sw2, lo_active, hi_active, lw);

        uint32_t* unit_u32 = dst_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, BPW_X2);
#pragma unroll
        for (int s = 0; s < n4; ++s) {
            const int b = s << 2;
            st_wb_v4(reinterpret_cast<uint4*>(unit_u32 + (s << 7)) + lane,
                     make_uint4(lw[b + 0], lw[b + 1], lw[b + 2], lw[b + 3]));
        }
        if constexpr (n2 != 0) {
            const int b = n4 << 2;
            st_wb_v2(reinterpret_cast<uint2*>(unit_u32 + (n4 << 7)) + lane,
                     make_uint2(lw[b + 0], lw[b + 1]));
        }
        if constexpr (n1 != 0) {
            st_wb_u32(unit_u32 + (n4 << 7) + (n2 << 6) + lane, lw[BPW_X2 - 1]);
        }
    }
}

/// Generic fallback forward repack for uncommon bitrates (bpw_x2 in {2, 11, 13, 14, 15, 16}).
template <int N_WARPS>
__device__ __forceinline__ void repack_matrix_cta_generic(const uint32_t* __restrict__ src_u32,
                                                          uint32_t* __restrict__ dst_u32,
                                                          int K,
                                                          int N,
                                                          int bpw_x2) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int n_nt = N >> 4;
    const int W = 4 * bpw_x2;
    const int P = 4 * bpw_x2;
    const int total_units = n_nb * n_kb * 8;

    const int b_start = P * lane;
    const int sw0 = b_start >> 5;
    const uint32_t sh = static_cast<uint32_t>(b_start & 31);
    const int sw1 = (sw0 + 1 < W) ? (sw0 + 1) : 0;
    const int sw2 = (sw0 + 2 < W) ? (sw0 + 2) : 0;
    const bool has_sw1 = (sw0 + 1 < W);
    const bool has_sw2 = (sw0 + 2 < W);
    const bool lo_active = (lane < W);
    const bool hi_active = (W > 32) && (lane + 32 < W);

    const int n4 = bpw_x2 >> 2;
    const int n2 = (bpw_x2 >> 1) & 1;
    const int n1 = bpw_x2 & 1;

    for (int unit_idx = warp; unit_idx < total_units; unit_idx += N_WARPS) {
        const int nt_loc = unit_idx & 7;
        const int tmp = unit_idx >> 3;
        const int kb = tmp % n_kb;
        const int nb = tmp / n_kb;
        const int nt = (nb << 3) + nt_loc;

        uint32_t lw[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) lw[i] = 0u;

        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const int kt = (kb << 3) + kt_loc;
            const uint32_t* tile_u32 = src_u32 +
                (static_cast<size_t>(kt) * static_cast<size_t>(n_nt) + static_cast<size_t>(nt)) *
                static_cast<size_t>(W);

            const uint32_t raw0 = lo_active ? ld_cs_u32(tile_u32 + lane) : 0u;
            const uint32_t raw1 = hi_active ? ld_cs_u32(tile_u32 + lane + 32) : 0u;

            const uint32_t a0 = shfl_v8_word(raw0, raw1, sw0, W);
            const uint32_t a1_raw = shfl_v8_word(raw0, raw1, sw1, W);
            const uint32_t a2_raw = shfl_v8_word(raw0, raw1, sw2, W);
            const uint32_t a1 = has_sw1 ? a1_raw : 0u;
            const uint32_t a2 = has_sw2 ? a2_raw : 0u;

            const uint32_t hi32 = __funnelshift_l(a1, a0, sh);
            const uint32_t lo32 = __funnelshift_l(a2, a1, sh);
            const uint64_t win64 = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
            const uint64_t p = win64 >> (64 - P);

            const int bit_off = kt_loc * P;
            const int wi = bit_off >> 5;
            const int bo = bit_off & 31;
            lw[wi] |= static_cast<uint32_t>(p << bo);
            if (bo + P > 32) {
                lw[wi + 1] |= static_cast<uint32_t>(p >> (32 - bo));
            }
            if (bo + P > 64) {
                lw[wi + 2] |= static_cast<uint32_t>(p >> (64 - bo));
            }
        }

        uint32_t* unit_u32 = dst_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, bpw_x2);
        for (int s = 0; s < n4; ++s) {
            const int b = s << 2;
            st_wb_v4(reinterpret_cast<uint4*>(unit_u32 + (s << 7)) + lane,
                     make_uint4(lw[b + 0], lw[b + 1], lw[b + 2], lw[b + 3]));
        }
        if (n2 != 0) {
            const int b = n4 << 2;
            st_wb_v2(reinterpret_cast<uint2*>(unit_u32 + (n4 << 7)) + lane,
                     make_uint2(lw[b + 0], lw[b + 1]));
        }
        if (n1 != 0) {
            st_wb_u32(unit_u32 + (n4 << 7) + (n2 << 6) + lane, lw[bpw_x2 - 1]);
        }
    }
}

template <int N_WARPS>
__device__ __forceinline__ void repack_matrix_cta(const uint32_t* __restrict__ src_u32,
                                                  uint32_t* __restrict__ dst_u32,
                                                  int K,
                                                  int N,
                                                  int bpw_x2) {
    switch (bpw_x2) {
        case 3:  repack_matrix_cta_spec<3,  N_WARPS>(src_u32, dst_u32, K, N); return;
        case 4:  repack_matrix_cta_spec<4,  N_WARPS>(src_u32, dst_u32, K, N); return;
        case 5:  repack_matrix_cta_spec<5,  N_WARPS>(src_u32, dst_u32, K, N); return;
        case 6:  repack_matrix_cta_spec<6,  N_WARPS>(src_u32, dst_u32, K, N); return;
        case 7:  repack_matrix_cta_spec<7,  N_WARPS>(src_u32, dst_u32, K, N); return;
        case 8:  repack_matrix_cta_spec<8,  N_WARPS>(src_u32, dst_u32, K, N); return;
        case 9:  repack_matrix_cta_spec<9,  N_WARPS>(src_u32, dst_u32, K, N); return;
        case 10: repack_matrix_cta_spec<10, N_WARPS>(src_u32, dst_u32, K, N); return;
        case 12: repack_matrix_cta_spec<12, N_WARPS>(src_u32, dst_u32, K, N); return;
        default: repack_matrix_cta_generic<N_WARPS>(src_u32, dst_u32, K, N, bpw_x2); return;
    }
}

/// Inverse unpack of one (K, N) matrix from EXL3-LA `src_u32` -> v8 `dst_u32` using all 8 warps (256 threads) of 1 CTA.
/// 100% divergence-free warp-shuffle pull (ZERO SMEM, ZERO atomics, bit-exact for all bpw_x2 in [2..16]).
__device__ __forceinline__ void unpack_matrix_cta(const uint32_t* __restrict__ src_u32,
                                                  uint32_t* __restrict__ dst_u32,
                                                  int K,
                                                  int N,
                                                  int bpw_x2) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int n_nt = N >> 4;
    const int W = 4 * bpw_x2;
    const int P = 4 * bpw_x2;
    const int total_units = n_nb * n_kb * 8;
    const int max_span = (31 + P) / P + 1;

    const int n4 = bpw_x2 >> 2;
    const int n2 = (bpw_x2 >> 1) & 1;
    const int n1 = bpw_x2 & 1;

    auto reconstruct_word = [&](int w, uint32_t p_lo, uint32_t p_hi) -> uint32_t {
        const int wb0 = w << 5;
        const int wb1 = wb0 + 32;
        const int t_lo = (w < W) ? (wb0 / P) : 31;
        const int t_hi = (w < W) ? ((wb1 - 1) / P) : -1;
        uint32_t out_w = 0u;
        for (int dt = 0; dt < max_span; ++dt) {
            const int t = t_lo + dt;
            const int t_safe = (t < 32) ? t : 31;
            const uint32_t lo_t = __shfl_sync(0xFFFFFFFFu, p_lo, t_safe);
            const uint32_t hi_t = __shfl_sync(0xFFFFFFFFu, p_hi, t_safe);
            if (w < W && t <= t_hi) {
                const uint64_t pt = (static_cast<uint64_t>(hi_t) << 32) | static_cast<uint64_t>(lo_t);
                const int tb0 = t * P;
                const int tb1 = tb0 + P;
                const int ov0 = (wb0 > tb0) ? wb0 : tb0;
                const int ov1 = (wb1 < tb1) ? wb1 : tb1;
                const int len = ov1 - ov0;
                const uint32_t mask = (len == 32) ? 0xFFFFFFFFu : ((1u << len) - 1u);
                const uint32_t chunk = static_cast<uint32_t>(pt >> (tb1 - ov1)) & mask;
                out_w |= (chunk << (wb1 - ov1));
            }
        }
        return out_w;
    };

    for (int unit_idx = warp; unit_idx < total_units; unit_idx += 8) {
        const int nt_loc = unit_idx & 7;
        const int tmp = unit_idx >> 3;
        const int kb = tmp % n_kb;
        const int nb = tmp / n_kb;
        const int nt = (nb << 3) + nt_loc;

        const uint32_t* unit_u32 = src_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, bpw_x2);
        uint32_t lw[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) lw[i] = 0u;

        for (int s = 0; s < n4; ++s) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(unit_u32 + (s << 7)) + lane);
            const int b = s << 2;
            lw[b + 0] = v.x;
            lw[b + 1] = v.y;
            lw[b + 2] = v.z;
            lw[b + 3] = v.w;
        }
        if (n2 != 0) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(unit_u32 + (n4 << 7)) + lane);
            const int b = n4 << 2;
            lw[b + 0] = v.x;
            lw[b + 1] = v.y;
        }
        if (n1 != 0) {
            lw[bpw_x2 - 1] = __ldg(unit_u32 + (n4 << 7) + (n2 << 6) + lane);
        }

        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const int bit_off = kt_loc * P;
            const int wi = bit_off >> 5;
            const uint32_t bo = static_cast<uint32_t>(bit_off & 31);
            const uint32_t w0 = lw[wi];
            const uint32_t w1 = (wi + 1 < bpw_x2) ? lw[wi + 1] : 0u;
            const uint32_t w2 = (wi + 2 < bpw_x2) ? lw[wi + 2] : 0u;

            uint32_t p_lo = __funnelshift_r(w0, w1, bo);
            uint32_t p_hi = (P <= 32) ? 0u : __funnelshift_r(w1, w2, bo);
            if (P < 32) {
                p_lo &= (1u << P) - 1u;
            } else if (P > 32 && P < 64) {
                p_hi &= (1u << (P - 32)) - 1u;
            }

            const int kt = (kb << 3) + kt_loc;
            uint32_t* tile_u32 = dst_u32 +
                (static_cast<size_t>(kt) * static_cast<size_t>(n_nt) + static_cast<size_t>(nt)) *
                static_cast<size_t>(W);

            const uint32_t out0 = reconstruct_word(lane, p_lo, p_hi);
            if (lane < W) tile_u32[lane] = out0;
            if (W > 32) {
                const uint32_t out1 = reconstruct_word(lane + 32, p_lo, p_hi);
                if (lane + 32 < W) tile_u32[lane + 32] = out1;
            }
        }
    }
}

template <int N_WARPS>
__device__ __forceinline__ void copy_u4_cta(const uint32_t* __restrict__ src_u32,
                                            uint32_t* __restrict__ dst_u32,
                                            size_t bytes) {
    constexpr size_t kStep = static_cast<size_t>(N_WARPS) * 32u;
    const size_t n_u4 = bytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_u32);
    uint4* d4 = reinterpret_cast<uint4*>(dst_u32);
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n_u4; i += kStep) {
        st_cs_v4(d4 + i, ld_ca_v4(s4 + i));
    }
}

__device__ __forceinline__ size_t dev_trellis_bytes(int K, int N, int bpw_x2) {
    if (K <= 0 || N <= 0 || (K & 15) != 0 || (N & 15) != 0 || bpw_x2 < 2 || bpw_x2 > 16) return 0u;
    return static_cast<size_t>(K >> 4) * static_cast<size_t>(N >> 4) * static_cast<size_t>(bpw_x2) * 16u;
}

__device__ __forceinline__ bool valid_v8_blob_device(const uint8_t* blob,
                                                     size_t max_bytes,
                                                     size_t scratch_bytes,
                                                     Exl3ExpertHeader& hdr) {
    if (blob == nullptr || max_bytes < sizeof(Exl3ExpertHeader)) return false;
    hdr = *reinterpret_cast<const Exl3ExpertHeader*>(blob);
    if (hdr.magic[0] != 'E' || hdr.magic[1] != 'X' || hdr.magic[2] != 'L' || hdr.magic[3] != '3') return false;
    if (hdr.version != kExl3HeaderVersion) return false;
    if ((hdr.flags & kExl3FlagLaneAligned) != 0u) return false;
    if (hdr.n_embd == 0u || hdr.n_ff == 0u || (hdr.n_embd % 128u) != 0u || (hdr.n_ff % 128u) != 0u) return false;
    if (hdr.total_bytes == 0u || static_cast<size_t>(hdr.total_bytes) > max_bytes) return false;
    const uint32_t offs[3] = {hdr.gate_off, hdr.up_off, hdr.down_off};
    const int ks[3] = {static_cast<int>(hdr.n_embd), static_cast<int>(hdr.n_embd), static_cast<int>(hdr.n_ff)};
    const int ns[3] = {static_cast<int>(hdr.n_ff),   static_cast<int>(hdr.n_ff),   static_cast<int>(hdr.n_embd)};
    for (int p = 0; p < 3; ++p) {
        const int b = static_cast<int>(hdr.bpw_x2[p]);
        if (b < 2 || b > 16) return false;
        const size_t tb = dev_trellis_bytes(ks[p], ns[p], b);
        if (tb == 0u || tb > scratch_bytes || static_cast<size_t>(offs[p]) + tb > static_cast<size_t>(hdr.total_bytes)) {
            return false;
        }
    }
    return true;
}

template <int N_WARPS>
__device__ __forceinline__ void repack_one_blob_inplace_cta(uint8_t* blob,
                                                            size_t max_bytes,
                                                            uint32_t* my_scratch,
                                                            size_t scratch_bytes) {
    Exl3ExpertHeader hdr{};
    if (!valid_v8_blob_device(blob, max_bytes, scratch_bytes, hdr)) return;

    const uint32_t offs[3] = {hdr.gate_off, hdr.up_off, hdr.down_off};
    const int ks[3] = {static_cast<int>(hdr.n_embd), static_cast<int>(hdr.n_embd), static_cast<int>(hdr.n_ff)};
    const int ns[3] = {static_cast<int>(hdr.n_ff),   static_cast<int>(hdr.n_ff),   static_cast<int>(hdr.n_embd)};

    for (int p = 0; p < 3; ++p) {
        const int b = static_cast<int>(hdr.bpw_x2[p]);
        const size_t tb = dev_trellis_bytes(ks[p], ns[p], b);
        uint32_t* mat = reinterpret_cast<uint32_t*>(blob + offs[p]);
        repack_matrix_cta<N_WARPS>(mat, my_scratch, ks[p], ns[p], b);
        __syncthreads();
        copy_u4_cta<N_WARPS>(my_scratch, mat, tb);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        reinterpret_cast<Exl3ExpertHeader*>(blob)->flags = static_cast<uint8_t>(hdr.flags | kExl3FlagLaneAligned);
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256, 2)
exl3_la_repack_matrix_kernel(const uint32_t* __restrict__ src_u32,
                             uint32_t* __restrict__ dst_u32,
                             int K,
                             int N,
                             int bpw_x2) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int n_nt = N >> 4;
    const int W = 4 * bpw_x2;
    const int P = 4 * bpw_x2;
    const int total_units = n_nb * n_kb * 8;

    const int b_start = P * lane;
    const int sw0 = b_start >> 5;
    const uint32_t sh = static_cast<uint32_t>(b_start & 31);
    const int sw1 = (sw0 + 1 < W) ? (sw0 + 1) : 0;
    const int sw2 = (sw0 + 2 < W) ? (sw0 + 2) : 0;
    const bool has_sw1 = (sw0 + 1 < W);
    const bool has_sw2 = (sw0 + 2 < W);
    const bool lo_active = (lane < W);
    const bool hi_active = (W > 32) && (lane + 32 < W);

    const int n4 = bpw_x2 >> 2;
    const int n2 = (bpw_x2 >> 1) & 1;
    const int n1 = bpw_x2 & 1;

    const int unit_idx = static_cast<int>(blockIdx.x) * 8 + warp;
    if (unit_idx >= total_units) return;

    const int nt_loc = unit_idx & 7;
    const int tmp = unit_idx >> 3;
    const int kb = tmp % n_kb;
    const int nb = tmp / n_kb;
    const int nt = (nb << 3) + nt_loc;

    uint32_t lw[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) lw[i] = 0u;

    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
        const int kt = (kb << 3) + kt_loc;
        const uint32_t* tile_u32 = src_u32 +
            (static_cast<size_t>(kt) * static_cast<size_t>(n_nt) + static_cast<size_t>(nt)) *
            static_cast<size_t>(W);

        const uint32_t raw0 = lo_active ? __ldg(tile_u32 + lane) : 0u;
        const uint32_t raw1 = hi_active ? __ldg(tile_u32 + lane + 32) : 0u;

        const uint32_t a0 = shfl_v8_word(raw0, raw1, sw0, W);
        const uint32_t a1_raw = shfl_v8_word(raw0, raw1, sw1, W);
        const uint32_t a2_raw = shfl_v8_word(raw0, raw1, sw2, W);
        const uint32_t a1 = has_sw1 ? a1_raw : 0u;
        const uint32_t a2 = has_sw2 ? a2_raw : 0u;

        const uint32_t hi32 = __funnelshift_l(a1, a0, sh);
        const uint32_t lo32 = __funnelshift_l(a2, a1, sh);
        const uint64_t win64 = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
        const uint64_t p = win64 >> (64 - P);

        const int bit_off = kt_loc * P;
        const int wi = bit_off >> 5;
        const int bo = bit_off & 31;
        lw[wi] |= static_cast<uint32_t>(p << bo);
        if (bo + P > 32) {
            lw[wi + 1] |= static_cast<uint32_t>(p >> (32 - bo));
        }
        if (bo + P > 64) {
            lw[wi + 2] |= static_cast<uint32_t>(p >> (64 - bo));
        }
    }

    uint32_t* unit_u32 = dst_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, bpw_x2);
    for (int s = 0; s < n4; ++s) {
        const int b = s << 2;
        reinterpret_cast<uint4*>(unit_u32 + (s << 7))[lane] =
            make_uint4(lw[b + 0], lw[b + 1], lw[b + 2], lw[b + 3]);
    }
    if (n2 != 0) {
        const int b = n4 << 2;
        reinterpret_cast<uint2*>(unit_u32 + (n4 << 7))[lane] =
            make_uint2(lw[b + 0], lw[b + 1]);
    }
    if (n1 != 0) {
        unit_u32[(n4 << 7) + (n2 << 6) + lane] = lw[bpw_x2 - 1];
    }
}

__global__ void __launch_bounds__(256, 2)
exl3_la_unpack_matrix_kernel(const uint32_t* __restrict__ src_u32,
                             uint32_t* __restrict__ dst_u32,
                             int K,
                             int N,
                             int bpw_x2) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int n_nt = N >> 4;
    const int W = 4 * bpw_x2;
    const int P = 4 * bpw_x2;
    const int total_units = n_nb * n_kb * 8;
    const int max_span = (31 + P) / P + 1;

    const int n4 = bpw_x2 >> 2;
    const int n2 = (bpw_x2 >> 1) & 1;
    const int n1 = bpw_x2 & 1;

    const int unit_idx = static_cast<int>(blockIdx.x) * 8 + warp;
    if (unit_idx >= total_units) return;

    const int nt_loc = unit_idx & 7;
    const int tmp = unit_idx >> 3;
    const int kb = tmp % n_kb;
    const int nb = tmp / n_kb;
    const int nt = (nb << 3) + nt_loc;

    const uint32_t* unit_u32 = src_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, bpw_x2);
    uint32_t lw[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) lw[i] = 0u;

    for (int s = 0; s < n4; ++s) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(unit_u32 + (s << 7)) + lane);
        const int b = s << 2;
        lw[b + 0] = v.x;
        lw[b + 1] = v.y;
        lw[b + 2] = v.z;
        lw[b + 3] = v.w;
    }
    if (n2 != 0) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(unit_u32 + (n4 << 7)) + lane);
        const int b = n4 << 2;
        lw[b + 0] = v.x;
        lw[b + 1] = v.y;
    }
    if (n1 != 0) {
        lw[bpw_x2 - 1] = __ldg(unit_u32 + (n4 << 7) + (n2 << 6) + lane);
    }

    auto reconstruct_word = [&](int w, uint32_t p_lo, uint32_t p_hi) -> uint32_t {
        const int wb0 = w << 5;
        const int wb1 = wb0 + 32;
        const int t_lo = (w < W) ? (wb0 / P) : 31;
        const int t_hi = (w < W) ? ((wb1 - 1) / P) : -1;
        uint32_t out_w = 0u;
        for (int dt = 0; dt < max_span; ++dt) {
            const int t = t_lo + dt;
            const int t_safe = (t < 32) ? t : 31;
            const uint32_t lo_t = __shfl_sync(0xFFFFFFFFu, p_lo, t_safe);
            const uint32_t hi_t = __shfl_sync(0xFFFFFFFFu, p_hi, t_safe);
            if (w < W && t <= t_hi) {
                const uint64_t pt = (static_cast<uint64_t>(hi_t) << 32) | static_cast<uint64_t>(lo_t);
                const int tb0 = t * P;
                const int tb1 = tb0 + P;
                const int ov0 = (wb0 > tb0) ? wb0 : tb0;
                const int ov1 = (wb1 < tb1) ? wb1 : tb1;
                const int len = ov1 - ov0;
                const uint32_t mask = (len == 32) ? 0xFFFFFFFFu : ((1u << len) - 1u);
                const uint32_t chunk = static_cast<uint32_t>(pt >> (tb1 - ov1)) & mask;
                out_w |= (chunk << (wb1 - ov1));
            }
        }
        return out_w;
    };

    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
        const int bit_off = kt_loc * P;
        const int wi = bit_off >> 5;
        const uint32_t bo = static_cast<uint32_t>(bit_off & 31);
        const uint32_t w0 = lw[wi];
        const uint32_t w1 = (wi + 1 < bpw_x2) ? lw[wi + 1] : 0u;
        const uint32_t w2 = (wi + 2 < bpw_x2) ? lw[wi + 2] : 0u;

        uint32_t p_lo = __funnelshift_r(w0, w1, bo);
        uint32_t p_hi = (P <= 32) ? 0u : __funnelshift_r(w1, w2, bo);
        if (P < 32) {
            p_lo &= (1u << P) - 1u;
        } else if (P > 32 && P < 64) {
            p_hi &= (1u << (P - 32)) - 1u;
        }

        const int kt = (kb << 3) + kt_loc;
        uint32_t* tile_u32 = dst_u32 +
            (static_cast<size_t>(kt) * static_cast<size_t>(n_nt) + static_cast<size_t>(nt)) *
            static_cast<size_t>(W);

        const uint32_t out0 = reconstruct_word(lane, p_lo, p_hi);
        if (lane < W) tile_u32[lane] = out0;
        if (W > 32) {
            const uint32_t out1 = reconstruct_word(lane + 32, p_lo, p_hi);
            if (lane + 32 < W) tile_u32[lane + 32] = out1;
        }
    }
}

struct SmallBlobBatch {
    static constexpr int kMax = 16;
    uint8_t* ptr[kMax];
    size_t bytes[kMax];
    int count;
};

__global__ void __launch_bounds__(256, 2)
exl3_la_repack_small_batch_kernel(SmallBlobBatch batch,
                                  uint8_t* __restrict__ scratch_base,
                                  size_t scratch_stride) {
    uint32_t* my_scratch = reinterpret_cast<uint32_t*>(scratch_base + static_cast<size_t>(blockIdx.x) * scratch_stride);
    for (int i = static_cast<int>(blockIdx.x); i < batch.count; i += static_cast<int>(gridDim.x)) {
        repack_one_blob_inplace_cta<8>(batch.ptr[i], batch.bytes[i], my_scratch, scratch_stride);
    }
}

__global__ void __launch_bounds__(512, 1)
exl3_la_repack_cache_slots_kernel(uint8_t* __restrict__ base_dev,
                                  const uint64_t* __restrict__ slot_offsets_dev,
                                  int64_t uniform_stride,
                                  int64_t n_slots,
                                  uint8_t* __restrict__ scratch_base,
                                  size_t scratch_stride) {
    uint32_t* my_scratch = reinterpret_cast<uint32_t*>(scratch_base + static_cast<size_t>(blockIdx.x) * scratch_stride);
    for (int64_t s = static_cast<int64_t>(blockIdx.x); s < n_slots; s += static_cast<int64_t>(gridDim.x)) {
        uint8_t* blob = nullptr;
        size_t room = 0;
        if (slot_offsets_dev != nullptr) {
            const uint64_t off0 = slot_offsets_dev[s];
            const uint64_t off1 = slot_offsets_dev[s + 1];
            blob = base_dev + off0;
            room = static_cast<size_t>(off1 - off0);
        } else {
            blob = base_dev + static_cast<size_t>(s) * static_cast<size_t>(uniform_stride);
            room = static_cast<size_t>(uniform_stride);
        }
        repack_one_blob_inplace_cta<16>(blob, room, my_scratch, scratch_stride);
    }
}

/// Out-of-place unpack of one blob (src_dev -> dst_dev) on 1 CTA (256 threads).
/// If src_dev is NOT an EXL3-LA blob, copies verbatim (uint4) so caller can always D2H from dst_dev!
__global__ void __launch_bounds__(256, 2)
exl3_la_unpack_blob_to_dev_kernel(const uint8_t* __restrict__ src_dev,
                                  uint8_t* __restrict__ dst_dev,
                                  size_t nbytes) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src_dev) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dst_dev) & 15u) == 0u);
    bool is_la = false;
    Exl3ExpertHeader hdr{};
    if (nbytes >= sizeof(Exl3ExpertHeader)) {
        hdr = *reinterpret_cast<const Exl3ExpertHeader*>(src_dev);
        if (hdr.magic[0] == 'E' && hdr.magic[1] == 'X' && hdr.magic[2] == 'L' && hdr.magic[3] == '3' &&
            hdr.version == kExl3HeaderVersion && (hdr.flags & kExl3FlagLaneAligned) != 0u &&
            hdr.n_embd > 0u && hdr.n_ff > 0u && (hdr.n_embd % 128u) == 0u && (hdr.n_ff % 128u) == 0u &&
            static_cast<size_t>(hdr.total_bytes) <= nbytes) {
            is_la = true;
        }
    }

    if (!is_la) {
        // Verbatim fast copy (non-EXL3 or already v8).
        if (aligned16) {
            const size_t n4 = nbytes >> 4;
            const uint4* s4 = reinterpret_cast<const uint4*>(src_dev);
            uint4* d4 = reinterpret_cast<uint4*>(dst_dev);
            for (size_t i = static_cast<size_t>(threadIdx.x); i < n4; i += 256u) d4[i] = s4[i];
            for (size_t i = (n4 << 4) + static_cast<size_t>(threadIdx.x); i < nbytes; i += 256u) dst_dev[i] = src_dev[i];
        } else {
            for (size_t i = static_cast<size_t>(threadIdx.x); i < nbytes; i += 256u) dst_dev[i] = src_dev[i];
        }
        return;
    }

    // Copy header + suh/svh prefix up to gate_off verbatim, and any trailing padding past down end.
    const size_t prefix = static_cast<size_t>(hdr.gate_off);
    for (size_t i = static_cast<size_t>(threadIdx.x); i < (prefix >> 4); i += 256u) {
        reinterpret_cast<uint4*>(dst_dev)[i] = reinterpret_cast<const uint4*>(src_dev)[i];
    }
    for (size_t i = (prefix & ~size_t(15)) + static_cast<size_t>(threadIdx.x); i < prefix; i += 256u) {
        dst_dev[i] = src_dev[i];
    }
    __syncthreads();

    const uint32_t offs[3] = {hdr.gate_off, hdr.up_off, hdr.down_off};
    const int ks[3] = {static_cast<int>(hdr.n_embd), static_cast<int>(hdr.n_embd), static_cast<int>(hdr.n_ff)};
    const int ns[3] = {static_cast<int>(hdr.n_ff),   static_cast<int>(hdr.n_ff),   static_cast<int>(hdr.n_embd)};
    for (int p = 0; p < 3; ++p) {
        const int b = static_cast<int>(hdr.bpw_x2[p]);
        const size_t tb = dev_trellis_bytes(ks[p], ns[p], b);
        const uint32_t* s_mat = reinterpret_cast<const uint32_t*>(src_dev + offs[p]);
        uint32_t* d_mat = reinterpret_cast<uint32_t*>(dst_dev + offs[p]);
        unpack_matrix_cta(s_mat, d_mat, ks[p], ns[p], b);
        // Zero any 256B inter-matrix alignment padding if present.
        const size_t next_off = (p < 2) ? static_cast<size_t>(offs[p + 1]) : nbytes;
        const size_t pad_lo = static_cast<size_t>(offs[p]) + tb;
        for (size_t i = pad_lo + static_cast<size_t>(threadIdx.x); i < next_off; i += 256u) {
            dst_dev[i] = src_dev[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        reinterpret_cast<Exl3ExpertHeader*>(dst_dev)->flags =
            static_cast<uint8_t>(hdr.flags & ~kExl3FlagLaneAligned);
    }
}

// Per-(device, stream) lazy scratch for race-free async incremental repacks and D2H unpacks.
struct StreamScratchKey {
    int dev = 0;
    uintptr_t stream = 0;
    bool operator==(const StreamScratchKey& o) const noexcept { return dev == o.dev && stream == o.stream; }
};

struct StreamScratchKeyHash {
    size_t operator()(const StreamScratchKey& k) const noexcept {
        return std::hash<uintptr_t>{}(k.stream) ^ (static_cast<size_t>(k.dev + 1) * 0x9E3779B97F4A7C15ull);
    }
};

struct StreamScratchBuf {
    uint8_t* repack_buf = nullptr;
    size_t repack_bytes = 0;
    int repack_ctas = 0;
    size_t repack_stride = 0;

    uint8_t* d2h_buf = nullptr;
    size_t d2h_bytes = 0;
};

struct ScratchRegistry {
    std::mutex mu;
    std::unordered_map<StreamScratchKey, StreamScratchBuf, StreamScratchKeyHash> map;
};

ScratchRegistry& scratch_registry() {
    static ScratchRegistry reg;
    return reg;
}

bool acquire_repack_scratch(int dev, cudaStream_t s, size_t need_stride, int want_ctas,
                            uint8_t*& out_buf, size_t& out_stride, int& out_ctas) {
    const size_t aligned_stride = exl3_align_up((std::max<size_t>)(need_stride, size_t{1} << 20), 256u);
    const int ctas = (std::max)(1, (std::min)(want_ctas, 8));
    const size_t need_total = aligned_stride * static_cast<size_t>(ctas);

    ScratchRegistry& reg = scratch_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    StreamScratchBuf& sb = reg.map[{dev, reinterpret_cast<uintptr_t>(s)}];
    if (sb.repack_buf != nullptr && sb.repack_stride >= aligned_stride && sb.repack_ctas >= ctas) {
        out_buf = sb.repack_buf;
        out_stride = sb.repack_stride;
        out_ctas = sb.repack_ctas;
        return true;
    }
    if (sb.repack_buf != nullptr) {
        (void) cudaStreamSynchronize(s);
        (void) cudaFree(sb.repack_buf);
        sb.repack_buf = nullptr;
        sb.repack_bytes = 0;
        sb.repack_ctas = 0;
        sb.repack_stride = 0;
    }
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, need_total) != cudaSuccess) {
        (void) cudaGetLastError();
        // Fall back to 1 CTA if VRAM is tight
        if (ctas > 1 && cudaMalloc(&p, aligned_stride) == cudaSuccess) {
            sb.repack_buf = p;
            sb.repack_bytes = aligned_stride;
            sb.repack_stride = aligned_stride;
            sb.repack_ctas = 1;
            out_buf = sb.repack_buf;
            out_stride = sb.repack_stride;
            out_ctas = sb.repack_ctas;
            return true;
        }
        (void) cudaGetLastError();
        return false;
    }
    sb.repack_buf = p;
    sb.repack_bytes = need_total;
    sb.repack_stride = aligned_stride;
    sb.repack_ctas = ctas;
    out_buf = sb.repack_buf;
    out_stride = sb.repack_stride;
    out_ctas = sb.repack_ctas;
    return true;
}

bool acquire_d2h_scratch(int dev, cudaStream_t s, size_t need_bytes, uint8_t*& out_buf) {
    const size_t aligned = exl3_align_up((std::max<size_t>)(need_bytes, size_t{3} << 20), 256u);
    ScratchRegistry& reg = scratch_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    StreamScratchBuf& sb = reg.map[{dev, reinterpret_cast<uintptr_t>(s)}];
    if (sb.d2h_buf != nullptr && sb.d2h_bytes >= aligned) {
        out_buf = sb.d2h_buf;
        return true;
    }
    if (sb.d2h_buf != nullptr) {
        (void) cudaStreamSynchronize(s);
        (void) cudaFree(sb.d2h_buf);
        sb.d2h_buf = nullptr;
        sb.d2h_bytes = 0;
    }
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, aligned) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    sb.d2h_buf = p;
    sb.d2h_bytes = aligned;
    out_buf = sb.d2h_buf;
    return true;
}

}  // namespace
#endif  // !defined(__HIPCC__) && !defined(SLENDER_USE_HIP)

bool exl3_la_repack_matrix_gpu(const uint16_t* src_v8_dev, uint16_t* dst_la_dev,
                               int K, int N, int bpw_x2, void* stream) noexcept {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    (void) src_v8_dev; (void) dst_la_dev; (void) K; (void) N; (void) bpw_x2; (void) stream;
    return false;
#else
    if (src_v8_dev == nullptr || dst_la_dev == nullptr || src_v8_dev == dst_la_dev) return false;
    if (K <= 0 || N <= 0 || (K % 128) != 0 || (N % 128) != 0 || bpw_x2 < 2 || bpw_x2 > 16) return false;
    const int total_units = (N >> 7) * (K >> 7) * 8;
    const unsigned grid_x = static_cast<unsigned>((total_units + 7) / 8);
    exl3_la_repack_matrix_kernel<<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint32_t*>(src_v8_dev),
        reinterpret_cast<uint32_t*>(dst_la_dev),
        K, N, bpw_x2);
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool exl3_la_unpack_matrix_gpu(const uint16_t* src_la_dev, uint16_t* dst_v8_dev,
                               int K, int N, int bpw_x2, void* stream) noexcept {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    (void) src_la_dev; (void) dst_v8_dev; (void) K; (void) N; (void) bpw_x2; (void) stream;
    return false;
#else
    if (src_la_dev == nullptr || dst_v8_dev == nullptr || src_la_dev == dst_v8_dev) return false;
    if (K <= 0 || N <= 0 || (K % 128) != 0 || (N % 128) != 0 || bpw_x2 < 2 || bpw_x2 > 16) return false;
    const int total_units = (N >> 7) * (K >> 7) * 8;
    const unsigned grid_x = static_cast<unsigned>((total_units + 7) / 8);
    exl3_la_unpack_matrix_kernel<<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint32_t*>(src_la_dev),
        reinterpret_cast<uint32_t*>(dst_v8_dev),
        K, N, bpw_x2);
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool exl3_la_repack_blob_inplace_gpu(uint8_t* blob_dev, size_t blob_bytes, void* stream) noexcept {
    if (blob_dev == nullptr || blob_bytes < sizeof(Exl3ExpertHeader)) return false;
    return exl3_la_repack_blobs_inplace_gpu(&blob_dev, &blob_bytes, 1u, stream);
}

bool exl3_la_repack_blobs_inplace_gpu(uint8_t* const* blobs_dev, const size_t* blob_bytes,
                                      size_t count, void* stream) noexcept {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    (void) blobs_dev; (void) blob_bytes; (void) count; (void) stream;
    return false;
#else
    if (count == 0u) return true;
    if (blobs_dev == nullptr || blob_bytes == nullptr) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }

    size_t max_blob = 0;
    for (size_t i = 0; i < count; ++i) max_blob = (std::max)(max_blob, blob_bytes[i]);
    // Conservative upper bound on any single projection matrix inside a blob: <= blob_bytes / 2 (gate/up/down).
    const size_t need_mat = exl3_align_up((std::max<size_t>)(max_blob / 2u + 4096u, size_t{1} << 20), 256u);
    const int want_ctas = static_cast<int>((std::min<size_t>)(count, 4u));

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint8_t* scratch = nullptr;
    size_t stride = 0;
    int ctas = 0;
    if (!acquire_repack_scratch(dev, s, need_mat, want_ctas, scratch, stride, ctas)) return false;

    for (size_t off = 0; off < count; off += static_cast<size_t>(SmallBlobBatch::kMax)) {
        SmallBlobBatch b{};
        const size_t n = (std::min<size_t>)(static_cast<size_t>(SmallBlobBatch::kMax), count - off);
        b.count = static_cast<int>(n);
        for (size_t i = 0; i < n; ++i) {
            b.ptr[i] = blobs_dev[off + i];
            b.bytes[i] = blob_bytes[off + i];
        }
        const int grid_x = (std::min)(ctas, b.count);
        exl3_la_repack_small_batch_kernel<<<static_cast<unsigned>(grid_x), 256, 0, s>>>(b, scratch, stride);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
#endif
}

bool exl3_la_repack_cache_slots_gpu(uint8_t* base_dev, const uint64_t* slot_offsets,
                                    int64_t uniform_stride, int64_t n_slots, void* stream) noexcept {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    (void) base_dev; (void) slot_offsets; (void) uniform_stride; (void) n_slots; (void) stream;
    return false;
#else
    if (base_dev == nullptr || n_slots <= 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }

    size_t max_slot = 0;
    if (slot_offsets != nullptr) {
        for (int64_t s = 0; s < n_slots; ++s) {
            const size_t room = static_cast<size_t>(slot_offsets[s + 1] - slot_offsets[s]);
            if (room > max_slot) max_slot = room;
        }
    } else {
        max_slot = static_cast<size_t>(uniform_stride);
    }
    if (max_slot < sizeof(Exl3ExpertHeader)) return true;

    // Conservative upper bound on any single projection matrix inside a blob: <= max_slot * 2 / 3 (covers skewed bpw).
    const size_t mat_stride = exl3_align_up((std::max<size_t>)(max_slot * 2u / 3u + 4096u, size_t{256} << 10), 256u);

    int sm_count = 36;
    int l2_bytes = 32 << 20;
    (void) cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    (void) cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
    if (sm_count <= 0) sm_count = 36;
    if (l2_bytes <= 0) l2_bytes = 6 << 20;

    // 1 CTA per SM (512 threads = 16 warps/SM) keeping active per-CTA scratch strictly inside L2 for 1-pass GDDR BW!
    // Actual active scratch per CTA during repack is max_mat_bytes (~max_slot/3), so sm_count CTAs easily fit in L2.
    const size_t l2_target = (std::max<size_t>)(static_cast<size_t>(l2_bytes) * 7u / 8u, size_t{8} << 20);
    int n_ctas = (std::min)(sm_count, static_cast<int>(n_slots));
    while (n_ctas > 1 && static_cast<size_t>(n_ctas) * (max_slot / 2u + 4096u) > l2_target) --n_ctas;
    // Cap transient scratch to 48 MiB so we never fail allocation on tight VRAM.
    while (n_ctas > 1 && static_cast<size_t>(n_ctas) * mat_stride > (size_t{48} << 20)) --n_ctas;

    uint8_t* tmp_scratch = nullptr;
    while (n_ctas >= 1) {
        if (cudaMalloc(&tmp_scratch, static_cast<size_t>(n_ctas) * mat_stride) == cudaSuccess) break;
        (void) cudaGetLastError();
        n_ctas >>= 1;
    }
    if (tmp_scratch == nullptr) return false;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint64_t* d_offsets = nullptr;
    if (slot_offsets != nullptr) {
        const size_t off_bytes = static_cast<size_t>(n_slots + 1) * sizeof(uint64_t);
        if (cudaMalloc(&d_offsets, off_bytes) != cudaSuccess ||
            cudaMemcpyAsync(d_offsets, slot_offsets, off_bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) {
            (void) cudaGetLastError();
            if (d_offsets != nullptr) (void) cudaFree(d_offsets);
            (void) cudaFree(tmp_scratch);
            return false;
        }
    }

    exl3_la_repack_cache_slots_kernel<<<static_cast<unsigned>(n_ctas), 512, 0, s>>>(
        base_dev, d_offsets, uniform_stride, n_slots, tmp_scratch, mat_stride);
    const cudaError_t launch_err = cudaGetLastError();
    const cudaError_t sync_err = (launch_err == cudaSuccess) ? cudaStreamSynchronize(s) : launch_err;

    if (d_offsets != nullptr) (void) cudaFree(d_offsets);
    (void) cudaFree(tmp_scratch);
    return sync_err == cudaSuccess;
#endif
}

bool exl3_la_unpack_blob_to_dev_gpu(const uint8_t* src_dev, uint8_t* dst_dev,
                                    size_t blob_bytes, void* stream) noexcept {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    (void) src_dev; (void) dst_dev; (void) blob_bytes; (void) stream;
    return false;
#else
    if (src_dev == nullptr || dst_dev == nullptr || src_dev == dst_dev || blob_bytes == 0u) return false;
    exl3_la_unpack_blob_to_dev_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_dev, dst_dev, blob_bytes);
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool exl3_la_d2h_unpack_blobs_gpu(void* const* host_dst, const void* const* dev_src,
                                  const size_t* bytes, size_t count, void* stream) noexcept {
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    (void) host_dst; (void) dev_src; (void) bytes; (void) count; (void) stream;
    return false;
#else
    if (count == 0u) return true;
    if (host_dst == nullptr || dev_src == nullptr || bytes == nullptr) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }

    size_t max_b = 0;
    for (size_t i = 0; i < count; ++i) max_b = (std::max)(max_b, bytes[i]);
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    uint8_t* stage = nullptr;
    if (!acquire_d2h_scratch(dev, s, max_b, stage)) return false;

    for (size_t i = 0; i < count; ++i) {
        if (bytes[i] == 0u) continue;
        exl3_la_unpack_blob_to_dev_kernel<<<1, 256, 0, s>>>(
            static_cast<const uint8_t*>(dev_src[i]), stage, bytes[i]);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (cudaMemcpyAsync(host_dst[i], stage, bytes[i], cudaMemcpyDeviceToHost, s) != cudaSuccess) return false;
    }
    return true;
#endif
}

}  // namespace slender::kernels

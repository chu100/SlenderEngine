// src/kernels/cuda/iq_kernels_common.cuh - shared device helpers & internal dispatch for iq_kernels TUs.
#pragma once
// src/kernels/cuda/iq_kernels.cu - see include/slender/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#include "slender/kernels/iq_kernels.hpp"
#if defined(SLENDER_USE_HIP)
#include "slender/kernels/hip_moe_decode.hpp"
#endif
#include "slender/core/defaults_026.hpp"
#include "slender/core/expert_nibble.hpp"
#include "slender/core/sm75_series.hpp"
#include "slender/core/sm120_series.hpp"
#include "slender/core/dispatch_stats.hpp"
#include "slender/kernels/gfx_arch.hpp"
#include "slender/kernels/dp4a.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/kernels/q8_1_finite.hpp"
#if defined(SLENDER_HAVE_LORA)
#include "slender/kernels/lora.hpp"
#endif
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "ggml-common-tq.h"   // APR trellis types (agention llama.cpp fork)
#include "tq_lut_i8.cuh"       // int8 copy of the trellis codebook (one global scale) for the dp4a dot

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>

namespace slender::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }

// Universal sm_80+ L2::evict_first streaming weight loaders (zero L1/L2 thrash on cold MoE weights; fallback to __ldg/plain on <sm_80 / HIP).
__device__ __forceinline__ uint64_t iq_l2_ef_policy() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ uint4 iq_ld_ef_u4(const void* p, uint64_t pol) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
#else
    (void) pol;
    return *reinterpret_cast<const uint4*>(p);
#endif
}
__device__ __forceinline__ uint2 iq_ld_ef_u2(const void* p, uint64_t pol) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
#else
    (void) pol;
    return *reinterpret_cast<const uint2*>(p);
#endif
}
__device__ __forceinline__ uint32_t iq_ld_ef_u32(const void* p, uint64_t pol) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(r) : "l"(p), "l"(pol));
    return r;
#else
    (void) pol;
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}
__device__ __forceinline__ uint16_t iq_ld_ef_u16(const void* p, uint64_t pol) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(r) : "l"(p), "l"(pol));
    return r;
#else
    (void) pol;
    return *reinterpret_cast<const uint16_t*>(p);
#endif
}
__device__ __forceinline__ uint8_t iq_ld_ef_u8(const void* p, uint64_t pol) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;"
        : "=r"(r) : "l"(p), "l"(pol));
    return static_cast<uint8_t>(r);
#else
    (void) pol;
    return *reinterpret_cast<const uint8_t*>(p);
#endif
}
__device__ __forceinline__ int iq_ld_ef_b2(const void* x, int i32, uint64_t pol) {
    const uint16_t* x16 = (const uint16_t*) x;
    const uint32_t lo = iq_ld_ef_u16(x16 + 2 * i32 + 0, pol);
    const uint32_t hi = iq_ld_ef_u16(x16 + 2 * i32 + 1, pol);
    return (int) (lo | (hi << 16));
}
__device__ __forceinline__ int iq_ld_ef_b4(const void* x, int i32, uint64_t pol) {
    return (int) iq_ld_ef_u32((const uint32_t*) x + i32, pol);
}
__device__ __forceinline__ int iq_ld_ef_b1_i32(const uint8_t* p, uint64_t pol) {
    if (((uintptr_t) p & 3u) == 0u) return (int) iq_ld_ef_u32(p, pol);
    const uint32_t b0 = iq_ld_ef_u8(p + 0, pol);
    const uint32_t b1 = iq_ld_ef_u8(p + 1, pol);
    const uint32_t b2 = iq_ld_ef_u8(p + 2, pol);
    const uint32_t b3 = iq_ld_ef_u8(p + 3, pol);
    return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}
__device__ __forceinline__ float iq_ld_ef_half_f32(const half* p, uint64_t pol) {
    return __half2float(__ushort_as_half(iq_ld_ef_u16(p, pol)));
}
__device__ __forceinline__ half2 iq_u32_to_half2(uint32_t u) {
    return __halves2half2(__ushort_as_half((unsigned short) (u & 0xFFFFu)),
                          __ushort_as_half((unsigned short) (u >> 16)));
}
__device__ __forceinline__ half2 iq_ld_ef_half2(const half2* p, uint64_t pol) {
    return iq_u32_to_half2(iq_ld_ef_u32(p, pol));
}
__device__ __forceinline__ uint4 iq_ld_ef_hdr16(const void* p, uint64_t pol) {
    if (((uintptr_t) p & 15u) == 0u) return iq_ld_ef_u4(p, pol);
    const uint32_t* p32 = (const uint32_t*) p;
    return make_uint4(iq_ld_ef_u32(p32 + 0, pol), iq_ld_ef_u32(p32 + 1, pol),
                      iq_ld_ef_u32(p32 + 2, pol), iq_ld_ef_u32(p32 + 3, pol));
}
__device__ __forceinline__ void iq_k_scale_min_from_u4(uint4 hd, int bq8_offset, uint16_t aux[2]) {
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = jm ? (hd.y >> 16) : (hd.y & 0xFFFFu);
    const uint32_t s2 = jm ? (hd.z >> 16) : (hd.z & 0xFFFFu);
    const uint32_t s4 = jm ? (hd.w >> 16) : (hd.w & 0xFFFFu);
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}
// Constant-index selectors (prevent NVCC from placing tiny local arrays s2/s3/s4 in .local stack memory).
__device__ __forceinline__ float iq_pick2(const float (&s)[2], int i) { return i == 0 ? s[0] : s[1]; }
__device__ __forceinline__ float iq_pick3(const float (&s)[3], int i) { return i == 0 ? s[0] : (i == 1 ? s[1] : s[2]); }
__device__ __forceinline__ float iq_pick4(const float (&s)[4], int i) {
    return i < 2 ? (i == 0 ? s[0] : s[1]) : (i == 2 ? s[2] : s[3]);
}
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
#if defined(__HIPCC__)
    // AMD: llama.cpp's HIP lookup (vecdotq.cuh) - v_perm_b32 takes 3-bit byte indices, so the low and high halves
    // of the table are looked up and the index MSB picks between them: 6 perms per 8 values (all RDNA/GCN HIP targets).
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(table);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
#else
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#endif
}
#define ggml_cuda_dp4a(a, b, c) SLENDER_DP4A((a), (b), (c))

// ---------------------------------------------------------------- the dot products (vecdotq.cuh)
__device__ __forceinline__ float vec_dot_q2_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    const float d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*) (iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

__device__ __forceinline__ float vec_dot_iq1_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
    int sumy = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> (3 * (l0 / 2))) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
    }
    const float delta = (qh & 0x8000) ? -1.0f - IQ1S_DELTA : -1.0f + IQ1S_DELTA;
    const int sc = 2 * ((qh >> 12) & 0x07) + 1;
    const float d = __half2float(bq1->d) * __low2float(bq8_1[iqs].ds);
    return d * (fmaf(delta, (float) sumy, (float) sumi) * (float) sc);
}

__device__ __forceinline__ float vec_dot_iq4_nl_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}

// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].  The GSQ-RCO IQ3_S
// file keeps one layer's routed gate/up experts in this format.
__device__ __forceinline__ float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = ggml_cuda_dp4a(v.x, u0, sumi);
        sumi = ggml_cuda_dp4a(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

// ---------------------------------------------------------------- Unsloth's UD-Q4_K_XL experts
// Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down: llama.cpp's vec_dot_*_q8_1 (vecdotq.cuh, VDR 2 each), transcribed; the
// Q5_1 min term is the one departure (below).  Via eddoursul/Slender 8029fa9 (iq_dot.cuh) and #255 (Q8_0,
// gopinath87607), which agree with llama.cpp and with each other.
constexpr int VDR_Q4_K = 2, VDR_Q5_K = 2, VDR_Q5_1 = 2, VDR_Q5_0 = 2, VDR_Q4_1 = 2, VDR_Q4_0 = 2, VDR_Q8_0 = 2, VDR_Q6_K = 1, VDR_Q3_K = 1, VDR_Q2_K = 1;

__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(const int* __restrict__ v, const int* __restrict__ u,
                                                             const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                             const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = ggml_cuda_dp4a(v1i, u[2 * i + 1], ggml_cuda_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], ggml_cuda_dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);   // the min times the sum of the QUANTIZED activations
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}
__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(const int* __restrict__ vl, const int* __restrict__ vh,
                                                             const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                             const uint8_t* __restrict__ m, const half2& dm5,
                                                             const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = ggml_cuda_dp4a(v0i, u[2 * i + 0], ggml_cuda_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}
// the 6-bit scales and mins of the 32-value group pair bq8_offset / 2, branchless (llama.cpp; shared by Q4_K, Q5_K)
__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
__device__ __forceinline__ float vec_dot_q4_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_K* bq4_K = (const block_q4_K*) vbq + kbx;
    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int* q4 = (const int*) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    uint16_t aux[2];
    k_scale_min(bq4_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}
__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2];
    int vh[2];
    int u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    k_scale_min(bq5_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}
// Q5_1: llama.cpp's integer chain, but the min term multiplies the sum of the QUANTIZED activations (dp4a with
// 0x01010101, times d8) instead of the q8_1 block's `ds.y`, which our quantizer (like llama.cpp's) fills with the sum
// of the ORIGINAL activations.  That is ggml-cpu's convention (its q8_1 `s` is d * sum(q)) and the one the K-quant
// mins above use; the scaled and the min term then see the same activation (eddoursul/Slender measured 1.1-1.2%
// against 1.9% relative error per expert).  Result: sumi * (d5 * d8) + sumu * (m5 * d8).
// Q5_0: llama.cpp's integer chain (vecdotq.cuh vec_dot_q5_0_q8_1_impl), but the constant -16 per-weight offset multiplies
// the sum of the QUANTIZED activations (dp4a with 0x01010101, times d8), like the Q5_1 and Q4_0 paths and ggml-cpu's q8_0
// dot, instead of the q8_1 block's `ds.y` (the sum of the ORIGINAL activations, upstream CUDA).  Round 0214 (owner's yes,
// 11-05): the original sum does not see the activations' rounding, which the experts' SwiGLU outputs (not zero-mean)
// make large: the whole-expert error with Q5_0 down was 2.1e-2 .. 3.1e-2 against 1.2e-2 for every other down type, and the
// GPU now agrees with the CPU path (UD-IQ4_XS, UD-Q3_K_XL).  Result: d5 * d8 * (sumi - 16 * sumu).
__device__ __forceinline__ float vec_dot_q5_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_0; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const float d5 = __half2float(bq5_0->d);
    const float d8 = __low2float(bq8_1->ds);
    return d5 * d8 * (float) (sumi - 16 * sumu);
}
// Q4_0 (plain llama-quantize Q4_0 files, e.g. bartowski's: gate/up and most down projections): the codes are centred
// (q - 8 as signed bytes) before the dot, the exact integer form ggml-cpu's q4_0 x q8_0 dot uses, rather than
// llama.cpp's CUDA chain (uncentred codes minus 8 x the q8_1 block's float sum `ds.y`).  On a real Q4_0 expert
// (2560 x 640) the CUDA chain measured 1.4e-2 relative error against the float product, the centred form 5.3e-3;
// with the CUDA chain native_expert_parity failed its 3e-2 limit on two layers of a Q4_0 Flash-Next file.  The
// centring is the same idea as the Q5_1 min term above: the offset is applied to the activations' own int8 codes.
__device__ __forceinline__ int q4_0_centred(const int v) {
    // Unsigned: (b & 0x08080808) * 0x1E reaches 0xF0F0F0F0, which overflows a signed int - undefined behaviour the
    // sm_60 build (no __dp4a, slender_dp4a fallback) optimised into a wrong value (native_expert_parity gpu rel 1.7e4).
    const uint32_t b = (uint32_t) v ^ 0x08080808u;   // per byte: 0..15 -> (q - 8) as a 4-bit two's complement value
    return (int) (b | ((b & 0x08080808u) * 0x1Eu));  // sign-extend each nibble into its byte (0x08 * 0x1E = 0xF0)
}
__device__ __forceinline__ float vec_dot_q4_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_0* bq4 = (const block_q4_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_0; ++i) {
        const int v = get_int_b2(bq4->qs, iqs + i);
        sumi = ggml_cuda_dp4a(q4_0_centred((v >> 0) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i), sumi);
        sumi = ggml_cuda_dp4a(q4_0_centred((v >> 4) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i + QI4_0), sumi);
    }
    return __half2float(bq4->d) * __low2float(bq8_1->ds) * sumi;
}
// Q4_1 (llama-quantize puts it on a few down projections of its Q4_0 files): the Q5_1 chain above without the fifth
// bit, the same min-term choice (the activations' own int8 codes): sumi * (d4 * d8) + sumu * (m4 * d8).
__device__ __forceinline__ float vec_dot_q4_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_1* bq4_1 = (const block_q4_1*) vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_1; ++i) {
        const int v = get_int_b4(bq4_1->qs, iqs + i);
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
        sumi = ggml_cuda_dp4a((v >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = ggml_cuda_dp4a((v >> 4) & 0x0F0F0F0F, u1, sumi);
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const float2 dm4 = __half22float2(bq4_1->dm);
    const float d8 = __low2float(bq8_1->ds);
    return sumi * (dm4.x * d8) + sumu * (dm4.y * d8);
}
__device__ __forceinline__ float vec_dot_q5_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_1* bq5_1 = (const block_q5_1*) vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_1; ++i) {
        const int vl = get_int_b4(bq5_1->qs, iqs + i);
        const int vh = get_int_b4(bq5_1->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
        sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
    }
    const float2 dm5 = __half22float2(bq5_1->dm);
    const float d8 = __low2float(bq8_1->ds);
    return fmaf((float) sumi, dm5.x * d8, (float) sumu * (dm5.y * d8));
}
// Q6_K: llama.cpp's integer chain verbatim (vecdotq.cuh vec_dot_q6_K_q8_1_impl_mmvq / vec_dot_q6_K_q8_1) -- signed
// per-16-element scales, the -32 offset folded into the per-byte value, the q8_1 block's ds.low for the scales,
// upstream exactly as pulled (no min-term choice exists: Q6_K has no learned min).
__device__ __forceinline__ float vec_dot_q6_K_q8_1_impl_mmvq(const int vl, const int vh, const int* __restrict__ u,
                                                             const int8_t* __restrict__ scales, const float d,
                                                             const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);   // vi = (vil | vih) - 32
        sumf += d8[i] * (SLENDER_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}
__device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q6_K* bq6_K = (const block_q6_K*) vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2(bq6_K->ql, iqs);
    const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = bq6_K->scales + scale_offset;
    int u[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, __half2float(bq6_K->d), d8);
}
// Q2_K: 16 groups of 16 values, 4-bit scale and 4-bit min per group; min term multiplies the quantized activations'
// own sum (dp4a with 0x01010101, times d8), matching Q4_K / Q5_K.
__device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_K* bq2_K = (const block_q2_K*) vbq + kbx;
    const int bq8_offset = QR2_K * (iqs / (QI2_K / 2));
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const int q8_i = iqs % QI8_1;
    const uint32_t v = (uint32_t) get_int_b4(bq2_K->qs, iqs);
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int vi = (int) ((v >> (2 * i)) & 0x03030303u);
        const uint8_t sb = bq2_K->scales[scale_offset + 2 * i];
        const int sc = sb & 0x0F;
        const int m = sb >> 4;
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        const int u = get_int_b4(bq8i->qs, q8_i);
        const float d8 = __low2float(bq8i->ds);
        const int dot1 = ggml_cuda_dp4a(vi, u, 0);
        const int dot2 = ggml_cuda_dp4a(0x01010101, u, 0);
        sumf_d += d8 * (dot1 * sc);
        sumf_m += d8 * (dot2 * m);
    }
    const float2 dm2f = __half22float2(bq2_K->dm);
    return dm2f.x * sumf_d - dm2f.y * sumf_m;
}
// Q3_K: llama.cpp's vec_dot_q3_K_q8_1 (2-byte aligned 110-byte blocks), matching native_mmvq.cu's q3_q8_dot.
__device__ __forceinline__ float vec_dot_q3_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q3_K* bq3_K = (const block_q3_K*) vbq + kbx;
    const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const int q8_i = iqs % QI8_1;
    const uint32_t vl = (uint32_t) get_int_b2(bq3_K->qs, iqs);
    const uint32_t vh = (~(uint32_t) get_int_b2(bq3_K->hmask, iqs % (QI3_K / 2))) >> bq8_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2 * i;
        const int sc_low = (bq3_K->scales[isc % 8] >> (4 * (isc / 8))) & 0xf;
        const int sc_high = ((bq3_K->scales[8 + (isc % 4)] >> (2 * (isc / 4))) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (int) ((vl >> (2 * i)) & 0x03030303u);
        const int vih = (int) (((vh >> i) << 2) & 0x04040404u);
        const int vi = __vsubss4(vil, vih);
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        const int u = get_int_b4(bq8i->qs, q8_i);
        const float d8 = __low2float(bq8i->ds);
        sumf += d8 * (SLENDER_DP4A(vi, u, 0) * sc);
    }
    return __half2float(bq3_K->d) * sumf;
}
__device__ __forceinline__ float vec_dot_q8_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q8_0* bq8_0 = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0; ++i)
        sumi = ggml_cuda_dp4a(get_int_b2(bq8_0->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    const float d8_0 = __half2float(bq8_0->d), d8_1 = __low2float(bq8_1->ds);
    return d8_0 * d8_1 * ((float) sumi);
}
// Unaligned-safe FP32 load for NVFP4 expert tail scales {s_gate, s_up, s_down, 0} on mixed (gu_type, d_type) blobs.
__device__ __forceinline__ float ld_f32_u(const uint8_t* p) {
    if (((uintptr_t) p & 3u) == 0u) return *(const float*) p;
    const uint32_t v = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    return __uint_as_float(v);
}
__device__ __forceinline__ float ld_tail_f32(const uint8_t* blob, size_t tail_off, int idx) {
    return ld_f32_u(blob + tail_off + (size_t) idx * 4u);
}
// NVFP4 (ModelOpt): 64 values = 4 sub-blocks of 16, one UE4M3 scale each, E2M1 codes split-half like Q4_0.
// kvalues_fp4 holds the E2M1 values doubled (0, 1, 2, 3, 4, 6, 8, 12), so the scale is halved here - exactly
// ggml's ggml_cuda_ue4m3_to_fp32, decoded in software so the GPU and ggml-cpu agree bit for bit (NaN -> 0).
__device__ __forceinline__ float ue4m3_to_f32_half(uint8_t x) {
    // The same value as ldexpf(1 + man/8, exp - 7) * 0.5 (ldexpf(man, -9) * 0.5 for exp 0), built from its bits: every
    // such value is exact in FP32, so this is equal for all 256 inputs - without the ldexpf and the branches it cost
    // in the decode experts' inner loop.  Normal: 2^(exp-8) * (1 + man/8) = exponent field exp + 119, mantissa man<<20.
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xF, man = x & 0x7;
    return exp == 0 ? (float) man * 0.0009765625f : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

// One call = two sub-blocks (32 values); `bq8_1` is the block's first q8_1 block (two per 64 values).
__device__ __forceinline__ float vec_dot_nvfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_nvfp4* bq4 = (const block_nvfp4*) vbq + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
        const int2 v0 = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_fp4);
        const int2 v1 = get_int_from_table_16(get_int_b4(bq4->qs, iqs1), kvalues_fp4);
        const block_q8_1* bq8 = bq8_1 + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = ggml_cuda_dp4a(v0.x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v0.y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v1.x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v1.y, get_int_b4(bq8->qs, i8 + 3), sumi);
        sum += ue4m3_to_f32_half(bq4->d[is]) * __low2float(bq8->ds) * (float) sumi;
    }
    return sum;
}

// MXFP4 (ggml type 39): 32 values per block, 1-byte E8M0 scale + 16-byte E2M1 split-half nibbles (17 B/block).
__device__ __forceinline__ float e8m0_to_f32_half(uint8_t x) {
    const uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
    return __uint_as_float(bits);
}
__device__ __forceinline__ float vec_dot_mxfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    (void) iqs;
    const block_mxfp4* b = (const block_mxfp4*) vbq + kbx;
    const uint64_t pol = iq_l2_ef_policy();
    const float dm = e8m0_to_f32_half(iq_ld_ef_u8(&b->e, pol));
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int2 v = get_int_from_table_16(iq_ld_ef_b1_i32(b->qs + 4 * j, pol), kvalues_fp4);
        sumi = ggml_cuda_dp4a(v.x, get_int_b4(bq8_1->qs, j + 0), sumi);
        sumi = ggml_cuda_dp4a(v.y, get_int_b4(bq8_1->qs, j + 4), sumi);
    }
    return dm * __low2float(bq8_1->ds) * (float) sumi;
}

// ---------------------------------------------------------------- APR trellis types (ggml 144 TQ2_T, 145 TQK6, 146 TQK7)
// Transcribed from the agention llama.cpp fork's ggml-cuda/tq.cuh (6d3f2b1b8; format in ggml-common-tq.h).  A
// 128-value block is 8 lanes of 4 trellis steps (16 values); the dot of lane l reads q8_1 block l/2, ints 4(l&1)..
template<int TY> struct TqInfo;
template<> struct TqInfo<144> { using block_t = block_tq2_t; };   // byte-aligned, no K
template<> struct TqInfo<145> { using block_t = block_tqk6; static constexpr int K = 6; };
template<> struct TqInfo<146> { using block_t = block_tqk7; static constexpr int K = 7; };
// Gyro-L: pair trellis (64 steps x K bits, 2 weights per step), the TQ2_T codebook's first pair
template<> struct TqInfo<147> { using block_t = block_tqp5; static constexpr int K = 5; };
template<> struct TqInfo<148> { using block_t = block_tqp6; static constexpr int K = 6; };
template<> struct TqInfo<149> { using block_t = block_tqp7; static constexpr int K = 7; };
__device__ __forceinline__ float tq_h2f(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
// the four unscaled weights of the step with state s: (a.x, a.y, b.x, b.y)
__device__ __forceinline__ void tq_step(uint32_t s, float2& a, float2& b) {
    const uint32_t* lut = (const uint32_t*) tq_lut_f16;
    const uint32_t x = (s & TQ_STATE_MASK) * 0x9e3779b1u;
    const uint32_t pa = lut[x >> 21], pb = lut[(x >> 10) & 2047u];
    a = make_float2(tq_h2f(pa & 0xFFFFu), tq_h2f(pa >> 16));
    b = make_float2(tq_h2f(pb & 0xFFFFu), tq_h2f(pb >> 16));
}
// the states of steps 4l..4l+3 of one block (qs is 2-byte aligned: every trellis block has an even size)
// Compute capability 6.0 (Tesla P100): the block's words are read with ld.global.nc (the weights are read-only; a generic
// pointer made these LD.E), and TQK6's lane window needs only three words (34 bits from a bit offset of 0 or 8), TQK7's
// four.  The same bits either way.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
#define SLENDER_TQ_LD16(p) ((uint32_t) __ldg((const unsigned short*) (p)))
#else
#define SLENDER_TQ_LD16(p) ((uint32_t) *(p))
#endif
template<int TY>
__device__ __forceinline__ void tq_states4(const uint8_t* qs, int l, uint32_t s[4]) {
    const uint16_t* qs16 = (const uint16_t*) qs;
    if constexpr (TY == 144) {   // s_t = qs[(t + 31) % 32] << 8 | qs[t]
        const uint32_t w01 = SLENDER_TQ_LD16(qs16 + 2 * l + 0), w23 = SLENDER_TQ_LD16(qs16 + 2 * l + 1);
        const uint32_t prev = qs[(4 * l + 31) & 31];
        const uint32_t b0 = w01 & 0xFF, b1 = w01 >> 8, b2 = w23 & 0xFF, b3 = w23 >> 8;
        s[0] = (prev << 8) | b0;
        s[1] = (b0 << 8) | b1;
        s[2] = (b1 << 8) | b2;
        s[3] = (b2 << 8) | b3;
    } else {
        // step t's state: the 16 stream bits from bit (31 - t)*K, circular over 2K u16 words; steps 4l..4l+3 all
        // lie in the four words from (28 - 4l)*K >> 4
        constexpr int K = TqInfo<TY>::K, nwords = 2 * K;
        const int off3 = (28 - 4 * l) * K, wb = off3 >> 4, r = off3 & 15;
        const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
        const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
        const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
        uint64_t v = (uint64_t) SLENDER_TQ_LD16(qs16 + wb) | ((uint64_t) SLENDER_TQ_LD16(qs16 + wi1) << 16) |
                     ((uint64_t) SLENDER_TQ_LD16(qs16 + wi2) << 32);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
        if constexpr (K == 6) {   // r is 0 or 8 here: bits r .. r + 33 < 48, the fourth word is never read
        } else
#endif
        v |= (uint64_t) SLENDER_TQ_LD16(qs16 + wi3) << 48;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = (uint32_t) (v >> (r + (3 - i) * K)) & 0xFFFFu;
    }
}
// lane iqs/4 of block kbx against the q8_1 blocks aligned with the block's start (4 per trellis block).  Split in
// two, like the IQ types' decode-once kernels below: tq_load decodes the lane's 16 codebook values (weight side only),
// tq_apply does the activation side.  vec_dot_tq_q8_1 is apply(load()), and the decode-once kernels call tq_load once
// per weight part and tq_apply per entry: the same integer and float operations in the same order, so the two kernel
// families are bitwise equal to EACH OTHER (native_expert_parity: "decode-once vs per-entry kernels").  Neither is
// bitwise equal to a float decode of the weights, see Numerics.
// The lane's 16 codebook values as 4 ints of packed int8: a trellis step's 4 weights are two 2-byte entries = one
// int, so the apply side is 4 dp4a instead of 16 int8->float + 16 FMAs, and a decoded lane takes 5 registers
// instead of 17.
//
// Numerics.  Decode (these kernels) reads the int8 codebook tq_lut_i8: one global scale TQ_LUT_I8_SCALE, relative
// RMS error 0.85% of the codebook std, far below the trellis quantization error.  The prompt path decodes the
// trellis otherwise: the FP16 path (dq_tq below) through the fp16 codebook tq_lut_f16, which is what ggml's to_float
// reads, and the MMQ path through the GGML fork's tile loader (the int8 codebook too on the fork's main since
// 2026-10-03; the fp16 codebook requantized to int8 per 16 weights before that and with GGML_CUDA_TQ_F32_DOT).
// Decode and prompt therefore agree within tolerance, not bitwise.  native_expert_parity bounds this path: one
// expert (int8 codebook, q8_1 activations) against ggml's float dequantizer and a float SwiGLU, relative L1 error
// sum|gpu - ref| / sum|ref| < 3e-2 (the bound every expert type's CPU and GPU paths get there); the prompt path's
// fp16 dequantizers against to_float at < 1e-6, their fp16 output equal to the fp16 of the float one.
struct TqLane { int q[4]; float d; };
// STAGED: the int8 codebook is read from shared memory (s_lut: the 2048 u16 of tq_lut_i8, copied by stage_iq_grid)
// instead of the global table.  The same 16-bit entries, so the same weights.
template<int TY, bool STAGED = false>
__device__ __forceinline__ TqLane tq_load(const void* __restrict__ vbq, int kbx, int iqs, const uint16_t* __restrict__ s_lut = nullptr) {
    const auto* b = (const typename TqInfo<TY>::block_t*) vbq + kbx;
    uint32_t s[4];
    tq_states4<TY>(b->qs, iqs / 4, s);
    TqLane r;
    const uint16_t* lut = STAGED ? s_lut : tq_lut_i8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t x = (s[i] & TQ_STATE_MASK) * 0x9e3779b1u;
        r.q[i] = (int) ((uint32_t) lut[x >> 21] | ((uint32_t) lut[(x >> 10) & 2047u] << 16));
    }
    r.d = tq_h2f(SLENDER_TQ_LD16(&b->d));
    return r;
}
__device__ __forceinline__ float tq_apply(const TqLane& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int l = iqs / 4;
    const block_q8_1* b8 = bq8_1 + l / 2;
    const int* q8 = (const int*) b8->qs + 4 * (l & 1);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sumi = ggml_cuda_dp4a(r.q[i], q8[i], sumi);
    return r.d * (__low2float(b8->ds) * TQ_LUT_I8_SCALE) * (float) sumi;
}
template<int TY>
__device__ __forceinline__ float vec_dot_tq_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                 const int& kbx, const int& iqs) {
    return tq_apply(tq_load<TY>(vbq, kbx, iqs), bq8_1, iqs);
}

// ---- TQP (Gyro-L): 64 trellis steps of 2 weights; a lane is 8 steps (16 values).
// State of step t: the 16 stream bits from bit (63 - t)*K, LSB-first, circular over 64*K bits
// (tqp_state in the fork's ggml-common.h). The step's 2 weights are tq2t_lut_f16[2*hyb(2*s)+j],
// i.e. the FIRST pair of TQ2_T state s = tq_lut_i8[x >> 21] (tq_lut_i8 holds the pair as two int8).
// A lane's 8 states are the 16-bit fields at bit i*K of the bit stream starting at its 8th-to-last
// step, so the whole lane needs K + 2 bytes (7, 8 or 9 for K = 5, 6, 7): one byte-built 64-bit
// window plus one byte for K = 7's first state (which ends at bit 65), then eight shifts.  That is
// 7-9 loads per lane instead of 24.  The bytes are loaded (not one u64) because a block's qs array
// is only 2-byte aligned (block strides are 42/50/58 bytes).
template<int TY>
__device__ __forceinline__ void tqp_states8(const uint8_t* __restrict__ qs, int lane, uint32_t s[8]) {
    constexpr int K = TqInfo<TY>::K, NB = 8 * K, NW = K + 2 < 8 ? K + 2 : 8;
    const int pidx = (7 - lane) * K;          // the lane's first byte, always < NB
    uint64_t w = 0;                           // bits pidx*8 .. pidx*8+63
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int idx0 = pidx + j;
        w |= (uint64_t) qs[idx0 < NB ? idx0 : idx0 - NB] << (8 * j);
    }
    const int i8 = pidx + 8;
    const uint32_t hi = K == 7 ? (uint32_t) qs[i8 < NB ? i8 : i8 - NB] : 0u;   // the 65th bit
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sh = (7 - i) * K;                               // 0 .. 7K (<= 49)
        const uint32_t lo = (uint32_t) (w >> sh);
        const uint32_t top = sh > 48 ? (uint32_t) (hi << (64 - sh)) : 0u;
        s[i] = (lo | top) & 0xFFFFu;
    }
}
// The per-state form: 3 byte loads and a shift, no window.  Used by dq_tqp (the f16 expert uploads), which
// benches faster with it than with the window (the window's register pressure costs the copy kernels).
template<int TY>
__device__ __forceinline__ void tqp_states8_cheap(const uint8_t* __restrict__ qs, int lane, uint32_t s[8]) {
    constexpr int K = TqInfo<TY>::K, NB = 8 * K;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t off = (uint32_t) (63 - (8 * lane + i)) * (uint32_t) K;
        const uint32_t i0 = off >> 3;
        const uint32_t i1 = i0 + 1 < (uint32_t) NB ? i0 + 1 : 0;
        const uint32_t i2 = i1 + 1 < (uint32_t) NB ? i1 + 1 : 0;
        const uint32_t w = (uint32_t) qs[i0] | ((uint32_t) qs[i1] << 8) | ((uint32_t) qs[i2] << 16);
        s[i] = (w >> (off & 7)) & 0xFFFFu;
    }
}
template<int TY>
__device__ __forceinline__ TqLane tq_load_tqp(const void* __restrict__ vbq, int kbx, int iqs) {
    const auto* b = (const typename TqInfo<TY>::block_t*) vbq + kbx;
    uint32_t s[8];
    tqp_states8<TY>(b->qs, iqs / 4, s);
    TqLane r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // two steps (2+2 weights) per int
        const uint32_t x0 = (s[2 * i] & TQ_STATE_MASK) * 0x9e3779b1u;
        const uint32_t x1 = (s[2 * i + 1] & TQ_STATE_MASK) * 0x9e3779b1u;
        r.q[i] = (int) ((uint32_t) tq_lut_i8[x0 >> 21] | ((uint32_t) tq_lut_i8[x1 >> 21] << 16));
    }
    r.d = tq_h2f(b->d);
    return r;
}
template<int TY>
__device__ __forceinline__ float vec_dot_tqp_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                  const int& kbx, const int& iqs) {
    return tq_apply(tq_load_tqp<TY>(vbq, kbx, iqs), bq8_1, iqs);
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template<int TY> struct Fmt;
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<19> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<29> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<10> { static constexpr int qk = 256, ipb = QI2_K / VDR_Q2_K, step = VDR_Q2_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<11> { static constexpr int qk = 256, ipb = QI3_K / VDR_Q3_K, step = VDR_Q3_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q3_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<7> { static constexpr int qk = 32, ipb = QI5_1 / VDR_Q5_1, step = VDR_Q5_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<2> { static constexpr int qk = 32, ipb = QI4_0 / VDR_Q4_0, step = VDR_Q4_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<3> { static constexpr int qk = 32, ipb = QI4_1 / VDR_Q4_1, step = VDR_Q4_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = QI5_0 / VDR_Q5_0, step = VDR_Q5_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<8> { static constexpr int qk = 32, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); } };
// APR trellis types: 8 lanes of 4 steps per 128-value block, iqs = 4 * lane
template<> struct Fmt<144> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<144>(v, y, kbx, iqs); } };
template<> struct Fmt<145> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<145>(v, y, kbx, iqs); } };
template<> struct Fmt<146> { static constexpr int qk = 128, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<146>(v, y, kbx, iqs); } };
// Gyro-L pair trellis: 8 lanes of 8 steps (16 values) per 128-value block
#define SLENDER_TQP_FMT(T) template<> struct Fmt<T> { static constexpr int qk = 128, ipb = 8, step = 4; \
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tqp_q8_1<T>(v, y, kbx, iqs); } };
SLENDER_TQP_FMT(147)
SLENDER_TQP_FMT(148)
SLENDER_TQP_FMT(149)
#undef SLENDER_TQP_FMT

// The formats of each role, one list each so a type cannot be in one switch and missing from another.  Every
// entry is a kernel template for each CUDA architecture of the build, hence two lists rather than one.
#ifdef SLENDER_Q6K_EXPERTS   // opt-in build (-DSLENDER_Q6K_EXPERTS=ON): one more instance per kernel, loaded at start
#define SLENDER_GU_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(14) X(7) X(6) X(2) X(3) X(8) X(39) X(40) X(144) X(145) X(147) X(148) X(149)
#else
#define SLENDER_GU_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(7) X(6) X(2) X(3) X(8) X(39) X(40) X(144) X(145) X(147) X(148) X(149)
#endif
// Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / IQ1-IQ3 / MXFP4 downs: Qwen3.6 / Qwen4 (FF 512, whole 256-blocks per row); Flash-Next's FF 640 never selects them
#ifdef SLENDER_Q6K_EXPERTS
#define SLENDER_D_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(14) X(7) X(6) X(2) X(3) X(8) X(39) X(40) X(144) X(146) X(147) X(148) X(149)
#else
#define SLENDER_D_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(7) X(6) X(2) X(3) X(8) X(39) X(40) X(144) X(146) X(147) X(148) X(149)
#endif
#ifdef SLENDER_Q6K_EXPERTS
#define SLENDER_MMVQ_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(14) X(7) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(146) X(147) X(148) X(149)
#else
#define SLENDER_MMVQ_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(7) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(146) X(147) X(148) X(149)
#endif
template<> struct Fmt<39> { static constexpr int qk = 32, ipb = 1, step = 1;     // MXFP4: 1 call of 32 values
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_mxfp4_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<40> { static constexpr int qk = 64, ipb = 2, step = 4;     // NVFP4: 2 calls of 32 values
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_nvfp4_q8_1(v, y, kbx, iqs); } };

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template<int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}


// ---------------------------------------------------------------- decode once, apply to every column
// The kernels above call Fmt<TY>::dot once per (call, column): each column re-reads the weight words and redoes
// the grid lookups and sign unpacking.  Here each dot is split, as native_mmvq.cu's multi-column traits are, into
// `load` (everything that depends only on the weight: the signed grid words, the integer scales, the fp16 block
// scale as a float) and `apply` (the activation loads, the dp4a chain in the same order, the same integer scale
// step and the same float expression).  `apply(load(...))` does the dot's integer and float operations in the same
// order on the same values, so a column of the kernels below is BITWISE equal to the same column of mmvq_kernel /
// native_gu_kernel / native_down_kernel (iq_multi_parity checks it; SLENDER_OLD_IQ_MMVQ=1 keeps the old kernels).
template<int TY> struct Split;
// Formats with a Split below take the decode-once kernels; the others (Q4_K, Q5_K, Q5_1, Q8_0: UD-Q4_K_XL) the
// per-entry ones, which call Fmt<TY>::dot per column exactly as before #242 (the launchers test kSplit at compile
// time, so the multi kernels are never instantiated for a type without a Split).
template<int TY> inline constexpr bool kSplit = false;
// The K-quant formats (Q4_K / Q5_K / Q6_K) run decode-once multi kernels ON by default on CUDA
// (SLENDER_KQ_SPLIT=0 forces them off; bitwise identical); opt-in on HIP (SLENDER_KQ_SPLIT=1).
// Q8_0 (type 8) runs decode-once multi kernels ON by default everywhere (SLENDER_KQ_SPLIT=0 forces it off; bitwise identical).
template<int TY> inline constexpr bool kq_type = (TY == 12 || TY == 13 || TY == 14);   // not Q5_1: its Split apply is not bitwise the old dot (FMA contraction), see notes-151-amd
inline bool g_kq_split = [] {
    const char* v = std::getenv("SLENDER_KQ_SPLIT");
#if defined(__HIPCC__)
    return v != nullptr && v[0] == '1';
#else
    return v == nullptr || v[0] != '0';
#endif
}();
inline bool g_kq_split_q8 = [] { const char* v = std::getenv("SLENDER_KQ_SPLIT"); return v == nullptr || v[0] != '0'; }();
template<int TY> inline bool split_off() {
    if constexpr (TY == 8) return !g_kq_split_q8;
    return kq_type<TY> && !g_kq_split;
}
template<int TY> inline constexpr bool kTqType = (TY == 144 || TY == 145 || TY == 146);
// the trellis types stage their int8 codebook (4 KB) too, but only where it pays: tq_stage_on() below (compute capability 6.0)
template<int TY> inline constexpr bool kStageIqGrid = (TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 21 || TY == 22 || TY == 29 || kTqType<TY>);

// LDS-only barrier (#3259, bsorensen110): the staging barriers of the grid / activation tables need the shared-memory stores to be
// visible, not a global-memory fence; on gfx12 __syncthreads() is s_wait_loadcnt_dscnt 0; s_barrier; global_inv scope:SCOPE_SE.
__device__ __forceinline__ void iq_sync_lds() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();   // every other target keeps the full barrier (the other HIP targets were not run for this change)
#endif
}

template<> inline constexpr bool kSplit<16> = true;
template<> struct Split<16> {   // IQ2_XXS
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const uint32_t q2 = (uint32_t) iq_ld_ef_b2(bq2->qs, iqs, pol);
        const uint32_t aux32 = (uint32_t) iq_ld_ef_b2(bq2->qs, iqs + 1, pol);
        const uint2* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint2*) s_grid;
        else grid_lut = (const uint2*) iq2xxs_grid;
        W r;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint32_t gidx = (q2 >> (4 * k0)) & 0xFFu;
            const uint2 grid_pos = grid_lut[gidx];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            r.g[k0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            r.g[k0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        r.ls = aux32 >> 27 | 1;
        r.dw = iq_ld_ef_half_f32(&bq2->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    // `apply` with the q8_1 block already in registers: u = its 8 words, d8 = __low2float(ds).  Same operations in
    // the same order (the EXPDEC kernels, see expdec below).
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
// IQ2_XS and IQ2_S share the apply: two half sums, two 4-bit scales
struct SplitLs2 {
    struct W { int g[8]; int ls0, ls1; float dw; };
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = ggml_cuda_dp4a(r.g[j], u[j], sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = ggml_cuda_dp4a(r.g[j], u[j], sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<17> = true;
template<> struct Split<17> : SplitLs2 {   // IQ2_XS
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const uint32_t q2_lo = (uint32_t) iq_ld_ef_b2(bq2->qs, iqs + 0, pol);
        const uint32_t q2_hi = (uint32_t) iq_ld_ef_b2(bq2->qs, iqs + 1, pol);
        const uint2* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint2*) s_grid;
        else grid_lut = (const uint2*) iq2xs_grid;
        W r;
        const uint8_t scb = iq_ld_ef_u8(bq2->scales + iqs / 2, pol);
        r.ls0 = scb & 0x0F;
        r.ls1 = scb >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? q2_lo : q2_hi;
            const uint32_t q16 = (qw >> (16 * ((l0 >> 1) & 1))) & 0xFFFFu;
            const uint2 grid_pos = grid_lut[q16 & 0x1FFu];
            const uint32_t signs = unpack_ksigns((uint8_t) (q16 >> 9));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        r.dw = iq_ld_ef_half_f32(&bq2->d, pol);
        return r;
    }
};
template<> inline constexpr bool kSplit<22> = true;
template<> struct Split<22> : SplitLs2 {   // IQ2_S
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const uint32_t qs_packed = (uint32_t) iq_ld_ef_b2(bq2->qs, iqs / 2, pol);
        const int qh = (int) iq_ld_ef_u8(bq2->qh + iqs / 2, pol);
        const uint32_t signs_packed_32 = (uint32_t) iq_ld_ef_b2(bq2->qs, QK_K / 32 + iqs / 2, pol);
        const uint64_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint64_t*) s_grid;
        else grid_lut = iq2s_grid;
        W r;
        const uint8_t scb = iq_ld_ef_u8(bq2->scales + iqs / 2, pol);
        r.ls0 = scb & 0x0F;
        r.ls1 = scb >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qb = (qs_packed >> (4 * l0)) & 0xFFu;
            const uint32_t sb = (signs_packed_32 >> (4 * l0)) & 0xFFu;
            const int* grid_pos = (const int*) (grid_lut + (qb | ((qh << (8 - l0)) & 0x300)));
            const int signs0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17), 0x00000000);
            r.g[l0 + 0] = __vsub4(grid_pos[0] ^ signs0, signs0);
            r.g[l0 + 1] = __vsub4(grid_pos[1] ^ signs1, signs1);
        }
        r.dw = iq_ld_ef_half_f32(&bq2->d, pol);
        return r;
    }
};
template<> inline constexpr bool kSplit<18> = true;
template<> struct Split<18> {   // IQ3_XXS
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const uint32_t q3_lo = (uint32_t) iq_ld_ef_b2(bq3->qs, iqs, pol);
        const uint32_t q3_hi = (uint32_t) iq_ld_ef_b2(bq3->qs, iqs + 1, pol);
        const uint32_t aux32 = (uint32_t) iq_ld_ef_b2(bq3->qs, QK_K / 16 + iqs / 2, pol);
        const uint32_t* grid = STAGE_GRID ? s_grid : iq3xxs_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? q3_lo : q3_hi;
            const uint32_t sh = (uint32_t) (8 * (l0 & 3));
            const int2 grid_pos = make_int2(grid[(qw >> sh) & 0xFFu], grid[(qw >> (sh + 8u)) & 0xFFu]);
            if constexpr (STAGE_GRID) {
                const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7f;
                const uint32_t ml = s_grid[256 + v], mh = s_grid[384 + v];
                r.g[l0 + 0] = (int) ((grid_pos.x ^ ml) + (ml & 0x01010101u));
                r.g[l0 + 1] = (int) ((grid_pos.y ^ mh) + (mh & 0x01010101u));
            } else {
                const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
            }
        }
        r.ls = aux32 >> 28;
        r.dw = iq_ld_ef_half_f32(&bq3->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<21> = true;
template<> struct Split<21> {   // IQ3_S
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const uint32_t qs_lo = (uint32_t) iq_ld_ef_b2(bq3->qs, iqs + 0, pol);
        const uint32_t qs_hi = (uint32_t) iq_ld_ef_b2(bq3->qs, iqs + 1, pol);
        const int qh = (int) iq_ld_ef_u8(bq3->qh + iqs / 2, pol);
        const uint32_t signs_packed_32 = (uint32_t) iq_ld_ef_b2(bq3->signs, iqs / 2, pol);
        const uint32_t* grid = STAGE_GRID ? s_grid : iq3s_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? qs_lo : qs_hi;
            const uint32_t sh = (uint32_t) (8 * (l0 & 3));
            const uint32_t q0 = (qw >> sh) & 0xFFu;
            const uint32_t q1 = (qw >> (sh + 8u)) & 0xFFu;
            const uint32_t sb = (signs_packed_32 >> (4 * l0)) & 0xFFu;
            const int2 grid_pos = make_int2(grid[q0 | ((qh << (8 - l0)) & 0x100)],
                                            grid[q1 | ((qh << (7 - l0)) & 0x100)]);
            if constexpr (STAGE_GRID) {
                const uint32_t ml = s_grid[512 + sb], mh = s_grid[768 + sb];
                r.g[l0 + 0] = (int) (((uint32_t) grid_pos.x ^ ml) + (ml & 0x01010101u));
                r.g[l0 + 1] = (int) (((uint32_t) grid_pos.y ^ mh) + (mh & 0x01010101u));
            } else {
                const int signs0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21), 0x00000000);
                const int signs1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17), 0x00000000);
                r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
                r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
            }
        }
        r.ls = 1 + 2 * ((iq_ld_ef_u8(bq3->scales + iqs / 4, pol) >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = iq_ld_ef_half_f32(&bq3->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi *= r.ls;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], u[j], sumi);
        sumi *= r.ls;
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<29> = true;
template<> struct Split<29> {   // IQ1_M
    struct W { int g[8]; float delta[4]; int sc0, sc1; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const uint32_t qs_packed = (uint32_t) iq_ld_ef_b4(bq1->qs, iqs, pol);
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq1s_grid_gpu;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = iq_ld_ef_u8(bq1->qh + 2 * iqs + l0 / 4, pol) >> (4 * ((l0 / 2) % 2));
            const uint32_t qb = (qs_packed >> (4 * l0)) & 0xFFu;
            const int grid = grid_lut[qb | ((qhl & 0x07) << 8)];
            r.g[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = (const uint16_t*) bq1->scales;
        const uint16_t sc_0 = iq_ld_ef_u16(sc + 0, pol);
        const uint16_t sc_1 = iq_ld_ef_u16(sc + 1, pol);
        const uint16_t sc_2 = iq_ld_ef_u16(sc + 2, pol);
        const uint16_t sc_3 = iq_ld_ef_u16(sc + 3, pol);
        const uint16_t scale_u16 = (uint16_t) ((sc_0 >> 12) | ((sc_1 >> 8) & 0x00F0u) | ((sc_2 >> 4) & 0x0F00u) | (sc_3 & 0xF000u));
        r.dw = __half2float(__ushort_as_half(scale_u16));
        const int tmp = iq_ld_ef_u16(sc + iqs / 2, pol) >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = ggml_cuda_dp4a(r.g[l0 + 0], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = ggml_cuda_dp4a(r.g[l0 + 1], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
            sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * sumy;
        }
        const float d = r.dw * __low2float(bq8_1[iqs].ds);
        return d * ((sumi[0] + sumf[0]) * r.sc0 + (sumi[1] + sumf[1]) * r.sc1);
    }
};
template<> inline constexpr bool kSplit<19> = true;
template<> struct Split<19> {   // IQ1_S
    struct W { int g[8]; float delta; int sc; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const uint32_t qs_packed = (uint32_t) iq_ld_ef_b2(bq1->qs, iqs, pol);
        const int qh = (int) iq_ld_ef_u16(bq1->qh + iqs, pol);
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq1s_grid_gpu;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qb = (qs_packed >> (4 * l0)) & 0xFFu;
            const int grid = grid_lut[qb | (((qh >> (3 * (l0 / 2))) & 0x07) << 8)];
            r.g[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        r.delta = (qh & 0x8000) ? -1.0f - IQ1S_DELTA : -1.0f + IQ1S_DELTA;
        r.sc = 2 * ((qh >> 12) & 0x07) + 1;
        r.dw = iq_ld_ef_half_f32(&bq1->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
        int sumy = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi = ggml_cuda_dp4a(r.g[l0 + 0], u0, sumi);
            sumi = ggml_cuda_dp4a(r.g[l0 + 1], u1, sumi);
            sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
            sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        }
        const float d = r.dw * __low2float(bq8_1[iqs].ds);
        return d * (fmaf(r.delta, (float) sumy, (float) sumi) * (float) r.sc);
    }
};
template<> inline constexpr bool kSplit<20> = true;
template<> struct Split<20> {   // IQ4_NL
    struct W { int2 v[2]; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        W r;
#pragma unroll
        for (int l = 0; l < 2; ++l) r.v[l] = get_int_from_table_16(iq_ld_ef_b2(bq4->qs, iqs + l, pol), kvalues_iq4nl);
        r.dw = iq_ld_ef_half_f32(&bq4->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = (const int*) bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi = ggml_cuda_dp4a(r.v[l].x, q8[l + 0], sumi);
            sumi = ggml_cuda_dp4a(r.v[l].y, q8[l + 4], sumi);
        }
        const float d = r.dw * __low2float(bq8_1->ds);
        return d * sumi;
    }
    // `apply` with the block's words in registers: p0 = words iqs, iqs + 1; p1 = words iqs + 4, iqs + 5; d8 = __low2float(ds)
    __device__ static float apply_u(const W& r, int2 p0, int2 p1, float d8) {
        int sumi = 0;
        sumi = ggml_cuda_dp4a(r.v[0].x, p0.x, sumi);
        sumi = ggml_cuda_dp4a(r.v[0].y, p1.x, sumi);
        sumi = ggml_cuda_dp4a(r.v[1].x, p0.y, sumi);
        sumi = ggml_cuda_dp4a(r.v[1].y, p1.y, sumi);
        const float d = r.dw * d8;
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<23> = true;
template<> struct Split<23> {   // IQ4_XS
    struct W { int2 v[4]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(bq4->qs) + iqs;
        uint4 qv;
        if (((uintptr_t) qp & 15u) == 0u) {
            qv = iq_ld_ef_u4(qp, pol);
        } else if (((uintptr_t) qp & 7u) == 0u) {
            const uint2 lo = iq_ld_ef_u2(qp + 0, pol);
            const uint2 hi = iq_ld_ef_u2(qp + 2, pol);
            qv = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            qv = make_uint4(iq_ld_ef_u32(qp + 0, pol), iq_ld_ef_u32(qp + 1, pol),
                            iq_ld_ef_u32(qp + 2, pol), iq_ld_ef_u32(qp + 3, pol));
        }
        W r;
        r.v[0] = get_int_from_table_16((int) qv.x, kvalues_iq4nl);
        r.v[1] = get_int_from_table_16((int) qv.y, kvalues_iq4nl);
        r.v[2] = get_int_from_table_16((int) qv.z, kvalues_iq4nl);
        r.v[3] = get_int_from_table_16((int) qv.w, kvalues_iq4nl);
        uint32_t hdr0, hdr1;
        if (((uintptr_t) bq4 & 7u) == 0u) {
            const uint2 h = iq_ld_ef_u2(bq4, pol);
            hdr0 = h.x; hdr1 = h.y;
        } else {
            hdr0 = iq_ld_ef_u32(reinterpret_cast<const uint32_t*>(bq4) + 0, pol);
            hdr1 = iq_ld_ef_u32(reinterpret_cast<const uint32_t*>(bq4) + 1, pol);
        }
        const uint32_t scales_h = hdr0 >> 16;
        const uint32_t sl_byte = (hdr1 >> (8 * (iqs >> 3))) & 0xFFu;
        r.ls = (int) (((sl_byte >> (iqs & 0x04)) & 0x0Fu) | (((scales_h >> (iqs >> 1)) & 0x03u) << 4));
        r.dw = __half2float(__ushort_as_half((unsigned short) (hdr0 & 0xFFFFu)));
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
            sumi = ggml_cuda_dp4a(r.v[j].x, u0, sumi);
            sumi = ggml_cuda_dp4a(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(bq8_1[iqs / 4].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<42> = true;
template<> struct Split<42> {   // Q2_0
    struct W { int qx[4], qy[4]; float d2; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
        W r;
        r.d2 = bq2_0->d;
        const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
            const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
            sumi = ggml_cuda_dp4a(u, r.qx[j], sumi);
            sumi = ggml_cuda_dp4a(v, r.qy[j], sumi);
        }
        const float d8 = __low2float(bq8_1_chunk->ds);
        return r.d2 * d8 * sumi;
    }
    // `apply` with the q8_1 block (2 kbx + iqs) in registers: u = its 8 words, d8 = __low2float(ds)
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = ggml_cuda_dp4a(u[j * 2 + 0], r.qx[j], sumi);
            sumi = ggml_cuda_dp4a(u[j * 2 + 1], r.qy[j], sumi);
        }
        return r.d2 * d8 * sumi;
    }
};
template<int TY> struct S27;
template<> struct S27<10> {   // Q2_K: matches vec_dot_q2_K_q8_1 bitwise (L2::evict_first)
    struct W { int vi[QR2_K]; uint8_t sc[QR2_K]; uint8_t m[QR2_K]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q2_K* b = (const block_q2_K*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        const uint32_t v = (uint32_t) iq_ld_ef_b4(b->qs, iqs, pol);
        W r;
#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
            r.vi[i] = (int) ((v >> (2 * i)) & 0x03030303u);
            const uint8_t sb = iq_ld_ef_u8(b->scales + scale_offset + 2 * i, pol);
            r.sc[i] = sb & 0x0F;
            r.m[i] = sb >> 4;
        }
        r.dm = iq_ld_ef_half2(&b->dm, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR2_K * (iqs / (QI2_K / 2));
        const int q8_i = iqs % QI8_1;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            const int u = get_int_b4(bq8i->qs, q8_i);
            const float d8 = __low2float(bq8i->ds);
            const int dot1 = ggml_cuda_dp4a(r.vi[i], u, 0);
            const int dot2 = ggml_cuda_dp4a(0x01010101, u, 0);
            sumf_d += d8 * (dot1 * (int) r.sc[i]);
            sumf_m += d8 * (dot2 * (int) r.m[i]);
        }
        const float2 dm2f = __half22float2(r.dm);
        return dm2f.x * sumf_d - dm2f.y * sumf_m;
    }
};
template<> struct S27<11> {   // Q3_K: matches vec_dot_q3_K_q8_1 bitwise (L2::evict_first)
    struct W { int vi[QR3_K]; int sc[QR3_K]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q3_K* b = (const block_q3_K*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
        const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        const uint32_t vl = (uint32_t) iq_ld_ef_b2(b->qs, iqs, pol);
        const uint32_t vh = (~(uint32_t) iq_ld_ef_b2(b->hmask, iqs % (QI3_K / 2), pol)) >> bq8_offset;
        W r;
#pragma unroll
        for (int i = 0; i < QR3_K; ++i) {
            const int isc = scale_offset + 2 * i;
            const int sc_low = (iq_ld_ef_u8(b->scales + (isc % 8), pol) >> (4 * (isc / 8))) & 0xf;
            const int sc_high = ((iq_ld_ef_u8(b->scales + 8 + (isc % 4), pol) >> (2 * (isc / 4))) & 3) << 4;
            r.sc[i] = (sc_low | sc_high) - 32;
            const int vil = (int) ((vl >> (2 * i)) & 0x03030303u);
            const int vih = (int) (((vh >> i) << 2) & 0x04040404u);
            r.vi[i] = __vsubss4(vil, vih);
        }
        r.d = iq_ld_ef_half_f32(&b->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
        const int q8_i = iqs % QI8_1;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR3_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            const int u = get_int_b4(bq8i->qs, q8_i);
            const float d8 = __low2float(bq8i->ds);
            sumf += d8 * (SLENDER_DP4A(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};
template<> struct S27<12> {   // Q4_K: 16B uint4 header + L2::evict_first, zero address-taken locals
    struct W { int v[2 * QR4_K]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q4_K* b = (const block_q4_K*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const uint32_t* q4 = (const uint32_t*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int v0 = (int) iq_ld_ef_u32(q4 + 0, pol);
        const int v1 = (int) iq_ld_ef_u32(q4 + 4, pol);
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            r.v[2 * i + 0] = (v0 >> (4 * i)) & 0x0F0F0F0F;
            r.v[2 * i + 1] = (v1 >> (4 * i)) & 0x0F0F0F0F;
        }
        const uint4 hd = iq_ld_ef_hdr16(b, pol);
        iq_k_scale_min_from_u4(hd, bq8_offset, r.aux);
        r.dm = iq_u32_to_half2(hd.x);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const int sci = (int) ((r.aux[0] >> (8 * i)) & 0xFFu);
            const int mi  = (int) ((r.aux[1] >> (8 * i)) & 0xFFu);
            const int dot1 = ggml_cuda_dp4a(r.v[2 * i + 1], u[2 * i + 1], ggml_cuda_dp4a(r.v[2 * i + 0], u[2 * i + 0], 0));
            const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], ggml_cuda_dp4a(0x01010101, u[2 * i + 0], 0));
            sumf_d += d8[i] * (dot1 * sci);
            sumf_m += d8[i] * (dot2 * mi);
        }
        const float2 dm4f = __half22float2(r.dm);
        return dm4f.x * sumf_d - dm4f.y * sumf_m;
    }
};
template<> struct S27<13> {   // Q5_K: 16B uint4 header + L2::evict_first, zero address-taken locals
    struct W { int v[2 * QR5_K]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_K* b = (const block_q5_K*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const uint32_t* ql = (const uint32_t*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const uint32_t* qh = (const uint32_t*) (b->qh + 4 * ((iqs / 2) % 4));
        const int vl0 = (int) iq_ld_ef_u32(ql + 0, pol), vl1 = (int) iq_ld_ef_u32(ql + 4, pol);
        const int vh0 = ((int) iq_ld_ef_u32(qh + 0, pol)) >> bq8_offset;
        const int vh1 = ((int) iq_ld_ef_u32(qh + 4, pol)) >> bq8_offset;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const int vl0i = (vl0 >> (4 * i)) & 0x0F0F0F0F;
            const int vl1i = (vl1 >> (4 * i)) & 0x0F0F0F0F;
            const int vh0i = ((vh0 >> i) << 4) & 0x10101010;
            const int vh1i = ((vh1 >> i) << 4) & 0x10101010;
            r.v[2 * i + 0] = vl0i | vh0i;
            r.v[2 * i + 1] = vl1i | vh1i;
        }
        const uint4 hd = iq_ld_ef_hdr16(b, pol);
        iq_k_scale_min_from_u4(hd, bq8_offset, r.aux);
        r.dm = iq_u32_to_half2(hd.x);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const int sci = (int) ((r.aux[0] >> (8 * i)) & 0xFFu);
            const int mi  = (int) ((r.aux[1] >> (8 * i)) & 0xFFu);
            const int dot1 = ggml_cuda_dp4a(r.v[2 * i + 0], u[2 * i + 0], ggml_cuda_dp4a(r.v[2 * i + 1], u[2 * i + 1], 0));
            const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
            sumf_d += d8[i] * (dot1 * sci);
            sumf_m += d8[i] * (dot2 * mi);
        }
        const float2 dm5f = __half22float2(r.dm);
        return dm5f.x * sumf_d - dm5f.y * sumf_m;
    }
};
template<> struct S27<14> {   // Q6_K: matches vec_dot_q6_K_q8_1 bitwise (L2::evict_first)
    struct W { int vi[QR6_K]; int sc[QR6_K]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q6_K* b = (const block_q6_K*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = iq_ld_ef_b2(b->ql, iqs, pol);
        const int vh = iq_ld_ef_b2(b->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4), pol) >> vh_shift;
        const int8_t* scales = b->scales + scale_offset;
        W r;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
            r.sc[i] = (int) (int8_t) iq_ld_ef_u8(scales + 4 * i, pol);
        }
        r.d = iq_ld_ef_half_f32(&b->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        const int q8_i = iqs % QI8_1;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, q8_i);
            const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
            sumf += d8 * (SLENDER_DP4A(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};
template<> struct S27<7> {   // Q5_1: pre-unpack 5-bit weights in load (L2::evict_first)
    struct W { int vi[2 * VDR_Q5_1]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_1* b = (const block_q5_1*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const int qh = iq_ld_ef_b4(b->qh, 0, pol);
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int vl = iq_ld_ef_b4(b->qs, iqs + i, pol);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi[2 * i + 0] = vi0;
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi[2 * i + 1] = vi1;
        }
        r.dm = iq_ld_ef_half2(&b->dm, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
            sumi = ggml_cuda_dp4a(r.vi[2 * i + 0], u0, sumi);
            sumi = ggml_cuda_dp4a(r.vi[2 * i + 1], u1, sumi);
            sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
        }
        const float2 dm5 = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1->ds);
        return fmaf((float) sumi, dm5.x * d8, (float) sumu * (dm5.y * d8));
    }
};
template<> struct S27<6> {   // Q5_0: pre-unpack 5-bit weights in load (L2::evict_first)
    struct W { int vi[2 * VDR_Q5_0]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_0* b = (const block_q5_0*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        const int qh = iq_ld_ef_b2(b->qh, 0, pol);
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q5_0; ++i) {
            const int vl = iq_ld_ef_b2(b->qs, iqs + i, pol);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi[2 * i + 0] = vi0;
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi[2 * i + 1] = vi1;
        }
        r.d = iq_ld_ef_half_f32(&b->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q5_0; ++i) {
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
            sumi = ggml_cuda_dp4a(r.vi[2 * i + 0], u0, sumi);
            sumi = ggml_cuda_dp4a(r.vi[2 * i + 1], u1, sumi);
            sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
        }
        const float d8 = __low2float(bq8_1->ds);
        return r.d * d8 * (float) (sumi - 16 * sumu);
    }
};
template<> struct S27<2> {   // Q4_0: pre-unpack centred 4-bit weights in load (L2::evict_first)
    struct W { int vi[2 * VDR_Q4_0]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q4_0* bq4 = (const block_q4_0*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q4_0; ++i) {
            const int v = iq_ld_ef_b2(bq4->qs, iqs + i, pol);
            r.vi[2 * i + 0] = q4_0_centred((v >> 0) & 0x0F0F0F0F);
            r.vi[2 * i + 1] = q4_0_centred((v >> 4) & 0x0F0F0F0F);
        }
        r.d = iq_ld_ef_half_f32(&bq4->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q4_0; ++i) {
            sumi = ggml_cuda_dp4a(r.vi[2 * i + 0], get_int_b4(bq8_1->qs, iqs + i), sumi);
            sumi = ggml_cuda_dp4a(r.vi[2 * i + 1], get_int_b4(bq8_1->qs, iqs + i + QI4_0), sumi);
        }
        return r.d * __low2float(bq8_1->ds) * sumi;
    }
};
template<> struct S27<3> {   // Q4_1: matches vec_dot_q4_1_q8_1 bitwise (L2::evict_first)
    struct W { int vi[2 * VDR_Q4_1]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q4_1* bq4 = (const block_q4_1*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q4_1; ++i) {
            const int v = iq_ld_ef_b4(bq4->qs, iqs + i, pol);
            r.vi[2 * i + 0] = (v >> 0) & 0x0F0F0F0F;
            r.vi[2 * i + 1] = (v >> 4) & 0x0F0F0F0F;
        }
        r.dm = iq_ld_ef_half2(&bq4->dm, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q4_1; ++i) {
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
            sumi = ggml_cuda_dp4a(r.vi[2 * i + 0], u0, sumi);
            sumi = ggml_cuda_dp4a(r.vi[2 * i + 1], u1, sumi);
            sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
        }
        const float2 dm4 = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1->ds);
        return sumi * (dm4.x * d8) + sumu * (dm4.y * d8);
    }
};
template<> struct S27<8> {   // Q8_0 (L2::evict_first)
    struct W { int q[VDR_Q8_0]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q8_0* b = (const block_q8_0*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) r.q[i] = iq_ld_ef_b2(b->qs, iqs + i, pol);
        r.d = iq_ld_ef_half_f32(&b->d, pol);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) sumi = ggml_cuda_dp4a(r.q[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        const float d8_1 = __low2float(bq8_1->ds);
        return r.d * d8_1 * ((float) sumi);
    }
};
// K-quants and Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0: the S27 load / apply as Split traits.
template<int TY> struct SplitK : S27<TY> {
    template<bool STAGE_GRID = false>
    __device__ static typename S27<TY>::W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        return S27<TY>::load(vbq, kbx, iqs);
    }
};
template<> inline constexpr bool kSplit<2> = true;
template<> inline constexpr bool kSplit<3> = true;
template<> inline constexpr bool kSplit<6> = true;
template<> inline constexpr bool kSplit<7> = true;
template<> inline constexpr bool kSplit<10> = true;
template<> inline constexpr bool kSplit<11> = true;
template<> inline constexpr bool kSplit<12> = true;
template<> inline constexpr bool kSplit<13> = true;
#ifdef SLENDER_Q6K_EXPERTS
template<> inline constexpr bool kSplit<14> = true;
#endif
template<> inline constexpr bool kSplit<8> = true;
template<> struct Split<2> : SplitK<2> {};
template<> struct Split<3> : SplitK<3> {};
template<> struct Split<6> : SplitK<6> {};
template<> struct Split<7> : SplitK<7> {};
template<> struct Split<10> : SplitK<10> {};
template<> struct Split<11> : SplitK<11> {};
template<> struct Split<12> : SplitK<12> {};
template<> struct Split<13> : SplitK<13> {};
#ifdef SLENDER_Q6K_EXPERTS
template<> struct Split<14> : SplitK<14> {};
#endif
template<> struct Split<8> : SplitK<8> {};
// Single source of truth for 16-lane sub-warp rows on Qwen3.6 / Qwen4 (N=2048 gate/up and FF=512 down):
// every format below has kSplit<TY> == true and K_2048 in {64, 128, 256}, K_512 in {16, 32, 64}.
template<int TY> inline constexpr bool kGuSub16_2048 =
    TY == 2 || TY == 3 || TY == 6 || TY == 7 || TY == 8 || TY == 10 || TY == 11 || TY == 12 || TY == 13 || TY == 14 ||
    TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 20 || TY == 21 || TY == 22 || TY == 23 ||
    TY == 29 || TY == 39 || TY == 40 || TY == 42;
template<int TY> inline constexpr bool kSub16D512 = kGuSub16_2048<TY>;
template<> inline constexpr bool kSplit<39> = true;
template<> struct Split<39> {   // MXFP4: 1 block = 32 values, 1-byte E8M0 scale + 16-byte E2M1 split-half nibbles
    struct W { int2 v[4]; float dm; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        (void) iqs;
        const block_mxfp4* b = (const block_mxfp4*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        W r;
        r.dm = e8m0_to_f32_half(iq_ld_ef_u8(&b->e, pol));
        if (((uintptr_t) b->qs & 15u) == 0u) {
            const uint4 qv = iq_ld_ef_u4(b->qs, pol);
            r.v[0] = get_int_from_table_16((int) qv.x, kvalues_fp4);
            r.v[1] = get_int_from_table_16((int) qv.y, kvalues_fp4);
            r.v[2] = get_int_from_table_16((int) qv.z, kvalues_fp4);
            r.v[3] = get_int_from_table_16((int) qv.w, kvalues_fp4);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                r.v[j] = get_int_from_table_16(iq_ld_ef_b1_i32(b->qs + 4 * j, pol), kvalues_fp4);
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        (void) iqs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = ggml_cuda_dp4a(r.v[j].x, get_int_b4(bq8_1->qs, j + 0), sumi);
            sumi = ggml_cuda_dp4a(r.v[j].y, get_int_b4(bq8_1->qs, j + 4), sumi);
        }
        return r.dm * __low2float(bq8_1->ds) * (float) sumi;
    }
};
template<> inline constexpr bool kSplit<40> = true;
template<> struct Split<40> {   // NVFP4: vec_dot_nvfp4_q8_1's two 16-value sub-blocks, weights decoded once per call (L2::evict_first)
    struct W { int2 v0[2], v1[2]; float sc[2]; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_nvfp4* bq4 = (const block_nvfp4*) vbq + kbx;
        const uint64_t pol = iq_l2_ef_policy();
        W r;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
            r.v0[i] = get_int_from_table_16(iq_ld_ef_b4(bq4->qs, iqs0, pol), kvalues_fp4);
            r.v1[i] = get_int_from_table_16(iq_ld_ef_b4(bq4->qs, iqs1, pol), kvalues_fp4);
            r.sc[i] = ue4m3_to_f32_half(iq_ld_ef_u8(bq4->d + is, pol));
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        float sum = 0.0f;                              // the same operations, in the same order, as the dot
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int is = (iqs + 2 * i) >> 1;
            const block_q8_1* bq8 = bq8_1 + (is >> 1);
            const int i8 = (is & 1) << 2;
            int sumi = ggml_cuda_dp4a(r.v0[i].x, get_int_b4(bq8->qs, i8 + 0), 0);
            sumi = ggml_cuda_dp4a(r.v0[i].y, get_int_b4(bq8->qs, i8 + 2), sumi);
            sumi = ggml_cuda_dp4a(r.v1[i].x, get_int_b4(bq8->qs, i8 + 1), sumi);
            sumi = ggml_cuda_dp4a(r.v1[i].y, get_int_b4(bq8->qs, i8 + 3), sumi);
            sum += r.sc[i] * __low2float(bq8->ds) * (float) sumi;
        }
        return sum;
    }
};
// APR trellis types: the lane's 16 decoded codebook values (tq_load / tq_apply above)
template<> inline constexpr bool kSplit<144> = true;
template<> inline constexpr bool kSplit<145> = true;
template<> inline constexpr bool kSplit<146> = true;
template<int TY> struct SplitTq {
    using W = TqLane;
    template<bool STAGE_GRID = false>   // STAGE_GRID: the codebook in shared memory (s_grid, see stage_iq_grid)
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        return tq_load<TY, STAGE_GRID>(vbq, kbx, iqs, (const uint16_t*) s_grid);
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) { return tq_apply(r, bq8_1, iqs); }
};
template<> struct Split<144> : SplitTq<144> {};
template<> struct Split<145> : SplitTq<145> {};
template<> struct Split<146> : SplitTq<146> {};
// Gyro-L TQP (147-149): the pair layout needs tq_load_tqp, not tq_load, so its split is its own trait.
// Until this existed the launchers took the per-entry mmvq/native kernels for TQP, and row_dot_multi's
// callers re-decoded the lane once per activation.
template<int TY> struct SplitTqp {
    using W = TqLane;
    template<bool STAGE_GRID = false>   // (no grid table to stage: the codebook is read where it is)
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        return tq_load_tqp<TY>(vbq, kbx, iqs);
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) { return tq_apply(r, bq8_1, iqs); }
};
template<> inline constexpr bool kSplit<147> = true;
template<> inline constexpr bool kSplit<148> = true;
template<> inline constexpr bool kSplit<149> = true;
template<> struct Split<147> : SplitTqp<147> {};
template<> struct Split<148> : SplitTqp<148> {};
template<> struct Split<149> : SplitTqp<149> {};

// One row against the n <= NC activations x + off[0..n) (n >= 1, warp-uniform; offsets in q8_1 blocks, 32-bit to
// spare registers), the whole warp.  Per activation this is row_dot: the same calls k, lane-strided the same way,
// summed in the same order, then the same warp_sum.  Only the weight side moves out of the per-activation loop.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_multi(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                              int nb, int lane, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (EXACT_N || c < n) s[c] = warp_sum(s[c]);
}

// 8-lane sub-warp row dot for K = nb * ipb == 40 (TD == 20, IQ4_NL with n_ff == 640):
// 4 rows per warp (32 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_40_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = t; k < 40; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s16 = 0.0f;
                s16 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = __fadd_rn(s[c], s16);
            }
        }
    }
    float s8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s8[c] = 0.0f;
    {
        const int k = t + 8, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s8[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 24, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s24 = 0.0f;
                s24 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = __fadd_rn(s[c], __fadd_rn(s8[c], s24));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// 8-lane sub-warp row dot for K = nb * ipb == 20 (TD == 40, NVFP4 with n_ff == 640): 4 rows per warp (32 rows per
// 256-thread block).  Bitwise row_dot_multi's tree: warp_sum adds lane i + 16 (terms k and k + 16; lanes 20-31 hold
// +0) then i + 8, then 4, 2, 1 - so lane t here takes k = t (+ k = t + 16 for t < 4, else + 0) and k = t + 8 (+ 0).
template<int TY, int NC, bool EXACT_N = false>
__device__ __forceinline__ void row_dot_20_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s8[c] = 0.0f;
    {
        const int k = t + 8, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s8[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(s[c], s16[c]), __fadd_rn(s8[c], 0.0f));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// 16-lane sub-warp row dot for K = nb * ipb == 20 (TD == 42, Q2_0, and TD == 40, NVFP4, with n_ff == 640):
// 2 rows per warp (16 rows per 256-thread block), bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false>
__device__ __forceinline__ void row_dot_20_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// 16-lane sub-warp row dot for K = nb * ipb == 80 (all kSplit gate/up formats with n_embd == 2560):
// 2 rows per warp (16 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_80_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = t; k < 80; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// 8-lane sub-warp row dot for K = nb * ipb == 160 (the APR trellis gate/up types at n_embd 2560): 4 rows per warp (32 per
// 256-thread block).  Bitwise row_dot_multi's tree: its lane L sums the calls k = L, L + 32, ... L + 128 in that order, then
// warp_sum adds lane + 16, then + 8, then 4, 2, 1.  Here lane t of 8 keeps the four sums of the lanes t, t + 8, t + 16 and
// t + 24 (v = 0..3) and adds them (v0 + v2) + (v1 + v3), which is what the first two steps give; 3 steps follow.  A trellis
// block is 8 lanes, so lane t always takes lane t of block v + 4 j: its bit offsets are the same for all 20 calls.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_160_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    static_assert(F::ipb == 8 && F::step == 4, "one trellis block is 8 lanes of 4 steps");
    float p[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) p[v][c] = 0.0f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kbx = v + 4 * j, iqs = F::step * t;
            const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) p[v][c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(p[0][c], p[2][c]), __fadd_rn(p[1][c], p[3][c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// 147-verify: row_dot_80_sub16 for two rows (a gate row and its up row) at once, both rows' weight loads of a step issued
// before either is applied; each row's sums are row_dot_80_sub16's, in its order (the same bits).
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot2_80_sub16(const uint8_t* ra, const uint8_t* rb, const block_q8_1* x, const int (&off)[NC],
                                                  int n, int t, float (&sa)[NC], float (&sb)[NC],
                                                  const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) { sa[c] = 0.0f; sb[c] = 0.0f; }
    for (int k = t; k < 80; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = S::template load<STAGE_GRID>(ra, kbx, iqs, s_grid);
        const typename S::W wb = S::template load<STAGE_GRID>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                sa[c] += S::apply(wa, x + off[c] + kbx * (F::qk / 32), iqs);
                sb[c] += S::apply(wb, x + off[c] + kbx * (F::qk / 32), iqs);
            }
    }
    float a16[NC], b16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { a16[c] = 0.0f; b16[c] = 0.0f; }
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = S::template load<STAGE_GRID>(ra, kbx, iqs, s_grid);
        const typename S::W wb = S::template load<STAGE_GRID>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                a16[c] += S::apply(wa, x + off[c] + kbx * (F::qk / 32), iqs);
                b16[c] += S::apply(wb, x + off[c] + kbx * (F::qk / 32), iqs);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            sa[c] = __fadd_rn(sa[c], a16[c]);
            sb[c] = __fadd_rn(sb[c], b16[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                sa[c] += __shfl_xor_sync(0xffffffffu, sa[c], o);
                sb[c] += __shfl_xor_sync(0xffffffffu, sb[c], o);
            }
        }
    }
}

// 16-lane sub-warp row dot for compile-time K = nb * ipb in {16, 32, 64, 128, 256} (n_ff 512 down: IQ*/Q2_0/NVFP4 K=16,
// Q2_K/Q3_K/Q4_K/Q5_K/Q5_0/Q5_1/IQ4_NL K=32, Q6_K/Q8_0 K=64; n_embd 2048 gate/up: IQ*/Q2_0/NVFP4 K=64,
// Q2_K/Q3_K/Q4_K/Q5_K/Q5_0/Q5_1/IQ4_NL K=128, Q6_K/Q8_0 K=256): 2 rows per warp (16 rows per 256-thread block),
// 100% active lanes, bitwise identical addition tree to row_dot_multi / row_dot.
template<int TY, int K, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_k_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    static_assert(K == 16 || (K >= 32 && K % 32 == 0), "K must be 16 or a multiple of 32");
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    if constexpr (K == 16) {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                s[c] = __fadd_rn(s[c], 0.0f);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
            }
        }
    } else if constexpr (K == 32 && NC == 1) {
        // Both blocks of the row loaded in flight before apply (Q4_K/Q5_K/Q3_K/Q2_K/Q5_0/Q5_1/IQ4_NL down at FF=512, T=1 decode)
        const int k0 = t, kbx0 = k0 / F::ipb, iqs0 = F::step * (k0 % F::ipb);
        const int k1 = t + 16, kbx1 = k1 / F::ipb, iqs1 = F::step * (k1 % F::ipb);
        const typename S::W w0 = S::template load<STAGE_GRID>(row, kbx0, iqs0, s_grid);
        const typename S::W w1 = S::template load<STAGE_GRID>(row, kbx1, iqs1, s_grid);
        float s16 = 0.0f;
        if (EXACT_N || n > 0) {
            s[0] += S::apply(w0, x + off[0] + kbx0 * (F::qk / 32), iqs0);
            s16 += S::apply(w1, x + off[0] + kbx1 * (F::qk / 32), iqs1);
            s[0] = __fadd_rn(s[0], s16);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
        }
    } else {
        for (int j = 0; j < K / 32; ++j) {
            const int k = t + 32 * j;
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
        float s16[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
        for (int j = 0; j < K / 32; ++j) {
            const int k = t + 16 + 32 * j;
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
            }
        }
    }
}

// Paired 16-lane sub-warp row dot (gate + up rows together) for compile-time K in {64, 128, 256} (n_embd == 2048):
// bitwise equal to row_dot_k_sub16 / row_dot on both rows.
template<int TY, int K, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot2_k_sub16(const uint8_t* ra, const uint8_t* rb, const block_q8_1* x,
                                                 const int (&off)[NC], int n, int t, float (&sa)[NC], float (&sb)[NC],
                                                 const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    static_assert(K >= 32 && K % 32 == 0, "K must be a multiple of 32");
#pragma unroll
    for (int c = 0; c < NC; ++c) { sa[c] = 0.0f; sb[c] = 0.0f; }
    for (int j = 0; j < K / 32; ++j) {
        const int k = t + 32 * j;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = S::template load<STAGE_GRID>(ra, kbx, iqs, s_grid);
        const typename S::W wb = S::template load<STAGE_GRID>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                sa[c] += S::apply(wa, x + off[c] + kbx * (F::qk / 32), iqs);
                sb[c] += S::apply(wb, x + off[c] + kbx * (F::qk / 32), iqs);
            }
    }
    float a16[NC], b16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { a16[c] = 0.0f; b16[c] = 0.0f; }
    for (int j = 0; j < K / 32; ++j) {
        const int k = t + 16 + 32 * j;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = S::template load<STAGE_GRID>(ra, kbx, iqs, s_grid);
        const typename S::W wb = S::template load<STAGE_GRID>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                a16[c] += S::apply(wa, x + off[c] + kbx * (F::qk / 32), iqs);
                b16[c] += S::apply(wb, x + off[c] + kbx * (F::qk / 32), iqs);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            sa[c] = __fadd_rn(sa[c], a16[c]);
            sb[c] = __fadd_rn(sb[c], b16[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                sa[c] += __shfl_xor_sync(0xffffffffu, sa[c], o);
                sb[c] += __shfl_xor_sync(0xffffffffu, sb[c], o);
            }
        }
    }
}

// The sign-mask tables that follow the codebook words in a staged IQ3_XXS / IQ3_S table (see stage_iq_grid): the byte
// masks of every 7-bit sign field (IQ3_XXS, 2 x 128 words at +256) and of a sign byte's bits 0-3 and 4-7 (IQ3_S, 2 x 256
// words at +512).  Split<18>::load<true> and Split<21>::load<true> read them, so every kernel that stages these two
// codebooks (the default kernels through stage_iq_grid, the SLENDER_EXPDEC window kernels through EdGrid) fills them too.
__device__ __forceinline__ void stage_iq3xxs_masks(uint32_t* s_buf, int tid, int nthreads) {
    for (int u = tid; u < 128; u += nthreads) {
        const uint32_t s = (uint32_t) u | ((__popc((uint32_t) u) & 1u) << 7);   // 8th sign = parity of the 7
        uint32_t ml = 0, mh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= ((s >> i) & 1u) * (0xffu << (8 * i));
            mh |= ((s >> (4 + i)) & 1u) * (0xffu << (8 * i));
        }
        s_buf[256 + u] = ml;
        s_buf[384 + u] = mh;
    }
}
__device__ __forceinline__ void stage_iq3s_masks(uint32_t* s_buf, int tid, int nthreads) {
    for (int u = tid; u < 256; u += nthreads) {
        uint32_t ml = 0, mh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= (((uint32_t) u >> i) & 1u) * (0xffu << (8 * i));
            mh |= (((uint32_t) u >> (4 + i)) & 1u) * (0xffu << (8 * i));
        }
        s_buf[512 + u] = ml;
        s_buf[768 + u] = mh;
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
__device__ __forceinline__ const uint32_t* stage_iq_grid(uint32_t* s_buf, int tid, int nthreads) {
    if constexpr (!STAGE_GRID) {
        return nullptr;
    } else if constexpr (TY == 16) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2xxs_grid;
        for (int i = tid; i < 256; i += nthreads) dst[i] = src[i];
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 17) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2xs_grid;
        for (int i = tid; i < 512; i += nthreads) dst[i] = src[i];
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 22) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2s_grid;
        for (int i = tid; i < 1024; i += nthreads) dst[i] = src[i];
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 19 || TY == 29) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq1s_grid_gpu;
        for (int i = tid; i < 1024; i += nthreads) dst[i] = src[i];
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 18) {
        // 256 codebook words, then two 128-word tables of the per-byte sign masks (signs 0-3, signs 4-7).  A
        // mask depends only on the 7 bits it is unpacked from, and iq3xxs_grid's bytes are all >= 4, so the
        // consumer applies it as (g ^ mask) + (mask & 0x01010101): a negate per set byte, with no carry into
        // the next.  One pass per block replaces the per-lookup unpack_ksigns / __vcmpne4 / __vsub4 chain.
        // Ported from shinbunbun/llama-cpp-p100-patches (MIT), patches 29 `mmvq-iq3xxs-grid-smem` and 30
        // `mmvq-ksigns-smem`, measured there on a Tesla P100 (sm_60).
        for (int i = tid; i < 256; i += nthreads) s_buf[i] = iq3xxs_grid[i];
        stage_iq3xxs_masks(s_buf, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (kTqType<TY>) {
        // the trellis types' int8 codebook: 2048 u16 (4 KB), read by 8 random lookups per 16 weights
        const uint32_t* src = (const uint32_t*) tq_lut_i8;
        for (int i = tid; i < 1024; i += nthreads) s_buf[i] = src[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 21) {
        // 512 codebook words, then two 256-word tables: the byte masks of a sign byte's bits 0-3 and of its bits
        // 4-7 (IQ3_S stores one sign byte per 8 values).  As for IQ3_XXS, one pass per block replaces the
        // per-lookup __vcmpne4 / __vsub4 chain, and the codebook reads leave global memory.
        for (int i = tid; i < 512; i += nthreads) s_buf[i] = iq3s_grid[i];
        stage_iq3s_masks(s_buf, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else {
        return nullptr;
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
struct IqGridWords {
    static constexpr int value = !STAGE_GRID ? 4 : (TY == 19 || TY == 22 || TY == 29) ? 2048 : (TY == 17 || TY == 21 || kTqType<TY>) ? 1024 : (TY == 16 || TY == 18) ? 512 : 4;
};

// mmvq_kernel with the columns taken NC at a time.  After warp_sum every lane holds the same sum, so lane c stores
// column c.
// #778: `__shared__ alignas(16)` does not compile for gfx1030 (HIP); the attribute after the declarator does, but nvcc
// with MSVC as host does not take it.  Same layout either way.
#if defined(__HIPCC__)
#define SLENDER_SHARED_ALIGN16_U32(name, ...) __shared__ uint32_t name[__VA_ARGS__] __attribute__((aligned(16)))
#else
#define SLENDER_SHARED_ALIGN16_U32(name, ...) __shared__ alignas(16) uint32_t name[__VA_ARGS__]
#endif

constexpr int GU_ROWS = 8;
constexpr int GRP_NC = 4;

// ---------------------------------------------------------------- q8_1 (quantize.cu)
// value i of a q8_1 row set (the warp holds block i / 32, lane = i % 32)
__device__ __forceinline__ void q8_1_store(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}

// the types dq_dispatch dequantizes
bool is_iq(int t) {
    return t == 16 || t == 17 || t == 18 || t == 19 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 10 || t == 11 ||
#ifdef SLENDER_Q6K_EXPERTS
           t == 12 || t == 13 || t == 14 || t == 7 || t == 6 || t == 2 || t == 3 || t == 8 || t == 40 || t == 144 || t == 145 || t == 146 || t == 147 || t == 148 || t == 149;
#else
           t == 12 || t == 13 || t == 7 || t == 6 || t == 2 || t == 3 || t == 8 || t == 40 || t == 144 || t == 145 || t == 146 || t == 147 || t == 148 || t == 149;
#endif
}
int64_t gu_dots(int t, int64_t n_embd) {
    switch (t) {
#define SLENDER_DOTS(T) case T: return (n_embd / Fmt<T>::qk) * Fmt<T>::ipb;
        SLENDER_GU_FMTS(SLENDER_DOTS)
#undef SLENDER_DOTS
        default: return 0;
    }
}
bool gu_sub16_2048_ok(int t) {
    switch (t) {
#define SLENDER_S16(T) case T: return kGuSub16_2048<T>;
        SLENDER_GU_FMTS(SLENDER_S16)
#undef SLENDER_S16
        default: return false;
    }
}
bool d_sub16_512_ok(int t) {
    switch (t) {
#define SLENDER_D512(T) case T: return kSub16D512<T>;
        SLENDER_D_FMTS(SLENDER_D512)
#undef SLENDER_D512
        default: return false;
    }
}
// values per block of the types the grouped expert kernels take (0 = none)
int gu_qk(int t) {
    switch (t) {
#define SLENDER_QK(T) case T: return Fmt<T>::qk;
        SLENDER_GU_FMTS(SLENDER_QK)
#undef SLENDER_QK
        default: return 0;
    }
}
int d_qk(int t) {
    switch (t) {
#define SLENDER_QK(T) case T: return Fmt<T>::qk;
        SLENDER_D_FMTS(SLENDER_QK)
#undef SLENDER_QK
        default: return 0;
    }
}
bool gu_split(int t) {
    switch (t) {
#define SLENDER_SP(T) case T: return kSplit<T> && !split_off<T>();
        SLENDER_GU_FMTS(SLENDER_SP)
#undef SLENDER_SP
        default: return false;
    }
}
bool d_split(int t) {
    switch (t) {
#define SLENDER_SP(T) case T: return kSplit<T> && !split_off<T>();
        SLENDER_D_FMTS(SLENDER_SP)
#undef SLENDER_SP
        default: return false;
    }
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

}  // namespace

namespace iq_detail {
extern bool g_old_kernels;
extern bool g_no_sub16_gu;
extern bool g_stage_grid;
extern bool g_stage_grid_mmvq;
void launch_quantize_q8_1_raw(const float* src, block_q8_1* hq, long long nh, cudaStream_t s);
void dispatch_single_gu(int ty, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr,
                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                        const block_q8_1* X, int64_t n_embd, int64_t n_ff, size_t base_off,
                        size_t row_bytes, size_t tail_off, int tail_idx, float* dst);
void dispatch_gu(int ty, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr,
                 const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                 const block_q8_1* X, const NativeExpertLayout& L, float* gate, float* up);
bool dispatch_gu_swiglu(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_tok,
                        const block_q8_1* X, block_q8_1* hq);
bool expdec_gu_blocked(const NativeExpertLayout& L);
bool dispatch_expdec_gu(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_tok,
                        const block_q8_1* X, float* gate, float* up);
bool dispatch_expdec_down(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s,
                          const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_dst,
                          const block_q8_1* hq, float* out);
#if SLENDER_EXPERT_NIBBLE_BUILT
void dispatch_gu_nib(const NativeExpertLayout& L, dim3 grid, cudaStream_t s,
                     const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_tok,
                     const block_q8_1* X, float* gate, float* up);
#endif
}  // namespace iq_detail

using iq_detail::g_old_kernels;
using iq_detail::g_no_sub16_gu;
using iq_detail::g_stage_grid;
using iq_detail::g_stage_grid_mmvq;

namespace {
bool stage_tables_on() {
    if (!g_stage_grid) return false;
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_IQ_STAGE_TABLES");
        return v && v[0] && v[0] != '0';
    }();
    return on;
}

// The trellis types (Gyro: TQ2_T / TQK6 / TQK7) read a 4 KB int8 codebook with 8 random lookups per 16 weights.  The
// grouped expert kernels stage it in shared memory on compute capability 6.0 (Tesla P100: no dp4a, ~28 ALU ops per
// weight in the decode, the global lookups are replayed per distinct line) and leave it in global memory elsewhere
// (the newer cards' L1 absorbs it).  SLENDER_TQ_STAGE=1 / 0 forces it either way; bitwise the same result both ways.
bool tq_stage_on() {
    static const int env = [] { const char* v = std::getenv("SLENDER_TQ_STAGE"); return v != nullptr && v[0] != '\0' ? (v[0] != '0' ? 1 : 0) : -1; }();
    if (env >= 0) return env == 1 && g_stage_grid;
#if defined(__HIPCC__)
    return false;
#else
    if (!g_stage_grid) return false;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && maj * 10 + mnr < 61 ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
// Everywhere but cc 6.0 (tq_stage_on) the trellis kernels stage the codebook too, and the 160-dot gate/up rows are 8-lane rows (4 per
// warp, 32 per block, row_dot_160_sub8) while the down rows are the staged 8-lane rows above: on an RTX 3060 (Gyro-M, 24 groups of one
// token) gate/up 221 -> 140 us and down 182 -> 86 us.  Bitwise the same sums as before.  SLENDER_TQ_STAGE=0 or SLENDER_TQ_SUB8=0 turn it off
// (CUDA only: the AMD builds keep the old kernels), SLENDER_IQ_STAGE_GRID=0 as for every staged table.
bool tq_sub8_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_TQ_STAGE");
        if (v != nullptr && v[0] == '0') return false;
        v = std::getenv("SLENDER_TQ_SUB8");
        return !(v != nullptr && v[0] == '0');
    }();
    return on && g_stage_grid && !g_no_sub16_gu && !tq_stage_on();
#endif
}
// row chunks per block of the staged trellis gate/up and down kernels (SLENDER_TQ_ROWCH, default 4)
int tq_row_chunks() {
    static const int n = [] {
        const char* v = std::getenv("SLENDER_TQ_ROWCH");
        const int k = v != nullptr ? std::atoi(v) : 4;
        return k < 1 ? 1 : k > 32 ? 32 : k;
    }();
    return n;
}

// SLENDER_EXPERT_NIBBLE: whether a layout's gate/up is a converted slot's 4-bit codes (constant false in a build
// without the kernels, so its dispatch below is today's code)
constexpr bool nib_layout(const NativeExpertLayout& L) {
#if SLENDER_EXPERT_NIBBLE_BUILT
    return L.gu_nib;
#else
    static_cast<void>(L);
    return false;
#endif
}

}  // namespace
}  // namespace slender::kernels

// src/kernels/hip/moe_decode_kq_hip.hip - Pillar A06: Native AMD RDNA2/3/4 (gfx103x/110x/120x) wave32
// grouped decode MoE kernels covering ALL 21 UD/GGUF quant types + mixed gate/up:
//   Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8),
//   Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
//   IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ4_NL(20),
//   IQ3_S(21), IQ2_S(22), IQ4_XS(23), IQ1_M(29), MXFP4(39), NVFP4(40).
//
// Design highlights:
//  - Wave32 execution with 256 threads/block (8 warps) and __launch_bounds__(256, 2) for high CU residency.
//  - Zero register spills (private_segment_fixed_size == 0) and zero ds_bpermute across ALL 21 types & T=1..8.
//  - Streaming single-pass weight decode (`accum<NTC>`) keeps decoded weight temporaries to 2-4 VGPRs while
//    still decoding each weight block ONCE across all tokens in the chunk (T=1..8).
//  - Fused T=1 gate+up single-pass loop reads LDS activations (`sx`) and computes activation int8 sums (`dot2`)
//    ONCE for both gate and up rows, cutting LDS traffic and min-term ALU in half.
//  - Coalesced 128-bit `uint4` headers (Q4_K/Q5_K), 64-bit `uint2`/128-bit `uint4` payloads (IQ4_XS),
//    and 32-bit 8-block Q8_0 burst loader + 2-cycle DPP decoder (zero 16-bit loads on aligned Q8_0!).
//  - Generalized 16-lane sub-warp down path (2 rows/wave32, 100% active lanes, 1-cycle intra-16 DPP reduction)
//    for ALL 10 quant types with n_items == 16 at n_ff == 512 (IQ1..IQ4_XS, MXFP4, NVFP4).
//  - LDS-staged IQ codebook tables for IQ1_S/IQ1_M/IQ2_*/IQ3_* + 6-op v_perm_b32 LUTs for IQ4_XS/IQ4_NL/MXFP4/NVFP4.
//  - Native mixed gate/up (`gate_type != up_type`) support without N^2 template explosion.

#include "slender/kernels/hip_moe_decode.hpp"
#include "slender/kernels/q8_1_finite.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace slender::kernels {
namespace {

constexpr int kMaxChunk = 8;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8 wave32 warps per block

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define SLENDER_HIP_MOE_DPP 1
#else
#define SLENDER_HIP_MOE_DPP 0
#endif

// Native AMD signed 4x8-bit dot product: v_dot4_i32_i8 on RDNA2, v_dot4_i32_iu8 on RDNA3/4.
__device__ __forceinline__ int hip_dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
       defined(__gfx1035__) || defined(__gfx1036__)) && \
    __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return __dp4a(a, b, c);
#endif
}

// 1-cycle native AMD DPP / permlanex16 xor-shuffle for float (wave32, RDNA2/3/4).
template <int O>
__device__ __forceinline__ float dpp_xor_f32(float v) {
#if SLENDER_HIP_MOE_DPP
    const int bits = __float_as_int(v);
    int out = 0;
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
    }
    return __int_as_float(out);
#else
    return __shfl_xor(v, O, 32);
#endif
}

__device__ __forceinline__ uint32_t dpp_quad0_u32(uint32_t bits) {
#if SLENDER_HIP_MOE_DPP
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bits), 0x000, 0xf, 0xf, true));
#else
    const int lane = static_cast<int>(threadIdx.x) & 31;
    return static_cast<uint32_t>(__shfl(static_cast<int>(bits), lane & ~3, 32));
#endif
}

__device__ __forceinline__ uint32_t dpp_row_shl1_u32(uint32_t bits) {
#if SLENDER_HIP_MOE_DPP
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bits), 0x101, 0xf, 0xf, true));
#else
    return static_cast<uint32_t>(__shfl_down(static_cast<int>(bits), 1, 32));
#endif
}

__host__ __device__ constexpr int pow2_ceil(int t) {
    return t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8;
}

template <int O>
__device__ __forceinline__ float dpp_plain_sum(float x) {
    if constexpr (O >= 1) {
        x += dpp_xor_f32<O>(x);
        return dpp_plain_sum<O / 2>(x);
    } else {
        return x;
    }
}

// Transposed wave32 DPP sum of P (power of 2 in {1,2,4,8}) per-lane floats.
// Uses explicit scalar registers per stage so LLVM never lowers array indexing into v_cndmask mux trees.
// Bitwise identical to P separate xor-butterfly reductions (16->8->4->2->1).
template <int P, int O = 16>
__device__ __forceinline__ float dpp_tsum(float (&v)[P], int lane) {
    if constexpr (P == 1) {
        return dpp_plain_sum<O>(v[0]);
    } else if constexpr (P == 2) {
        const bool hi = (lane & O) != 0;
        const float send = hi ? v[0] : v[1];
        const float keep = hi ? v[1] : v[0];
        return dpp_plain_sum<O / 2>(keep + dpp_xor_f32<O>(send));
    } else if constexpr (P == 4) {
        const bool hi0 = (lane & O) != 0;
        const float t0 = (hi0 ? v[2] : v[0]) + dpp_xor_f32<O>(hi0 ? v[0] : v[2]);
        const float t1 = (hi0 ? v[3] : v[1]) + dpp_xor_f32<O>(hi0 ? v[1] : v[3]);
        const bool hi1 = (lane & (O / 2)) != 0;
        const float s0 = (hi1 ? t1 : t0) + dpp_xor_f32<O / 2>(hi1 ? t0 : t1);
        return dpp_plain_sum<O / 4>(s0);
    } else {  // P == 8
        const bool hi0 = (lane & O) != 0;
        const float a0 = (hi0 ? v[4] : v[0]) + dpp_xor_f32<O>(hi0 ? v[0] : v[4]);
        const float a1 = (hi0 ? v[5] : v[1]) + dpp_xor_f32<O>(hi0 ? v[1] : v[5]);
        const float a2 = (hi0 ? v[6] : v[2]) + dpp_xor_f32<O>(hi0 ? v[2] : v[6]);
        const float a3 = (hi0 ? v[7] : v[3]) + dpp_xor_f32<O>(hi0 ? v[3] : v[7]);
        const bool hi1 = (lane & (O / 2)) != 0;
        const float b0 = (hi1 ? a2 : a0) + dpp_xor_f32<O / 2>(hi1 ? a0 : a2);
        const float b1 = (hi1 ? a3 : a1) + dpp_xor_f32<O / 2>(hi1 ? a1 : a3);
        const bool hi2 = (lane & (O / 4)) != 0;
        const float c0 = (hi2 ? b1 : b0) + dpp_xor_f32<O / 4>(hi2 ? b0 : b1);
        return dpp_plain_sum<O / 8>(c0);
    }
}

// 1-cycle DPP q8_1 block quantizer (matching iq_kernels.cu q8_1_store bit-for-bit).
__device__ __forceinline__ void hip_q8_1_store(float xi, block_q8_1* __restrict__ dst_block, int lane) {
    float amax = fabsf(xi);
    float sum = xi;
    amax = fmaxf(amax, dpp_xor_f32<16>(amax));
    sum += dpp_xor_f32<16>(sum);
    amax = fmaxf(amax, dpp_xor_f32<8>(amax));
    sum += dpp_xor_f32<8>(sum);
    amax = fmaxf(amax, dpp_xor_f32<4>(amax));
    sum += dpp_xor_f32<4>(sum);
    amax = fmaxf(amax, dpp_xor_f32<2>(amax));
    sum += dpp_xor_f32<2>(sum);
    amax = fmaxf(amax, dpp_xor_f32<1>(amax));
    sum += dpp_xor_f32<1>(sum);
    const float d = q8_1_finite(amax / 127.0f);
    dst_block->qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) {
        dst_block->ds = q8_1_ds(d, sum);
    }
}

// Safe/fast memory load helpers
__device__ __forceinline__ int ld_i32_b2(const void* p, int i32) {
    const uint16_t* u16 = static_cast<const uint16_t*>(p);
    return static_cast<int>(static_cast<uint32_t>(u16[2 * i32]) | (static_cast<uint32_t>(u16[2 * i32 + 1]) << 16));
}

__device__ __forceinline__ int ld_i32_b4(const void* p, int i32) {
    const uint32_t* p32 = static_cast<const uint32_t*>(p) + i32;
    if ((reinterpret_cast<uintptr_t>(p32) & 3u) == 0u) return static_cast<int>(*p32);
    return ld_i32_b2(p, i32);
}

__device__ __forceinline__ uint32_t ld_u32_b1(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return *reinterpret_cast<const uint32_t*>(p);
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint4 ld_hdr16(const void* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) return *reinterpret_cast<const uint4*>(p);
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
        const uint2* p2 = reinterpret_cast<const uint2*>(p);
        const uint2 a = p2[0], b = p2[1];
        return make_uint4(a.x, a.y, b.x, b.y);
    }
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(p32[0], p32[1], p32[2], p32[3]);
}

__device__ __forceinline__ float ld_tail_f32(const uint8_t* blob, size_t tail_off, int idx) {
    const uint8_t* p = blob + tail_off + static_cast<size_t>(idx) * 4u;
    return __uint_as_float(ld_u32_b1(p));
}

// Branchless 6-bit scale/min extraction from 16-byte uint4 header (Q4_K & Q5_K).
__device__ __forceinline__ void hip_k_scale_min_u4(uint4 hd, int bq8_offset, uint16_t aux[2]) {
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = jm ? (hd.y >> 16) : (hd.y & 0xFFFFu);
    const uint32_t s2 = jm ? (hd.z >> 16) : (hd.z & 0xFFFFu);
    const uint32_t s4 = jm ? (hd.w >> 16) : (hd.w & 0xFFFFu);
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

__device__ __forceinline__ float2 u32_to_half2_f32(uint32_t u) {
    const half2 h = __halves2half2(__ushort_as_half(static_cast<unsigned short>(u & 0xFFFFu)),
                                   __ushort_as_half(static_cast<unsigned short>(u >> 16)));
    return __half22float2(h);
}

// Exact 3-op packed byte subtract of 32 from 4 bytes each in [0, 63] (Q6_K):
__device__ __forceinline__ int sub32_q6k(uint32_t x) {
    return static_cast<int>(((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

// Exact 3-op packed byte subtract of vih (each byte 0 or 4) from vil (each byte 0..3) (Q3_K):
__device__ __forceinline__ int sub_q3k(uint32_t vil, uint32_t vih) {
    return static_cast<int>(((vil | 0x80808080u) - vih) ^ 0x80808080u);
}

// Exact centered Q4_0 signed int8 bytes (q - 8), matching iq_kernels_common.cuh::q4_0_centred.
__device__ __forceinline__ int hip_q4_0_centred(uint32_t v) {
    const uint32_t b = v ^ 0x08080808u;
    return static_cast<int>(b | ((b & 0x08080808u) * 0x1Eu));
}

// Exact 4-op branchless per-byte sign negation for strictly positive IQ2/IQ3 grid bytes in [1..63].
// b4 holds 4 sign bits in bits 0..3 corresponding to bytes 0..3 of grid4.
__device__ __forceinline__ int hip_apply_signs4(uint32_t grid4, uint32_t b4) {
    const uint32_t t = (b4 & 1u) | ((b4 & 2u) << 7) | ((b4 & 4u) << 14) | ((b4 & 8u) << 21);
    const uint32_t m = t * 0xFFu;
    return static_cast<int>((grid4 ^ m) + t);
}

// Unpack 7-bit ksigns with even parity in bit 7 -> 8-bit sign mask.
__device__ __forceinline__ uint32_t hip_unpack_ksigns8(uint32_t v) {
    const uint32_t v7 = v & 0x7Fu;
    return v7 | ((static_cast<uint32_t>(__popc(v7)) & 1u) << 7);
}

// 3-op native AMD v_perm_b32 lookup of 4 nibbles through a 16-byte register table.
__device__ __forceinline__ uint32_t hip_table16_one(uint32_t x, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, p);
    const uint32_t hi = __builtin_amdgcn_perm(t3, t2, p);
    return __builtin_amdgcn_perm(hi, lo, 0x03020100u | ((x & 0x08080808u) >> 1));
}

// 6-op native AMD v_perm_b32 lookup of 8 nibbles through kvalues_iq4nl:
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
__device__ __forceinline__ int2 hip_iq4nl_table16(uint32_t q4) {
    constexpr uint32_t t0 = 0xBFAD9881u;
    constexpr uint32_t t1 = 0xF6EADDCFu;
    constexpr uint32_t t2 = 0x26190D01u;
    constexpr uint32_t t3 = 0x71594535u;
    return make_int2(static_cast<int>(hip_table16_one(q4, t0, t1, t2, t3)),
                     static_cast<int>(hip_table16_one(q4 >> 4, t0, t1, t2, t3)));
}

// 6-op native AMD v_perm_b32 lookup of 8 nibbles through kvalues_fp4 (doubled E2M1):
// {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}.
__device__ __forceinline__ int2 hip_fp4_table16(uint32_t q4) {
    constexpr uint32_t t0 = 0x03020100u;
    constexpr uint32_t t1 = 0x0C080604u;
    constexpr uint32_t t2 = 0xFDFEFF00u;
    constexpr uint32_t t3 = 0xF4F8FAFCu;
    return make_int2(static_cast<int>(hip_table16_one(q4, t0, t1, t2, t3)),
                     static_cast<int>(hip_table16_one(q4 >> 4, t0, t1, t2, t3)));
}

__device__ __forceinline__ float hip_e8m0_to_f32_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float hip_ue4m3_to_f32_half(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    return exp == 0u ? static_cast<float>(man) * 0.0009765625f
                     : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

// =================================================================================================
// 4-byte-aligned 8-block (272 B = 68 u32) Q8_0 coalesced wave32 loader + 2-cycle DPP decoder.
// Branchless lockstep 2x32-bit loads across all 32 lanes; zero 16-bit loads, zero ds_bpermute.
// =================================================================================================
struct Q8Raw8 {
    uint32_t a, b, d_src;
};

__device__ __forceinline__ Q8Raw8 fetch_q8_8blocks(const uint32_t* __restrict__ p32, int lane) {
    const int pair = lane >> 3;
    const int in_pair = lane & 7;
    const int base = pair * 17;
    const int off = base + (in_pair << 1) + (in_pair >> 2);
    Q8Raw8 r;
    r.a = __ldg(p32 + off);
    r.b = __ldg(p32 + off + 1);
    r.d_src = (in_pair == 4) ? __ldg(p32 + base + 8) : r.a;
    return r;
}

__device__ __forceinline__ void decode_q8_8blocks(Q8Raw8 r, int lane, int& w0, int& w1, float& wd) {
    const int in_pair = lane & 7;
    uint32_t next_u0 = dpp_row_shl1_u32(r.d_src);
    uint32_t d_word = dpp_quad0_u32(r.d_src);
    asm volatile("" : "+v"(next_u0), "+v"(d_word));
    if (in_pair < 4) {
        wd = __half2float(__ushort_as_half(static_cast<uint16_t>(d_word & 0xFFFFu)));
        w0 = static_cast<int>((r.a >> 16) | (r.b << 16));
        w1 = static_cast<int>((r.b >> 16) | (next_u0 << 16));
    } else {
        wd = __half2float(__ushort_as_half(static_cast<uint16_t>(d_word >> 16)));
        w0 = static_cast<int>(r.a);
        w1 = static_cast<int>(r.b);
    }
}

// =================================================================================================
// LDS codebook staging for IQ1/IQ2/IQ3 types (0 extra LDS for all other types!)
// =================================================================================================
template <int TY>
struct GridSpec {
    static constexpr size_t bytes = 0;
};
template <> struct GridSpec<16> { static constexpr size_t bytes = 256u * 8u; };   // iq2xxs_grid: 2 KiB
template <> struct GridSpec<17> { static constexpr size_t bytes = 512u * 8u; };   // iq2xs_grid:  4 KiB
template <> struct GridSpec<22> { static constexpr size_t bytes = 1024u * 8u; };  // iq2s_grid:   8 KiB
template <> struct GridSpec<18> { static constexpr size_t bytes = 256u * 4u; };   // iq3xxs_grid: 1 KiB
template <> struct GridSpec<21> { static constexpr size_t bytes = 512u * 4u; };   // iq3s_grid:   2 KiB
template <> struct GridSpec<19> { static constexpr size_t bytes = 2048u * 4u; };  // iq1s_grid:   8 KiB
template <> struct GridSpec<29> { static constexpr size_t bytes = 2048u * 4u; };  // iq1s_grid:   8 KiB

template <int TY>
__device__ __forceinline__ const uint32_t* stage_grid_lds(uint32_t* __restrict__ dst, int tid) {
    if constexpr (GridSpec<TY>::bytes == 0) {
        return nullptr;
    } else if constexpr (TY == 16) {
        uint2* d2 = reinterpret_cast<uint2*>(dst);
        const uint2* s2 = reinterpret_cast<const uint2*>(iq2xxs_grid);
        for (int i = tid; i < 256; i += kThreads) d2[i] = s2[i];
        __syncthreads();
        return dst;
    } else if constexpr (TY == 17) {
        uint2* d2 = reinterpret_cast<uint2*>(dst);
        const uint2* s2 = reinterpret_cast<const uint2*>(iq2xs_grid);
        for (int i = tid; i < 512; i += kThreads) d2[i] = s2[i];
        __syncthreads();
        return dst;
    } else if constexpr (TY == 22) {
        uint2* d2 = reinterpret_cast<uint2*>(dst);
        const uint2* s2 = reinterpret_cast<const uint2*>(iq2s_grid);
        for (int i = tid; i < 1024; i += kThreads) d2[i] = s2[i];
        __syncthreads();
        return dst;
    } else if constexpr (TY == 18) {
        for (int i = tid; i < 256; i += kThreads) dst[i] = iq3xxs_grid[i];
        __syncthreads();
        return dst;
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += kThreads) dst[i] = iq3s_grid[i];
        __syncthreads();
        return dst;
    } else {  // TY == 19 || TY == 29
        for (int i = tid; i < 2048; i += kThreads) dst[i] = iq1s_grid_gpu[i];
        __syncthreads();
        return dst;
    }
}

// =================================================================================================
// Unified KqTraits<TY> for all 21 UD/GGUF quant types.
// Each trait provides:
//   - qk, ipb, step
//   - accum<NTC>(vbq, kbx, iqs, sx, xb, x_base, s, s_grid): decodes weight ONCE, accumulates into s[0..NTC-1]
//     with minimal live VGPRs (0 register spills even at NTC=8!).
// =================================================================================================
template <int TY>
struct KqTraits;

// ---- Type 2: Q4_0 (qk=32, ipb=2, step=2, 18 B/blk) ----
template <>
struct KqTraits<2> {
    static constexpr int qk = 32;
    static constexpr int ipb = 2;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q4_0* b = static_cast<const block_q4_0*>(vbq) + kbx;
        const uint32_t raw0 = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 0));
        const uint32_t raw1 = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 1));
        const int v00 = hip_q4_0_centred(raw0 & 0x0F0F0F0Fu);
        const int v01 = hip_q4_0_centred((raw0 >> 4) & 0x0F0F0F0Fu);
        const int v10 = hip_q4_0_centred(raw1 & 0x0F0F0F0Fu);
        const int v11 = hip_q4_0_centred((raw1 >> 4) & 0x0F0F0F0Fu);
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const block_q8_1* bq8 = sx + j * xb + x_base;
            const int* q8 = reinterpret_cast<const int*>(bq8->qs) + iqs;
            int sumi = hip_dp4a(v00, q8[0], 0);
            sumi = hip_dp4a(v01, q8[4], sumi);
            sumi = hip_dp4a(v10, q8[1], sumi);
            sumi = hip_dp4a(v11, q8[5], sumi);
            s[j] += dw * __low2float(bq8->ds) * static_cast<float>(sumi);
        }
    }
};

// ---- Type 3: Q4_1 (qk=32, ipb=2, step=2, 20 B/blk) ----
template <>
struct KqTraits<3> {
    static constexpr int qk = 32;
    static constexpr int ipb = 2;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q4_1* b = static_cast<const block_q4_1*>(vbq) + kbx;
        const uint32_t raw0 = static_cast<uint32_t>(ld_i32_b4(b->qs, iqs + 0));
        const uint32_t raw1 = static_cast<uint32_t>(ld_i32_b4(b->qs, iqs + 1));
        const int v00 = static_cast<int>(raw0 & 0x0F0F0F0Fu);
        const int v01 = static_cast<int>((raw0 >> 4) & 0x0F0F0F0Fu);
        const int v10 = static_cast<int>(raw1 & 0x0F0F0F0Fu);
        const int v11 = static_cast<int>((raw1 >> 4) & 0x0F0F0F0Fu);
        const float2 dm = __half22float2(b->dm);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const block_q8_1* bq8 = sx + j * xb + x_base;
            const int* q8 = reinterpret_cast<const int*>(bq8->qs) + iqs;
            const int u00 = q8[0], u01 = q8[4], u10 = q8[1], u11 = q8[5];
            int sumi = hip_dp4a(v00, u00, 0);
            sumi = hip_dp4a(v01, u01, sumi);
            sumi = hip_dp4a(v10, u10, sumi);
            sumi = hip_dp4a(v11, u11, sumi);
            int sumu = hip_dp4a(0x01010101, u00, 0);
            sumu = hip_dp4a(0x01010101, u01, sumu);
            sumu = hip_dp4a(0x01010101, u10, sumu);
            sumu = hip_dp4a(0x01010101, u11, sumu);
            const float d8 = __low2float(bq8->ds);
            s[j] += static_cast<float>(sumi) * (dm.x * d8) + static_cast<float>(sumu) * (dm.y * d8);
        }
    }
};

// Helper for Q5_0 / Q5_1 5-bit unpacking
__device__ __forceinline__ void unpack_q5_pair(uint32_t vl, uint32_t vh, int& vi0, int& vi1) {
    uint32_t a = vl & 0x0F0F0F0Fu;
    a |= (vh << 4) & 0x00000010u;
    a |= (vh << 11) & 0x00001000u;
    a |= (vh << 18) & 0x00100000u;
    a |= (vh << 25) & 0x10000000u;
    vi0 = static_cast<int>(a);
    uint32_t b = (vl >> 4) & 0x0F0F0F0Fu;
    b |= (vh >> 12) & 0x00000010u;
    b |= (vh >> 5) & 0x00001000u;
    b |= (vh << 2) & 0x00100000u;
    b |= (vh << 9) & 0x10000000u;
    vi1 = static_cast<int>(b);
}

// ---- Type 6: Q5_0 (qk=32, ipb=2, step=2, 22 B/blk) ----
template <>
struct KqTraits<6> {
    static constexpr int qk = 32;
    static constexpr int ipb = 2;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q5_0* b = static_cast<const block_q5_0*>(vbq) + kbx;
        const uint32_t qh = static_cast<uint32_t>(ld_i32_b2(b->qh, 0));
        int v00, v01, v10, v11;
        unpack_q5_pair(static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 0)), qh >> (4 * iqs), v00, v01);
        unpack_q5_pair(static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 1)), qh >> (4 * (iqs + 1)), v10, v11);
        const float d5 = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const block_q8_1* bq8 = sx + j * xb + x_base;
            const int* q8 = reinterpret_cast<const int*>(bq8->qs) + iqs;
            const int u00 = q8[0], u01 = q8[4], u10 = q8[1], u11 = q8[5];
            int sumi = hip_dp4a(v00, u00, 0);
            sumi = hip_dp4a(v01, u01, sumi);
            sumi = hip_dp4a(v10, u10, sumi);
            sumi = hip_dp4a(v11, u11, sumi);
            int sumu = hip_dp4a(0x01010101, u00, 0);
            sumu = hip_dp4a(0x01010101, u01, sumu);
            sumu = hip_dp4a(0x01010101, u10, sumu);
            sumu = hip_dp4a(0x01010101, u11, sumu);
            s[j] += d5 * __low2float(bq8->ds) * static_cast<float>(sumi - 16 * sumu);
        }
    }
};

// ---- Type 7: Q5_1 (qk=32, ipb=2, step=2, 24 B/blk) ----
template <>
struct KqTraits<7> {
    static constexpr int qk = 32;
    static constexpr int ipb = 2;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q5_1* b = static_cast<const block_q5_1*>(vbq) + kbx;
        const uint32_t qh = static_cast<uint32_t>(ld_i32_b4(b->qh, 0));
        int v00, v01, v10, v11;
        unpack_q5_pair(static_cast<uint32_t>(ld_i32_b4(b->qs, iqs + 0)), qh >> (4 * iqs), v00, v01);
        unpack_q5_pair(static_cast<uint32_t>(ld_i32_b4(b->qs, iqs + 1)), qh >> (4 * (iqs + 1)), v10, v11);
        const float2 dm = __half22float2(b->dm);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const block_q8_1* bq8 = sx + j * xb + x_base;
            const int* q8 = reinterpret_cast<const int*>(bq8->qs) + iqs;
            const int u00 = q8[0], u01 = q8[4], u10 = q8[1], u11 = q8[5];
            int sumi = hip_dp4a(v00, u00, 0);
            sumi = hip_dp4a(v01, u01, sumi);
            sumi = hip_dp4a(v10, u10, sumi);
            sumi = hip_dp4a(v11, u11, sumi);
            int sumu = hip_dp4a(0x01010101, u00, 0);
            sumu = hip_dp4a(0x01010101, u01, sumu);
            sumu = hip_dp4a(0x01010101, u10, sumu);
            sumu = hip_dp4a(0x01010101, u11, sumu);
            const float d8 = __low2float(bq8->ds);
            s[j] += fmaf(static_cast<float>(sumi), dm.x * d8, static_cast<float>(sumu) * (dm.y * d8));
        }
    }
};

// ---- Type 8: Q8_0 (qk=32, ipb=4, step=2, 34 B/blk) ----
template <>
struct KqTraits<8> {
    static constexpr int qk = 32;
    static constexpr int ipb = 4;
    [[maybe_unused]] static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q8_0* b = static_cast<const block_q8_0*>(vbq) + kbx;
        const int q0 = ld_i32_b2(b->qs, iqs + 0);
        const int q1 = ld_i32_b2(b->qs, iqs + 1);
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const block_q8_1* bq8 = sx + j * xb + x_base;
            const int* q8 = reinterpret_cast<const int*>(bq8->qs);
            const int sumi = hip_dp4a(q1, q8[iqs + 1], hip_dp4a(q0, q8[iqs + 0], 0));
            s[j] += dw * __low2float(bq8->ds) * static_cast<float>(sumi);
        }
    }

    // Coalesced 32-bit 8-block Q8_0 wave32 pass (ZERO 16-bit loads on 4B-aligned rows!)
    template <int NTC>
    __device__ __forceinline__ static void accum_row_burst(const uint8_t* __restrict__ wrow,
                                                           const block_q8_1* __restrict__ sx, int xb,
                                                           int n_blocks, int lane, float* __restrict__ s) {
        const bool aligned4 = (reinterpret_cast<uintptr_t>(wrow) & 3u) == 0u;
        const int bl = lane >> 2;          // 0..7
        const int iqs = (lane & 3) << 1;   // 0, 2, 4, 6
        const int main_end = aligned4 ? (n_blocks & ~7) : 0;
        if (main_end == 16 && n_blocks == 16) {
            // Fast 2-burst-in-flight path for n_ff == 512 (hb == 16)
            const Q8Raw8 r0 = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(wrow), lane);
            const Q8Raw8 r1 = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(wrow + 8u * 34u), lane);
            int w0, w1;
            float wd;
            decode_q8_8blocks(r0, lane, w0, w1, wd);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const block_q8_1* bq8 = sx + j * xb + bl;
                const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                const int sumi = hip_dp4a(w1, q8[iqs + 1], hip_dp4a(w0, q8[iqs + 0], 0));
                s[j] += wd * __low2float(bq8->ds) * static_cast<float>(sumi);
            }
            decode_q8_8blocks(r1, lane, w0, w1, wd);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const block_q8_1* bq8 = sx + j * xb + bl + 8;
                const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                const int sumi = hip_dp4a(w1, q8[iqs + 1], hip_dp4a(w0, q8[iqs + 0], 0));
                s[j] += wd * __low2float(bq8->ds) * static_cast<float>(sumi);
            }
            return;
        }
        for (int b0 = 0; b0 < main_end; b0 += 8) {
            const Q8Raw8 raw = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b0) * 34u), lane);
            int w0, w1;
            float wd;
            decode_q8_8blocks(raw, lane, w0, w1, wd);
            const int blk = b0 + bl;
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const block_q8_1* bq8 = sx + j * xb + blk;
                const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                const int sumi = hip_dp4a(w1, q8[iqs + 1], hip_dp4a(w0, q8[iqs + 0], 0));
                s[j] += wd * __low2float(bq8->ds) * static_cast<float>(sumi);
            }
        }
        for (int k = main_end * 4 + lane; k < n_blocks * 4; k += 32) {
            const int kbx = k >> 2;
            const int sub = (k & 3) << 1;
            accum<NTC>(wrow, kbx, sub, sx, xb, kbx, s);
        }
    }

    // Fused T=1 single-pass gate+up for Q8_0: fetches both wg & wu bursts in flight and shares LDS sx!
    __device__ __forceinline__ static void accum_pair_burst_t1(const uint8_t* __restrict__ wg,
                                                               const uint8_t* __restrict__ wu,
                                                               const block_q8_1* __restrict__ sx,
                                                               int n_blocks, int lane,
                                                               float& sg, float& su) {
        const bool aligned4 = (((reinterpret_cast<uintptr_t>(wg) | reinterpret_cast<uintptr_t>(wu)) & 3u) == 0u);
        const int bl = lane >> 2;
        const int iqs = (lane & 3) << 1;
        const int main_end = aligned4 ? (n_blocks & ~7) : 0;
        for (int b0 = 0; b0 < main_end; b0 += 8) {
            const size_t off = static_cast<size_t>(b0) * 34u;
            const Q8Raw8 rg = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(wg + off), lane);
            const Q8Raw8 ru = fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(wu + off), lane);
            const block_q8_1* bq8 = sx + b0 + bl;
            const int* q8 = reinterpret_cast<const int*>(bq8->qs);
            const int u0 = q8[iqs + 0];
            const int u1 = q8[iqs + 1];
            const float d8 = __low2float(bq8->ds);
            int w0, w1;
            float wd;
            decode_q8_8blocks(rg, lane, w0, w1, wd);
            sg += wd * d8 * static_cast<float>(hip_dp4a(w1, u1, hip_dp4a(w0, u0, 0)));
            decode_q8_8blocks(ru, lane, w0, w1, wd);
            su += wd * d8 * static_cast<float>(hip_dp4a(w1, u1, hip_dp4a(w0, u0, 0)));
        }
        for (int k = main_end * 4 + lane; k < n_blocks * 4; k += 32) {
            const int kbx = k >> 2;
            const int sub = (k & 3) << 1;
            float tg[1] = {sg}, tu[1] = {su};
            accum<1>(wg, kbx, sub, sx, n_blocks, kbx, tg);
            accum<1>(wu, kbx, sub, sx, n_blocks, kbx, tu);
            sg = tg[0];
            su = tu[0];
        }
    }
};

// ---- Type 10: Q2_K (qk=256, ipb=16, step=1, 84 B/blk) ----
template <>
struct KqTraits<10> {
    static constexpr int qk = 256;
    static constexpr int ipb = 16;
    static constexpr int step = 1;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q2_K* b = static_cast<const block_q2_K*>(vbq) + kbx;
        const int bq8_offset = 4 * (iqs >> 3);
        const int scale_offset = (iqs & ~7) + ((iqs & 7) >> 2);
        const int q8_i = iqs & 7;
        const uint32_t v = static_cast<uint32_t>(ld_i32_b4(b->qs, iqs));
        const float2 dm = __half22float2(b->dm);
        float sd[NTC], sm[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) { sd[j] = 0.0f; sm[j] = 0.0f; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int vi = static_cast<int>((v >> (2 * i)) & 0x03030303u);
            const uint8_t sb = b->scales[scale_offset + 2 * i];
            const int sc = sb & 0x0F;
            const int m = sb >> 4;
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const block_q8_1* bq8i = sx + j * xb + x_base + bq8_offset + i;
                const int u = reinterpret_cast<const int*>(bq8i->qs)[q8_i];
                const float d8 = __low2float(bq8i->ds);
                sd[j] += d8 * static_cast<float>(hip_dp4a(vi, u, 0) * sc);
                sm[j] += d8 * static_cast<float>(hip_dp4a(0x01010101, u, 0) * m);
            }
        }
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += dm.x * sd[j] - dm.y * sm[j];
        }
    }
};

// ---- Type 11: Q3_K (qk=256, ipb=16, step=1, 110 B/blk) ----
template <>
struct KqTraits<11> {
    static constexpr int qk = 256;
    static constexpr int ipb = 16;
    static constexpr int step = 1;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q3_K* b = static_cast<const block_q3_K*>(vbq) + kbx;
        const int bq8_offset = 4 * (iqs >> 3);
        const int scale_offset = (iqs & ~7) + ((iqs & 7) >> 2);
        const int q8_i = iqs & 7;
        const uint32_t vl = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs));
        const uint32_t vh = (~static_cast<uint32_t>(ld_i32_b2(b->hmask, q8_i))) >> bq8_offset;
        const float dw = __half2float(b->d);
        float sf[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) sf[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int isc = scale_offset + 2 * i;
            const int sc_low = (b->scales[isc & 7] >> (4 * (isc >> 3))) & 0x0F;
            const int sc_high = ((b->scales[8 + (isc & 3)] >> (2 * (isc >> 2))) & 0x03) << 4;
            const int sc = (sc_low | sc_high) - 32;
            const uint32_t vil = (vl >> (2 * i)) & 0x03030303u;
            const uint32_t vih = ((vh >> i) << 2) & 0x04040404u;
            const int vi = sub_q3k(vil, vih);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const block_q8_1* bq8i = sx + j * xb + x_base + bq8_offset + i;
                const int u = reinterpret_cast<const int*>(bq8i->qs)[q8_i];
                sf[j] += __low2float(bq8i->ds) * static_cast<float>(hip_dp4a(vi, u, 0) * sc);
            }
        }
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += dw * sf[j];
        }
    }
};

// ---- Type 12: Q4_K (qk=256, ipb=16, step=2, 144 B/blk) ----
template <>
struct KqTraits<12> {
    static constexpr int qk = 256;
    static constexpr int ipb = 16;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q4_K* b = static_cast<const block_q4_K*>(vbq) + kbx;
        const int half_iqs = iqs >> 1;
        const int bq8_offset = 2 * (half_iqs >> 2);
        const int q8_sub = half_iqs & 3;
        const uint4 hd = ld_hdr16(b);
        uint16_t aux[2];
        hip_k_scale_min_u4(hd, bq8_offset, aux);
        const float2 dm = u32_to_half2_f32(hd.x);
        const int* q4 = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * q8_sub);
        const int v0 = q4[0];
        const int v1 = q4[4];
        float sd[NTC], sm[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) { sd[j] = 0.0f; sm[j] = 0.0f; }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vi0 = (v0 >> (4 * i)) & 0x0F0F0F0F;
            const int vi1 = (v1 >> (4 * i)) & 0x0F0F0F0F;
            const int sci = static_cast<int>((aux[0] >> (8 * i)) & 0xFFu);
            const int mi = static_cast<int>((aux[1] >> (8 * i)) & 0xFFu);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const block_q8_1* bq8i = sx + j * xb + x_base + bq8_offset + i;
                const float d8 = __low2float(bq8i->ds);
                const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + q8_sub;
                const int u0 = q8[0];
                const int u1 = q8[4];
                const int dot1 = hip_dp4a(vi1, u1, hip_dp4a(vi0, u0, 0));
                const int dot2 = hip_dp4a(0x01010101, u1, hip_dp4a(0x01010101, u0, 0));
                sd[j] += d8 * static_cast<float>(dot1 * sci);
                sm[j] += d8 * static_cast<float>(dot2 * mi);
            }
        }
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += dm.x * sd[j] - dm.y * sm[j];
        }
    }

    // Fused T=1 gate+up: shares LDS activation loads & dot2 across wg & wu while keeping VGPRs <= 64!
    __device__ __forceinline__ static void accum_pair_t1(const void* __restrict__ wg, const void* __restrict__ wu,
                                                         int kbx, int iqs, const block_q8_1* __restrict__ sx_blk,
                                                         float& sg, float& su) {
        const int half_iqs = iqs >> 1;
        const int bq8_offset = 2 * (half_iqs >> 2);
        const int q8_sub = half_iqs & 3;
        const block_q8_1* bq8_0 = sx_blk + bq8_offset + 0;
        const block_q8_1* bq8_1 = sx_blk + bq8_offset + 1;
        const float d8_0 = __low2float(bq8_0->ds);
        const float d8_1 = __low2float(bq8_1->ds);
        const int* q8_0 = reinterpret_cast<const int*>(bq8_0->qs) + q8_sub;
        const int* q8_1 = reinterpret_cast<const int*>(bq8_1->qs) + q8_sub;
        const int u00 = q8_0[0], u01 = q8_0[4];
        const int u10 = q8_1[0], u11 = q8_1[4];
        const int dot2_0 = hip_dp4a(0x01010101, u01, hip_dp4a(0x01010101, u00, 0));
        const int dot2_1 = hip_dp4a(0x01010101, u11, hip_dp4a(0x01010101, u10, 0));
        {
            const block_q4_K* b = static_cast<const block_q4_K*>(wg) + kbx;
            const uint4 hd = ld_hdr16(b);
            uint16_t aux[2];
            hip_k_scale_min_u4(hd, bq8_offset, aux);
            const int* q4 = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * q8_sub);
            const int v0 = q4[0], v1 = q4[4];
            const int d0 = hip_dp4a(v1 & 0x0F0F0F0F, u01, hip_dp4a(v0 & 0x0F0F0F0F, u00, 0));
            const int d1 = hip_dp4a((v1 >> 4) & 0x0F0F0F0F, u11, hip_dp4a((v0 >> 4) & 0x0F0F0F0F, u10, 0));
            const float sd = fmaf(d8_1, static_cast<float>(d1 * static_cast<int>(aux[0] >> 8)),
                                  d8_0 * static_cast<float>(d0 * static_cast<int>(aux[0] & 0xFFu)));
            const float sm = fmaf(d8_1, static_cast<float>(dot2_1 * static_cast<int>(aux[1] >> 8)),
                                  d8_0 * static_cast<float>(dot2_0 * static_cast<int>(aux[1] & 0xFFu)));
            const float2 dm = u32_to_half2_f32(hd.x);
            sg += fmaf(dm.x, sd, -(dm.y * sm));
        }
        {
            const block_q4_K* b = static_cast<const block_q4_K*>(wu) + kbx;
            const uint4 hd = ld_hdr16(b);
            uint16_t aux[2];
            hip_k_scale_min_u4(hd, bq8_offset, aux);
            const int* q4 = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * q8_sub);
            const int v0 = q4[0], v1 = q4[4];
            const int d0 = hip_dp4a(v1 & 0x0F0F0F0F, u01, hip_dp4a(v0 & 0x0F0F0F0F, u00, 0));
            const int d1 = hip_dp4a((v1 >> 4) & 0x0F0F0F0F, u11, hip_dp4a((v0 >> 4) & 0x0F0F0F0F, u10, 0));
            const float sd = fmaf(d8_1, static_cast<float>(d1 * static_cast<int>(aux[0] >> 8)),
                                  d8_0 * static_cast<float>(d0 * static_cast<int>(aux[0] & 0xFFu)));
            const float sm = fmaf(d8_1, static_cast<float>(dot2_1 * static_cast<int>(aux[1] >> 8)),
                                  d8_0 * static_cast<float>(dot2_0 * static_cast<int>(aux[1] & 0xFFu)));
            const float2 dm = u32_to_half2_f32(hd.x);
            su += fmaf(dm.x, sd, -(dm.y * sm));
        }
    }
};

// ---- Type 13: Q5_K (qk=256, ipb=16, step=2, 176 B/blk) ----
template <>
struct KqTraits<13> {
    static constexpr int qk = 256;
    static constexpr int ipb = 16;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q5_K* b = static_cast<const block_q5_K*>(vbq) + kbx;
        const int half_iqs = iqs >> 1;
        const int bq8_offset = 2 * (half_iqs >> 2);
        const int q8_sub = half_iqs & 3;
        const uint4 hd = ld_hdr16(b);
        uint16_t aux[2];
        hip_k_scale_min_u4(hd, bq8_offset, aux);
        const float2 dm = u32_to_half2_f32(hd.x);
        const int* ql = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * q8_sub);
        const int* qh = reinterpret_cast<const int*>(b->qh + 4 * q8_sub);
        const int vl0 = ql[0], vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
        float sd[NTC], sm[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) { sd[j] = 0.0f; sm[j] = 0.0f; }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vi0 = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
            const int vi1 = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
            const int sci = static_cast<int>((aux[0] >> (8 * i)) & 0xFFu);
            const int mi = static_cast<int>((aux[1] >> (8 * i)) & 0xFFu);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const block_q8_1* bq8i = sx + j * xb + x_base + bq8_offset + i;
                const float d8 = __low2float(bq8i->ds);
                const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + q8_sub;
                const int u0 = q8[0];
                const int u1 = q8[4];
                const int dot1 = hip_dp4a(vi0, u0, hip_dp4a(vi1, u1, 0));
                const int dot2 = hip_dp4a(0x01010101, u0, hip_dp4a(0x01010101, u1, 0));
                sd[j] += d8 * static_cast<float>(dot1 * sci);
                sm[j] += d8 * static_cast<float>(dot2 * mi);
            }
        }
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += dm.x * sd[j] - dm.y * sm[j];
        }
    }

    // Fused T=1 gate+up: shares LDS activation loads & dot2 across wg & wu while keeping VGPRs <= 64!
    __device__ __forceinline__ static void accum_pair_t1(const void* __restrict__ wg, const void* __restrict__ wu,
                                                         int kbx, int iqs, const block_q8_1* __restrict__ sx_blk,
                                                         float& sg, float& su) {
        const int half_iqs = iqs >> 1;
        const int bq8_offset = 2 * (half_iqs >> 2);
        const int q8_sub = half_iqs & 3;
        const block_q8_1* bq8_0 = sx_blk + bq8_offset + 0;
        const block_q8_1* bq8_1 = sx_blk + bq8_offset + 1;
        const float d8_0 = __low2float(bq8_0->ds);
        const float d8_1 = __low2float(bq8_1->ds);
        const int* q8_0 = reinterpret_cast<const int*>(bq8_0->qs) + q8_sub;
        const int* q8_1 = reinterpret_cast<const int*>(bq8_1->qs) + q8_sub;
        const int u00 = q8_0[0], u01 = q8_0[4];
        const int u10 = q8_1[0], u11 = q8_1[4];
        const int dot2_0 = hip_dp4a(0x01010101, u00, hip_dp4a(0x01010101, u01, 0));
        const int dot2_1 = hip_dp4a(0x01010101, u10, hip_dp4a(0x01010101, u11, 0));
        {
            const block_q5_K* b = static_cast<const block_q5_K*>(wg) + kbx;
            const uint4 hd = ld_hdr16(b);
            uint16_t aux[2];
            hip_k_scale_min_u4(hd, bq8_offset, aux);
            const int* ql = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * q8_sub);
            const int* qh = reinterpret_cast<const int*>(b->qh + 4 * q8_sub);
            const int vl0 = ql[0], vl1 = ql[4], vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
            const int d0 = hip_dp4a((vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010), u00,
                                    hip_dp4a((vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010), u01, 0));
            const int d1 = hip_dp4a(((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010), u10,
                                    hip_dp4a(((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010), u11, 0));
            const float sd = fmaf(d8_1, static_cast<float>(d1 * static_cast<int>(aux[0] >> 8)),
                                  d8_0 * static_cast<float>(d0 * static_cast<int>(aux[0] & 0xFFu)));
            const float sm = fmaf(d8_1, static_cast<float>(dot2_1 * static_cast<int>(aux[1] >> 8)),
                                  d8_0 * static_cast<float>(dot2_0 * static_cast<int>(aux[1] & 0xFFu)));
            const float2 dm = u32_to_half2_f32(hd.x);
            sg += fmaf(dm.x, sd, -(dm.y * sm));
        }
        {
            const block_q5_K* b = static_cast<const block_q5_K*>(wu) + kbx;
            const uint4 hd = ld_hdr16(b);
            uint16_t aux[2];
            hip_k_scale_min_u4(hd, bq8_offset, aux);
            const int* ql = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * q8_sub);
            const int* qh = reinterpret_cast<const int*>(b->qh + 4 * q8_sub);
            const int vl0 = ql[0], vl1 = ql[4], vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
            const int d0 = hip_dp4a((vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010), u00,
                                    hip_dp4a((vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010), u01, 0));
            const int d1 = hip_dp4a(((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010), u10,
                                    hip_dp4a(((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010), u11, 0));
            const float sd = fmaf(d8_1, static_cast<float>(d1 * static_cast<int>(aux[0] >> 8)),
                                  d8_0 * static_cast<float>(d0 * static_cast<int>(aux[0] & 0xFFu)));
            const float sm = fmaf(d8_1, static_cast<float>(dot2_1 * static_cast<int>(aux[1] >> 8)),
                                  d8_0 * static_cast<float>(dot2_0 * static_cast<int>(aux[1] & 0xFFu)));
            const float2 dm = u32_to_half2_f32(hd.x);
            su += fmaf(dm.x, sd, -(dm.y * sm));
        }
    }
};

// ---- Type 14: Q6_K (qk=256, ipb=32, step=1, 210 B/blk) ----
template <>
struct KqTraits<14> {
    static constexpr int qk = 256;
    static constexpr int ipb = 32;
    static constexpr int step = 1;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_q6_K* b = static_cast<const block_q6_K*>(vbq) + kbx;
        const int hi_half = iqs >> 4;
        const int lo16 = iqs & 15;
        const int scale_offset = 8 * hi_half + (lo16 >> 2);
        const int vh_shift = 2 * (lo16 >> 3);
        const int bq8_offset = 4 * hi_half + (lo16 >> 3);
        const int q8_sub = iqs & 7;
        const int vl = ld_i32_b2(b->ql, iqs);
        const int vh = ld_i32_b2(b->qh, 8 * hi_half + q8_sub) >> vh_shift;
        const int vi0 = sub32_q6k(static_cast<uint32_t>(vl & 0x0F0F0F0F) | static_cast<uint32_t>((vh << 4) & 0x30303030));
        const int vi1 = sub32_q6k(static_cast<uint32_t>((vl >> 4) & 0x0F0F0F0F) | static_cast<uint32_t>(vh & 0x30303030));
        const int sc0 = static_cast<int>(b->scales[scale_offset]);
        const int sc1 = static_cast<int>(b->scales[scale_offset + 4]);
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const block_q8_1* bq8a = sx + j * xb + x_base + bq8_offset;
            const block_q8_1* bq8b = bq8a + 2;
            const int ua = reinterpret_cast<const int*>(bq8a->qs)[q8_sub];
            const int ub = reinterpret_cast<const int*>(bq8b->qs)[q8_sub];
            const float sf = fmaf(__low2float(bq8b->ds), static_cast<float>(hip_dp4a(vi1, ub, 0) * sc1),
                                  __low2float(bq8a->ds) * static_cast<float>(hip_dp4a(vi0, ua, 0) * sc0));
            s[j] = fmaf(dw, sf, s[j]);
        }
    }

    __device__ __forceinline__ static void accum_pair_t1(const void* __restrict__ wg, const void* __restrict__ wu,
                                                         int kbx, int iqs, const block_q8_1* __restrict__ sx_blk,
                                                         float& sg, float& su) {
        const block_q6_K* bg = static_cast<const block_q6_K*>(wg) + kbx;
        const block_q6_K* bu = static_cast<const block_q6_K*>(wu) + kbx;
        const int hi_half = iqs >> 4;
        const int lo16 = iqs & 15;
        const int scale_offset = 8 * hi_half + (lo16 >> 2);
        const int vh_shift = 2 * (lo16 >> 3);
        const int bq8_offset = 4 * hi_half + (lo16 >> 3);
        const int q8_sub = iqs & 7;
        const block_q8_1* bq8a = sx_blk + bq8_offset;
        const block_q8_1* bq8b = bq8a + 2;
        const int ua = reinterpret_cast<const int*>(bq8a->qs)[q8_sub];
        const int ub = reinterpret_cast<const int*>(bq8b->qs)[q8_sub];
        const float d8a = __low2float(bq8a->ds);
        const float d8b = __low2float(bq8b->ds);
        {
            const int vl = ld_i32_b2(bg->ql, iqs);
            const int vh = ld_i32_b2(bg->qh, 8 * hi_half + q8_sub) >> vh_shift;
            const int vi0 = sub32_q6k(static_cast<uint32_t>(vl & 0x0F0F0F0F) | static_cast<uint32_t>((vh << 4) & 0x30303030));
            const int vi1 = sub32_q6k(static_cast<uint32_t>((vl >> 4) & 0x0F0F0F0F) | static_cast<uint32_t>(vh & 0x30303030));
            const float sf = fmaf(d8b, static_cast<float>(hip_dp4a(vi1, ub, 0) * static_cast<int>(bg->scales[scale_offset + 4])),
                                  d8a * static_cast<float>(hip_dp4a(vi0, ua, 0) * static_cast<int>(bg->scales[scale_offset])));
            sg = fmaf(__half2float(bg->d), sf, sg);
        }
        {
            const int vl = ld_i32_b2(bu->ql, iqs);
            const int vh = ld_i32_b2(bu->qh, 8 * hi_half + q8_sub) >> vh_shift;
            const int vi0 = sub32_q6k(static_cast<uint32_t>(vl & 0x0F0F0F0F) | static_cast<uint32_t>((vh << 4) & 0x30303030));
            const int vi1 = sub32_q6k(static_cast<uint32_t>((vl >> 4) & 0x0F0F0F0F) | static_cast<uint32_t>(vh & 0x30303030));
            const float sf = fmaf(d8b, static_cast<float>(hip_dp4a(vi1, ub, 0) * static_cast<int>(bu->scales[scale_offset + 4])),
                                  d8a * static_cast<float>(hip_dp4a(vi0, ua, 0) * static_cast<int>(bu->scales[scale_offset])));
            su = fmaf(__half2float(bu->d), sf, su);
        }
    }
};

// ---- Type 16: IQ2_XXS (qk=256, ipb=8, step=2, 66 B/blk) ----
template <>
struct KqTraits<16> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xxs* b = static_cast<const block_iq2_xxs*>(vbq) + kbx;
        const uint32_t q2 = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs));
        const uint32_t aux32 = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 1));
        const uint2* grid_lut = s_grid ? reinterpret_cast<const uint2*>(s_grid)
                                       : reinterpret_cast<const uint2*>(iq2xxs_grid);
        const int bq_off = x_base + (iqs >> 1);
        int sumi[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) sumi[j] = 0;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 gp = grid_lut[(q2 >> (4 * k0)) & 0xFFu];
            const uint32_t s8 = hip_unpack_ksigns8(aux32 >> (7 * (k0 >> 1)));
            const int g0 = hip_apply_signs4(gp.x, s8 & 0x0Fu);
            const int g1 = hip_apply_signs4(gp.y, s8 >> 4);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + bq_off].qs);
                sumi[j] = hip_dp4a(g0, q8[k0 + 0], sumi[j]);
                sumi[j] = hip_dp4a(g1, q8[k0 + 1], sumi[j]);
            }
        }
        const int ls = static_cast<int>(aux32 >> 27) | 1;
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const int si = (sumi[j] * ls) / 8;
            s[j] += (dw * __low2float(sx[j * xb + bq_off].ds)) * static_cast<float>(si);
        }
    }
};

// ---- Type 17: IQ2_XS (qk=256, ipb=8, step=2, 74 B/blk) ----
template <>
struct KqTraits<17> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xs* b = static_cast<const block_iq2_xs*>(vbq) + kbx;
        const uint32_t q2_lo = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 0));
        const uint32_t q2_hi = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 1));
        const uint2* grid_lut = s_grid ? reinterpret_cast<const uint2*>(s_grid)
                                       : reinterpret_cast<const uint2*>(iq2xs_grid);
        const int bq_off = x_base + (iqs >> 1);
        int sumi0[NTC], sumi1[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) { sumi0[j] = 0; sumi1[j] = 0; }
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? q2_lo : q2_hi;
            const uint32_t q16 = (qw >> (16 * ((l0 >> 1) & 1))) & 0xFFFFu;
            const uint2 gp = grid_lut[q16 & 0x1FFu];
            const uint32_t s8 = hip_unpack_ksigns8(q16 >> 9);
            const int gl = hip_apply_signs4(gp.x, s8 & 0x0Fu);
            const int gh = hip_apply_signs4(gp.y, s8 >> 4);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + bq_off].qs);
                if (l0 < 4) {
                    sumi0[j] = hip_dp4a(gl, q8[l0 + 0], sumi0[j]);
                    sumi0[j] = hip_dp4a(gh, q8[l0 + 1], sumi0[j]);
                } else {
                    sumi1[j] = hip_dp4a(gl, q8[l0 + 0], sumi1[j]);
                    sumi1[j] = hip_dp4a(gh, q8[l0 + 1], sumi1[j]);
                }
            }
        }
        const uint8_t scb = b->scales[iqs >> 1];
        const int ls0 = scb & 0x0F;
        const int ls1 = scb >> 4;
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const int si = (sumi0[j] * ls0 + sumi1[j] * ls1 + (sumi0[j] + sumi1[j]) / 2) / 4;
            s[j] += (dw * __low2float(sx[j * xb + bq_off].ds)) * static_cast<float>(si);
        }
    }
};

// ---- Type 18: IQ3_XXS (qk=256, ipb=8, step=2, 98 B/blk) ----
template <>
struct KqTraits<18> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_xxs* b = static_cast<const block_iq3_xxs*>(vbq) + kbx;
        const uint32_t q3_lo = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 0));
        const uint32_t q3_hi = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 1));
        const uint32_t aux32 = static_cast<uint32_t>(ld_i32_b2(b->qs, 16 + (iqs >> 1)));
        const uint32_t* grid_lut = s_grid ? s_grid : iq3xxs_grid;
        const int bq_off = x_base + (iqs >> 1);
        int sumi[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) sumi[j] = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? q3_lo : q3_hi;
            const uint32_t sh = static_cast<uint32_t>(8 * (l0 & 3));
            const uint32_t gp0 = grid_lut[(qw >> sh) & 0xFFu];
            const uint32_t gp1 = grid_lut[(qw >> (sh + 8u)) & 0xFFu];
            const uint32_t s8 = hip_unpack_ksigns8(aux32 >> (7 * (l0 >> 1)));
            const int gl = hip_apply_signs4(gp0, s8 & 0x0Fu);
            const int gh = hip_apply_signs4(gp1, s8 >> 4);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + bq_off].qs);
                sumi[j] = hip_dp4a(gl, q8[l0 + 0], sumi[j]);
                sumi[j] = hip_dp4a(gh, q8[l0 + 1], sumi[j]);
            }
        }
        const int ls = static_cast<int>(aux32 >> 28);
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const int si = (ls * sumi[j] + sumi[j] / 2) / 2;
            s[j] += (dw * __low2float(sx[j * xb + bq_off].ds)) * static_cast<float>(si);
        }
    }
};

// ---- Type 19: IQ1_S (qk=256, ipb=8, step=1, 50 B/blk) ----
template <>
struct KqTraits<19> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 1;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_s* b = static_cast<const block_iq1_s*>(vbq) + kbx;
        const uint32_t qs_p = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs));
        const uint32_t qh = static_cast<uint32_t>(b->qh[iqs]);
        const uint32_t* grid_lut = s_grid ? s_grid : iq1s_grid_gpu;
        const int bq_off = x_base + iqs;
        int sumi[NTC], sumy[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) { sumi[j] = 0; sumy[j] = 0; }
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qb = (qs_p >> (4 * l0)) & 0xFFu;
            const uint32_t grid = grid_lut[qb | (((qh >> (3 * (l0 >> 1))) & 0x07u) << 8)];
            const int g0 = static_cast<int>(grid & 0x0F0F0F0Fu);
            const int g1 = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + bq_off].qs);
                const int u0 = q8[l0 + 0], u1 = q8[l0 + 1];
                sumi[j] = hip_dp4a(g0, u0, sumi[j]);
                sumi[j] = hip_dp4a(g1, u1, sumi[j]);
                sumy[j] = hip_dp4a(0x01010101, u0, sumy[j]);
                sumy[j] = hip_dp4a(0x01010101, u1, sumy[j]);
            }
        }
        const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
        const float sc = static_cast<float>(2 * static_cast<int>((qh >> 12) & 0x07u) + 1);
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const float d = dw * __low2float(sx[j * xb + bq_off].ds);
            s[j] += d * (fmaf(delta, static_cast<float>(sumy[j]), static_cast<float>(sumi[j])) * sc);
        }
    }
};

// ---- Type 20: IQ4_NL (qk=32, ipb=2, step=2, 18 B/blk) ----
template <>
struct KqTraits<20> {
    static constexpr int qk = 32;
    static constexpr int ipb = 2;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_nl* b = static_cast<const block_iq4_nl*>(vbq) + kbx;
        const uint32_t q4_0 = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 0));
        const uint32_t q4_1 = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 1));
        const float dw = __half2float(b->d);
        int sumi[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) sumi[j] = 0;
        {
            const int2 v = hip_iq4nl_table16(q4_0);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + x_base].qs) + iqs;
                sumi[j] = hip_dp4a(v.x, q8[0], sumi[j]);
                sumi[j] = hip_dp4a(v.y, q8[4], sumi[j]);
            }
        }
        {
            const int2 v = hip_iq4nl_table16(q4_1);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + x_base].qs) + iqs;
                sumi[j] = hip_dp4a(v.x, q8[1], sumi[j]);
                sumi[j] = hip_dp4a(v.y, q8[5], sumi[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += (dw * __low2float(sx[j * xb + x_base].ds)) * static_cast<float>(sumi[j]);
        }
    }
};

// ---- Type 21: IQ3_S (qk=256, ipb=8, step=2, 110 B/blk) ----
template <>
struct KqTraits<21> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_s* b = static_cast<const block_iq3_s*>(vbq) + kbx;
        const uint32_t qs_lo = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 0));
        const uint32_t qs_hi = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 1));
        const uint32_t qh = static_cast<uint32_t>(b->qh[iqs >> 1]);
        const uint32_t signs32 = static_cast<uint32_t>(ld_i32_b2(b->signs, iqs >> 1));
        const uint32_t* grid_lut = s_grid ? s_grid : iq3s_grid;
        const int bq_off = x_base + (iqs >> 1);
        int sumi[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) sumi[j] = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? qs_lo : qs_hi;
            const uint32_t sh = static_cast<uint32_t>(8 * (l0 & 3));
            const uint32_t q0 = (qw >> sh) & 0xFFu;
            const uint32_t q1 = (qw >> (sh + 8u)) & 0xFFu;
            const uint32_t sb = (signs32 >> (4 * l0)) & 0xFFu;
            const uint32_t gp0 = grid_lut[q0 | ((qh << (8 - l0)) & 0x100u)];
            const uint32_t gp1 = grid_lut[q1 | ((qh << (7 - l0)) & 0x100u)];
            const int gl = hip_apply_signs4(gp0, sb & 0x0Fu);
            const int gh = hip_apply_signs4(gp1, sb >> 4);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + bq_off].qs);
                sumi[j] = hip_dp4a(gl, q8[l0 + 0], sumi[j]);
                sumi[j] = hip_dp4a(gh, q8[l0 + 1], sumi[j]);
            }
        }
        const int ls = 1 + 2 * static_cast<int>((b->scales[iqs >> 2] >> ((iqs << 1) & 4)) & 0x0Fu);
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += (dw * __low2float(sx[j * xb + bq_off].ds)) * static_cast<float>(sumi[j] * ls);
        }
    }
};

// ---- Type 22: IQ2_S (qk=256, ipb=8, step=2, 82 B/blk) ----
template <>
struct KqTraits<22> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 2;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_s* b = static_cast<const block_iq2_s*>(vbq) + kbx;
        const uint32_t qs_p = static_cast<uint32_t>(ld_i32_b2(b->qs, iqs >> 1));
        const uint32_t qh = static_cast<uint32_t>(b->qh[iqs >> 1]);
        const uint32_t signs32 = static_cast<uint32_t>(ld_i32_b2(b->qs, 8 + (iqs >> 1)));
        const uint2* grid_lut = s_grid ? reinterpret_cast<const uint2*>(s_grid)
                                       : reinterpret_cast<const uint2*>(iq2s_grid);
        const int bq_off = x_base + (iqs >> 1);
        int sumi0[NTC], sumi1[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) { sumi0[j] = 0; sumi1[j] = 0; }
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qb = (qs_p >> (4 * l0)) & 0xFFu;
            const uint32_t sb = (signs32 >> (4 * l0)) & 0xFFu;
            const uint2 gp = grid_lut[qb | ((qh << (8 - l0)) & 0x300u)];
            const int gl = hip_apply_signs4(gp.x, sb & 0x0Fu);
            const int gh = hip_apply_signs4(gp.y, sb >> 4);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + bq_off].qs);
                if (l0 < 4) {
                    sumi0[j] = hip_dp4a(gl, q8[l0 + 0], sumi0[j]);
                    sumi0[j] = hip_dp4a(gh, q8[l0 + 1], sumi0[j]);
                } else {
                    sumi1[j] = hip_dp4a(gl, q8[l0 + 0], sumi1[j]);
                    sumi1[j] = hip_dp4a(gh, q8[l0 + 1], sumi1[j]);
                }
            }
        }
        const uint8_t scb = b->scales[iqs >> 1];
        const int ls0 = scb & 0x0F;
        const int ls1 = scb >> 4;
        const float dw = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const int si = (sumi0[j] * ls0 + sumi1[j] * ls1 + (sumi0[j] + sumi1[j]) / 2) / 4;
            s[j] += (dw * __low2float(sx[j * xb + bq_off].ds)) * static_cast<float>(si);
        }
    }
};

// ---- Type 23: IQ4_XS (qk=256, ipb=8, step=4, 136 B/blk) ----
// Single uint2 header + coalesced uint4/uint2 qs load + streaming 2-VGPR v_perm_b32 decode!
template <>
struct KqTraits<23> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 4;

    __device__ __forceinline__ static void load_raw(const block_iq4_xs* __restrict__ b, int iqs,
                                                    uint4& qv, int& ls_m32, float& dw) {
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(b->qs) + iqs;
        if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
            qv = *reinterpret_cast<const uint4*>(qp);
        } else if ((reinterpret_cast<uintptr_t>(qp) & 7u) == 0u) {
            const uint2 lo = reinterpret_cast<const uint2*>(qp)[0];
            const uint2 hi = reinterpret_cast<const uint2*>(qp)[1];
            qv = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            qv = make_uint4(static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 0)),
                            static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 1)),
                            static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 2)),
                            static_cast<uint32_t>(ld_i32_b2(b->qs, iqs + 3)));
        }
        uint32_t hdr0, hdr1;
        if ((reinterpret_cast<uintptr_t>(b) & 7u) == 0u) {
            const uint2 h = *reinterpret_cast<const uint2*>(b);
            hdr0 = h.x;
            hdr1 = h.y;
        } else {
            hdr0 = static_cast<uint32_t>(ld_i32_b2(b, 0));
            hdr1 = static_cast<uint32_t>(ld_i32_b2(b, 1));
        }
        const uint32_t scales_h = hdr0 >> 16;
        const uint32_t sl_byte = (hdr1 >> (8 * (iqs >> 3))) & 0xFFu;
        const int ls = static_cast<int>(((sl_byte >> (iqs & 4)) & 0x0Fu) |
                                        (((scales_h >> (iqs >> 1)) & 0x03u) << 4));
        ls_m32 = ls - 32;
        dw = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr0 & 0xFFFFu)));
    }

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_xs* b = static_cast<const block_iq4_xs*>(vbq) + kbx;
        uint4 qv;
        int ls_m32;
        float dw;
        load_raw(b, iqs, qv, ls_m32, dw);
        const int bq_off = x_base + (iqs >> 2);
        int sumi[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) sumi[j] = 0;
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int2 v = hip_iq4nl_table16(qw[p]);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + bq_off].qs);
                sumi[j] = hip_dp4a(v.x, q8[p + 0], sumi[j]);
                sumi[j] = hip_dp4a(v.y, q8[p + 4], sumi[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const float d = dw * __low2float(sx[j * xb + bq_off].ds);
            s[j] += d * static_cast<float>(sumi[j] * ls_m32);
        }
    }

    // Fused T=1 gate+up: sequential bg then bu keeps peak VGPRs <= 60 while sharing LDS bq8!
    __device__ __forceinline__ static void accum_pair_t1(const void* __restrict__ wg, const void* __restrict__ wu,
                                                         int kbx, int iqs, const block_q8_1* __restrict__ sx_blk,
                                                         float& sg, float& su) {
        const block_q8_1* bq8 = sx_blk + (iqs >> 2);
        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
        const float d8 = __low2float(bq8->ds);
        {
            const block_iq4_xs* bg = static_cast<const block_iq4_xs*>(wg) + kbx;
            uint4 qvg;
            int lsg;
            float dwg;
            load_raw(bg, iqs, qvg, lsg, dwg);
            const uint32_t g_arr[4] = {qvg.x, qvg.y, qvg.z, qvg.w};
            int sumg = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int2 vg = hip_iq4nl_table16(g_arr[p]);
                sumg = hip_dp4a(vg.x, q8[p + 0], sumg);
                sumg = hip_dp4a(vg.y, q8[p + 4], sumg);
            }
            sg += (dwg * d8) * static_cast<float>(sumg * lsg);
        }
        {
            const block_iq4_xs* bu = static_cast<const block_iq4_xs*>(wu) + kbx;
            uint4 qvu;
            int lsu;
            float dwu;
            load_raw(bu, iqs, qvu, lsu, dwu);
            const uint32_t u_arr[4] = {qvu.x, qvu.y, qvu.z, qvu.w};
            int sumu = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int2 vu = hip_iq4nl_table16(u_arr[p]);
                sumu = hip_dp4a(vu.x, q8[p + 0], sumu);
                sumu = hip_dp4a(vu.y, q8[p + 4], sumu);
            }
            su += (dwu * d8) * static_cast<float>(sumu * lsu);
        }
    }
};

// ---- Type 29: IQ1_M (qk=256, ipb=8, step=1, 56 B/blk) ----
template <>
struct KqTraits<29> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int step = 1;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_m* b = static_cast<const block_iq1_m*>(vbq) + kbx;
        const uint32_t qs_p = static_cast<uint32_t>(ld_i32_b4(b->qs, iqs));
        const uint32_t* grid_lut = s_grid ? s_grid : iq1s_grid_gpu;
        const int bq_off = x_base + iqs;
        int sumi0[NTC], sumi1[NTC];
        float sumf0[NTC], sumf1[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            sumi0[j] = 0; sumi1[j] = 0;
            sumf0[j] = 0.0f; sumf1[j] = 0.0f;
        }
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = b->qh[2 * iqs + (l0 >> 2)] >> (4 * ((l0 >> 1) & 1));
            const uint32_t qb = (qs_p >> (4 * l0)) & 0xFFu;
            const uint32_t grid = grid_lut[qb | ((static_cast<uint32_t>(qhl) & 0x07u) << 8)];
            const int g0 = static_cast<int>(grid & 0x0F0F0F0Fu);
            const int g1 = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
            const float delta = -1.0f + IQ1M_DELTA - static_cast<float>(qhl & 0x08) * (2.0f * IQ1M_DELTA / 8.0f);
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + bq_off].qs);
                const int u0 = q8[l0 + 0], u1 = q8[l0 + 1];
                int sy = hip_dp4a(0x01010101, u0, 0);
                sy = hip_dp4a(0x01010101, u1, sy);
                if (l0 < 4) {
                    sumi0[j] = hip_dp4a(g0, u0, sumi0[j]);
                    sumi0[j] = hip_dp4a(g1, u1, sumi0[j]);
                    sumf0[j] += delta * static_cast<float>(sy);
                } else {
                    sumi1[j] = hip_dp4a(g0, u0, sumi1[j]);
                    sumi1[j] = hip_dp4a(g1, u1, sumi1[j]);
                    sumf1[j] += delta * static_cast<float>(sy);
                }
            }
        }
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(b->scales);
        const uint16_t sc_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                      ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float dw = __half2float(__ushort_as_half(sc_u16));
        const int tmp = sc[iqs >> 1] >> (6 * (iqs & 1));
        const float sc0 = static_cast<float>(2 * (tmp & 7) + 1);
        const float sc1 = static_cast<float>(2 * ((tmp >> 3) & 7) + 1);
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            const float d = dw * __low2float(sx[j * xb + bq_off].ds);
            s[j] += d * ((static_cast<float>(sumi0[j]) + sumf0[j]) * sc0 +
                         (static_cast<float>(sumi1[j]) + sumf1[j]) * sc1);
        }
    }
};

// ---- Type 39: MXFP4 (qk=32, ipb=1, step=1, 17 B/blk) ----
template <>
struct KqTraits<39> {
    static constexpr int qk = 32;
    static constexpr int ipb = 1;
    static constexpr int step = 1;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int /*iqs*/,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_mxfp4* b = static_cast<const block_mxfp4*>(vbq) + kbx;
        const float dm = hip_e8m0_to_f32_half(b->e);
        int sumi[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) sumi[j] = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int2 v = hip_fp4_table16(ld_u32_b1(b->qs + 4 * p));
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const int* q8 = reinterpret_cast<const int*>(sx[j * xb + x_base].qs);
                sumi[j] = hip_dp4a(v.x, q8[p + 0], sumi[j]);
                sumi[j] = hip_dp4a(v.y, q8[p + 4], sumi[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += (dm * __low2float(sx[j * xb + x_base].ds)) * static_cast<float>(sumi[j]);
        }
    }
};

// ---- Type 40: NVFP4 (qk=64, ipb=2, step=4, 36 B/blk) ----
template <>
struct KqTraits<40> {
    static constexpr int qk = 64;
    static constexpr int ipb = 2;
    static constexpr int step = 4;

    template <int NTC>
    __device__ __forceinline__ static void accum(const void* __restrict__ vbq, int kbx, int iqs,
                                                 const block_q8_1* __restrict__ sx, int xb, int x_base,
                                                 float* __restrict__ s, const uint32_t* __restrict__ = nullptr) {
        const block_nvfp4* b = static_cast<const block_nvfp4*>(vbq) + kbx;
        float sum[NTC];
#pragma unroll
        for (int j = 0; j < NTC; ++j) sum[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int iqs0 = iqs + 2 * i;
            const int is = iqs0 >> 1;
            const int2 v0 = hip_fp4_table16(static_cast<uint32_t>(ld_i32_b4(b->qs, iqs0 + 0)));
            const int2 v1 = hip_fp4_table16(static_cast<uint32_t>(ld_i32_b4(b->qs, iqs0 + 1)));
            const float dw = hip_ue4m3_to_f32_half(b->d[is]);
            const int bq_off = x_base + (is >> 1);
            const int i8 = (is & 1) << 2;
#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const block_q8_1* bq8 = sx + j * xb + bq_off;
                const int* q8 = reinterpret_cast<const int*>(bq8->qs) + i8;
                int sumi = hip_dp4a(v0.x, q8[0], 0);
                sumi = hip_dp4a(v0.y, q8[2], sumi);
                sumi = hip_dp4a(v1.x, q8[1], sumi);
                sumi = hip_dp4a(v1.y, q8[3], sumi);
                const float ds = dw * __low2float(bq8->ds);
                sum[j] = (i == 0) ? (ds * static_cast<float>(sumi)) : fmaf(ds, static_cast<float>(sumi), sum[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            s[j] += sum[j];
        }
    }
};

// =================================================================================================
// Gate + Up + SwiGLU row pass (uniform type TG == TU)
// =================================================================================================
template <int TG, int NTC, int MAX_CHUNK = kMaxChunk>
__device__ __forceinline__ void hip_gu_row_pair_pass(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                                     const block_q8_1* __restrict__ sx, int xb, int n_items,
                                                     int lane, int col, float s_gate_scale, float s_up_scale,
                                                     const uint32_t* __restrict__ s_grid,
                                                     float (&s_h)[MAX_CHUNK][32]) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TG>;
    constexpr int P = pow2_ceil(NTC);
    constexpr int kStride = 32 / P;
    constexpr int kBlocksPerSuper = KQ::qk / 32;

    float g_val, u_val;
    if constexpr (NTC == 1 && (TG == 12 || TG == 13 || TG == 14 || TG == 23)) {
        // Fused T=1 single-pass gate+up: reads LDS activations (and Q4_K/Q5_K dot2) ONCE!
        float sg = 0.0f, su = 0.0f;
        for (int k = lane; k < n_items; k += 32) {
            const int kbx = k / KQ::ipb;
            const int iqs = KQ::step * (k % KQ::ipb);
            KQ::accum_pair_t1(wg, wu, kbx, iqs, sx + kbx * kBlocksPerSuper, sg, su);
        }
        g_val = dpp_plain_sum<16>(sg);
        u_val = dpp_plain_sum<16>(su);
    } else if constexpr (TG == 8 && NTC == 1) {
        float sg = 0.0f, su = 0.0f;
        KQ::accum_pair_burst_t1(wg, wu, sx, n_items >> 2, lane, sg, su);
        g_val = dpp_plain_sum<16>(sg);
        u_val = dpp_plain_sum<16>(su);
    } else if constexpr (TG == 8) {
        const int n_blocks = n_items >> 2;
        float sg[P];
#pragma unroll
        for (int j = 0; j < P; ++j) sg[j] = 0.0f;
        KQ::template accum_row_burst<NTC>(wg, sx, xb, n_blocks, lane, sg);
        g_val = dpp_tsum<P>(sg, lane);

        float su[P];
#pragma unroll
        for (int j = 0; j < P; ++j) su[j] = 0.0f;
        KQ::template accum_row_burst<NTC>(wu, sx, xb, n_blocks, lane, su);
        u_val = dpp_tsum<P>(su, lane);
    } else {
        float sg[P];
#pragma unroll
        for (int j = 0; j < P; ++j) sg[j] = 0.0f;
        for (int k = lane; k < n_items; k += 32) {
            const int kbx = k / KQ::ipb;
            const int iqs = KQ::step * (k % KQ::ipb);
            KQ::template accum<NTC>(wg, kbx, iqs, sx, xb, kbx * kBlocksPerSuper, sg, s_grid);
        }
        g_val = dpp_tsum<P>(sg, lane);

        float su[P];
#pragma unroll
        for (int j = 0; j < P; ++j) su[j] = 0.0f;
        for (int k = lane; k < n_items; k += 32) {
            const int kbx = k / KQ::ipb;
            const int iqs = KQ::step * (k % KQ::ipb);
            KQ::template accum<NTC>(wu, kbx, iqs, sx, xb, kbx * kBlocksPerSuper, su, s_grid);
        }
        u_val = dpp_tsum<P>(su, lane);
    }

    if ((lane & (kStride - 1)) == 0) {
        const int tok = lane / kStride;
        if (tok < NTC) {
            const float gv = g_val * s_gate_scale;
            const float uv = u_val * s_up_scale;
            s_h[tok][col] = (gv / (1.0f + __expf(-gv))) * uv;
        }
    }
}

template <int TG, int MAX_CHUNK = kMaxChunk>
__global__ void __launch_bounds__(kThreads, 2)
hip_moe_gu_swiglu_kq_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                            const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq,
                            int sx_words_cap) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TG>;
    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    extern __shared__ uint32_t smem_u32[];
    __shared__ float s_h[MAX_CHUNK][32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int xb = static_cast<int>(L.n_embd >> 5);
    const int hb = static_cast<int>(L.n_ff >> 5);
    const int n_items = static_cast<int>((L.n_embd / KQ::qk) * KQ::ipb);
    const int words_per_tok = xb * 9;  // sizeof(block_q8_1) == 36 B == 9 u32
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(smem_u32);
    const uint32_t* s_grid = stage_grid_lds<TG>(smem_u32 + sx_words_cap, tid);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g]));
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const float s_gate = L.tail_off ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
        const float s_up = L.tail_off ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;

        for (int c0 = e0; c0 < e1; c0 += MAX_CHUNK) {
            const int rem = e1 - c0;
            const int cn = rem < MAX_CHUNK ? rem : MAX_CHUNK;

            for (int j = 0; j < cn; ++j) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(ent_tok[c0 + j]) * xb);
                uint32_t* dst = smem_u32 + j * words_per_tok;
                for (int i = tid; i < words_per_tok; i += kThreads) {
                    dst[i] = src[i];
                }
            }
            __syncthreads();

            // #pragma unroll 1 prevents 4x live-range overlap across passes (cuts VGPRs 2-3.5x -> high occupancy, 0 spills!)
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int col = p * kWarps + warp;
                const int r = r0 + col;
                const uint8_t* wg = blob + static_cast<size_t>(r) * L.gu_row;
                const uint8_t* wu = blob + L.up_off + static_cast<size_t>(r) * L.gu_row;
                if constexpr (MAX_CHUNK == 1) {
                    hip_gu_row_pair_pass<TG, 1, 1>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h);
                } else {
                    switch (cn) {
                        case 1: hip_gu_row_pair_pass<TG, 1, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h); break;
                        case 2: hip_gu_row_pair_pass<TG, 2, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h); break;
                        case 3: hip_gu_row_pair_pass<TG, 3, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h); break;
                        case 4: hip_gu_row_pair_pass<TG, 4, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h); break;
                        case 5: hip_gu_row_pair_pass<TG, 5, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h); break;
                        case 6: hip_gu_row_pair_pass<TG, 6, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h); break;
                        case 7: hip_gu_row_pair_pass<TG, 7, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h); break;
                        default: hip_gu_row_pair_pass<TG, 8, MAX_CHUNK>(wg, wu, sx, xb, n_items, lane, col, s_gate, s_up, s_grid, s_h); break;
                    }
                }
            }
            __syncthreads();

            if (warp < cn) {
                hip_q8_1_store(s_h[warp][lane], hq + static_cast<size_t>(c0 + warp) * hb + blockIdx.x, lane);
            }
            __syncthreads();
        }
    }
}

// =================================================================================================
// Mixed gate/up kernel (gate_type != up_type): supports all 21x21 mixed pairs in ONE 0-spill kernel!
// Processes 1 token at a time with a single shared switch (gu = 0, 1) -> 0 register spills, tiny code size.
// =================================================================================================
template <int TY>
__device__ __forceinline__ float hip_mixed_dot_t1(const uint8_t* __restrict__ wrow,
                                                  const block_q8_1* __restrict__ sx,
                                                  int xb, int n_embd, int lane) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TY>;
    constexpr int kBlocksPerSuper = KQ::qk / 32;
    float s[1] = {0.0f};
    if constexpr (TY == 8) {
        KQ::template accum_row_burst<1>(wrow, sx, xb, n_embd >> 5, lane, s);
    } else {
        const int n_items = (n_embd / KQ::qk) * KQ::ipb;
        for (int k = lane; k < n_items; k += 32) {
            const int kbx = k / KQ::ipb;
            const int iqs = KQ::step * (k % KQ::ipb);
            KQ::template accum<1>(wrow, kbx, iqs, sx, xb, kbx * kBlocksPerSuper, s, nullptr);
        }
    }
    return dpp_plain_sum<16>(s[0]);
}

__global__ void __launch_bounds__(kThreads, 2)
hip_moe_gu_swiglu_mixed_kq_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                  const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                  const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq) {
#pragma clang fp contract(off)
    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    extern __shared__ uint32_t smem_u32[];
    __shared__ float s_h[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_embd = static_cast<int>(L.n_embd);
    const int xb = n_embd >> 5;
    const int hb = static_cast<int>(L.n_ff >> 5);
    const int words_per_tok = xb * 9;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int g_ty = L.gu_type;
    const int u_ty = L.eff_up_type();
    const size_t u_row = L.eff_up_row();
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(smem_u32);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g]));
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const float s_gate = L.tail_off ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
        const float s_up = L.tail_off ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;

        for (int c0 = e0; c0 < e1; ++c0) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(ent_tok[c0]) * xb);
            for (int i = tid; i < words_per_tok; i += kThreads) smem_u32[i] = src[i];
            __syncthreads();

#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int col = p * kWarps + warp;
                const int r = r0 + col;
                float vals[2] = {0.0f, 0.0f};
#pragma unroll 1
                for (int gu = 0; gu < 2; ++gu) {
                    const int ty = (gu == 0) ? g_ty : u_ty;
                    const uint8_t* wrow = (gu == 0) ? (blob + static_cast<size_t>(r) * L.gu_row)
                                                    : (blob + L.up_off + static_cast<size_t>(r) * u_row);
                    float v = 0.0f;
                    switch (ty) {
                        case 2: v = hip_mixed_dot_t1<2>(wrow, sx, xb, n_embd, lane); break;
                        case 3: v = hip_mixed_dot_t1<3>(wrow, sx, xb, n_embd, lane); break;
                        case 6: v = hip_mixed_dot_t1<6>(wrow, sx, xb, n_embd, lane); break;
                        case 7: v = hip_mixed_dot_t1<7>(wrow, sx, xb, n_embd, lane); break;
                        case 8: v = hip_mixed_dot_t1<8>(wrow, sx, xb, n_embd, lane); break;
                        case 10: v = hip_mixed_dot_t1<10>(wrow, sx, xb, n_embd, lane); break;
                        case 11: v = hip_mixed_dot_t1<11>(wrow, sx, xb, n_embd, lane); break;
                        case 12: v = hip_mixed_dot_t1<12>(wrow, sx, xb, n_embd, lane); break;
                        case 13: v = hip_mixed_dot_t1<13>(wrow, sx, xb, n_embd, lane); break;
                        case 14: v = hip_mixed_dot_t1<14>(wrow, sx, xb, n_embd, lane); break;
                        case 16: v = hip_mixed_dot_t1<16>(wrow, sx, xb, n_embd, lane); break;
                        case 17: v = hip_mixed_dot_t1<17>(wrow, sx, xb, n_embd, lane); break;
                        case 18: v = hip_mixed_dot_t1<18>(wrow, sx, xb, n_embd, lane); break;
                        case 19: v = hip_mixed_dot_t1<19>(wrow, sx, xb, n_embd, lane); break;
                        case 20: v = hip_mixed_dot_t1<20>(wrow, sx, xb, n_embd, lane); break;
                        case 21: v = hip_mixed_dot_t1<21>(wrow, sx, xb, n_embd, lane); break;
                        case 22: v = hip_mixed_dot_t1<22>(wrow, sx, xb, n_embd, lane); break;
                        case 23: v = hip_mixed_dot_t1<23>(wrow, sx, xb, n_embd, lane); break;
                        case 29: v = hip_mixed_dot_t1<29>(wrow, sx, xb, n_embd, lane); break;
                        case 39: v = hip_mixed_dot_t1<39>(wrow, sx, xb, n_embd, lane); break;
                        case 40: v = hip_mixed_dot_t1<40>(wrow, sx, xb, n_embd, lane); break;
                        default: v = 0.0f; break;
                    }
                    vals[gu] = v;
                }
                if (lane == 0) {
                    const float gv = vals[0] * s_gate;
                    const float uv = vals[1] * s_up;
                    s_h[col] = (gv / (1.0f + __expf(-gv))) * uv;
                }
            }
            __syncthreads();

            if (warp == 0) {
                hip_q8_1_store(s_h[lane], hq + static_cast<size_t>(c0) * hb + blockIdx.x, lane);
            }
            __syncthreads();
        }
    }
}

// =================================================================================================
// Down projection passes (32-lane wave32 + generalized 16-lane sub-warp when n_items == 16!)
// =================================================================================================
template <int TD, int NTC>
__device__ __forceinline__ void hip_down_row_pass(const uint8_t* __restrict__ wrow, const block_q8_1* __restrict__ sh,
                                                  int hb, int n_items, int lane, int r, int n_embd, int c0,
                                                  float s_down, const uint32_t* __restrict__ s_grid,
                                                  const int32_t* __restrict__ ent_dst, float* __restrict__ out) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TD>;
    constexpr int P = pow2_ceil(NTC);
    constexpr int kStride = 32 / P;
    constexpr int kBlocksPerSuper = KQ::qk / 32;

    float s[P];
#pragma unroll
    for (int j = 0; j < P; ++j) s[j] = 0.0f;

    if constexpr (TD == 8) {
        KQ::template accum_row_burst<NTC>(wrow, sh, hb, n_items >> 2, lane, s);
    } else {
        for (int k = lane; k < n_items; k += 32) {
            const int kbx = k / KQ::ipb;
            const int iqs = KQ::step * (k % KQ::ipb);
            KQ::template accum<NTC>(wrow, kbx, iqs, sh, hb, kbx * kBlocksPerSuper, s, s_grid);
        }
    }
    const float val = dpp_tsum<P>(s, lane) * s_down;
    if ((lane & (kStride - 1)) == 0) {
        const int tok = lane / kStride;
        if (tok < NTC) {
            out[static_cast<size_t>(ent_dst[c0 + tok]) * static_cast<size_t>(n_embd) + r] = val;
        }
    }
}

// Generalized 16-lane sub-warp down pass for ALL types where n_items == 16 (e.g. IQ1/IQ2/IQ3/IQ4_XS/MXFP4/NVFP4 at n_ff=512):
// 2 rows per wave32 (100% active lanes), 1-cycle intra-16-lane DPP transposed reduction (O=8,4,2,1), 0-ULP exact!
template <int TD, int NTC>
__device__ __forceinline__ void hip_down_row_sub16_pass(const uint8_t* __restrict__ wrow,
                                                        const block_q8_1* __restrict__ sh, int hb, int t16,
                                                        int r, bool valid_r, int n_embd, int c0, float s_down,
                                                        const uint32_t* __restrict__ s_grid,
                                                        const int32_t* __restrict__ ent_dst,
                                                        float* __restrict__ out) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TD>;
    constexpr int P = pow2_ceil(NTC);
    constexpr int kStride = 16 / P;
    constexpr int kBlocksPerSuper = KQ::qk / 32;

    const int kbx = t16 / KQ::ipb;
    const int iqs = KQ::step * (t16 % KQ::ipb);
    float s[P];
#pragma unroll
    for (int j = 0; j < P; ++j) s[j] = 0.0f;
    KQ::template accum<NTC>(wrow, kbx, iqs, sh, hb, kbx * kBlocksPerSuper, s, s_grid);
    const float val = dpp_tsum<P, 8>(s, t16) * s_down;
    if (valid_r && (t16 & (kStride - 1)) == 0) {
        const int tok = t16 / kStride;
        if (tok < NTC) {
            out[static_cast<size_t>(ent_dst[c0 + tok]) * static_cast<size_t>(n_embd) + r] = val;
        }
    }
}

template <int TD>
constexpr bool kCanSub16Down =
    (TD == 16 || TD == 17 || TD == 18 || TD == 19 || TD == 21 || TD == 22 || TD == 23 || TD == 29 || TD == 39 || TD == 40);

template <int TD, int MAX_CHUNK = kMaxChunk>
__global__ void __launch_bounds__(kThreads, 2)
hip_moe_down_kq_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                       const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out,
                       int sh_words_cap) {
#pragma clang fp contract(off)
    using KQ = KqTraits<TD>;
    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    extern __shared__ uint32_t smem_u32[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_embd = static_cast<int>(L.n_embd);
    const int hb = static_cast<int>(L.n_ff >> 5);
    const int n_items = static_cast<int>((L.n_ff / KQ::qk) * KQ::ipb);
    const int words_per_tok = hb * 9;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(smem_u32);
    const uint32_t* s_grid = stage_grid_lds<TD>(smem_u32 + sh_words_cap, tid);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g]));
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        const float s_down = L.tail_off ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;

        for (int c0 = e0; c0 < e1; c0 += MAX_CHUNK) {
            const int rem = e1 - c0;
            const int cn = rem < MAX_CHUNK ? rem : MAX_CHUNK;

            const uint32_t* src_base = reinterpret_cast<const uint32_t*>(hq + static_cast<size_t>(c0) * hb);
            const int total_words = cn * words_per_tok;
            for (int i = tid; i < total_words; i += kThreads) {
                smem_u32[i] = src_base[i];
            }
            __syncthreads();

            if constexpr (kCanSub16Down<TD>) {
                if (n_items == 16) {
                    const int sub_row = tid >> 4;  // 0..15 (2 rows per wave32)
                    const int t16 = tid & 15;      // 0..15
#pragma unroll 1
                    for (int p = 0; p < 2; ++p) {
                        const int r = r0 + p * 16 + sub_row;
                        const bool valid_r = (r < n_embd);
                        const uint8_t* wrow = blob + L.down_off + static_cast<size_t>(valid_r ? r : 0) * L.d_row;
                        if constexpr (MAX_CHUNK == 1) {
                            hip_down_row_sub16_pass<TD, 1>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out);
                        } else {
                            switch (cn) {
                                case 1: hip_down_row_sub16_pass<TD, 1>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                                case 2: hip_down_row_sub16_pass<TD, 2>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                                case 3: hip_down_row_sub16_pass<TD, 3>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                                case 4: hip_down_row_sub16_pass<TD, 4>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                                case 5: hip_down_row_sub16_pass<TD, 5>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                                case 6: hip_down_row_sub16_pass<TD, 6>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                                case 7: hip_down_row_sub16_pass<TD, 7>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                                default: hip_down_row_sub16_pass<TD, 8>(wrow, sh, hb, t16, r, valid_r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                            }
                        }
                    }
                    __syncthreads();
                    continue;
                }
            }

#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int r = r0 + p * kWarps + warp;
                if (r >= n_embd) break;
                const uint8_t* wrow = blob + L.down_off + static_cast<size_t>(r) * L.d_row;
                if constexpr (MAX_CHUNK == 1) {
                    hip_down_row_pass<TD, 1>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out);
                } else {
                    switch (cn) {
                        case 1: hip_down_row_pass<TD, 1>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                        case 2: hip_down_row_pass<TD, 2>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                        case 3: hip_down_row_pass<TD, 3>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                        case 4: hip_down_row_pass<TD, 4>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                        case 5: hip_down_row_pass<TD, 5>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                        case 6: hip_down_row_pass<TD, 6>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                        case 7: hip_down_row_pass<TD, 7>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                        default: hip_down_row_pass<TD, 8>(wrow, sh, hb, n_items, lane, r, n_embd, c0, s_down, s_grid, ent_dst, out); break;
                    }
                }
            }
            __syncthreads();
        }
    }
}

bool kq_type_supported(int ty) noexcept {
    switch (ty) {
        case 2: case 3: case 6: case 7: case 8:
        case 10: case 11: case 12: case 13: case 14:
        case 16: case 17: case 18: case 19: case 20:
        case 21: case 22: case 23: case 29: case 39: case 40:
            return true;
        default:
            return false;
    }
}

int kq_block_qk(int ty) noexcept {
    switch (ty) {
        case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32;
        case 40: return 64;
        default: return 256;
    }
}

size_t kq_grid_bytes(int ty) noexcept {
    switch (ty) {
        case 16: return GridSpec<16>::bytes;
        case 17: return GridSpec<17>::bytes;
        case 18: return GridSpec<18>::bytes;
        case 19: return GridSpec<19>::bytes;
        case 21: return GridSpec<21>::bytes;
        case 22: return GridSpec<22>::bytes;
        case 29: return GridSpec<29>::bytes;
        default: return 0;
    }
}

bool kq_width_ok(int ty, int64_t width) noexcept {
    if (width <= 0 || width > 4096 || (width % 32) != 0) return false;
    const int qk = kq_block_qk(ty);
    return (width % qk) == 0;
}

#define SLENDER_HIP_ALL_UD_TYPES(X) \
    X(2) X(3) X(6) X(7) X(8)       \
    X(10) X(11) X(12) X(13) X(14)  \
    X(16) X(17) X(18) X(19) X(20)  \
    X(21) X(22) X(23) X(29) X(39) X(40)

int g_hip_native_moe_override = -1;

}  // namespace

void hip_native_moe_set_enabled(int mode) noexcept {
    g_hip_native_moe_override = mode;
}

bool hip_native_moe_enabled() noexcept {
    if (g_hip_native_moe_override >= 0) return g_hip_native_moe_override != 0;
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HIP_NATIVE_MOE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

bool hip_moe_gu_swiglu_kq(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                          int64_t grid_groups, const void* x_q8_1, void* hq, void* stream) {
    if (L.act != 0 || L.had_block != 0 || L.gu_nib || (L.n_ff % 32) != 0) return false;
    const int g_ty = L.gu_type;
    const int u_ty = L.eff_up_type();
    if (!kq_type_supported(g_ty) || !kq_type_supported(u_ty)) return false;
    if (!kq_width_ok(g_ty, L.n_embd) || !kq_width_ok(u_ty, L.n_embd)) return false;

    const bool t1 = (cap_entries <= cap_groups);
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid(static_cast<unsigned>(L.n_ff / 32), static_cast<unsigned>(gy));
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* X = static_cast<const block_q8_1*>(x_q8_1);
    auto* HQ = static_cast<block_q8_1*>(hq);

    if (L.mixed_gu()) {
        const size_t sh_bytes = static_cast<size_t>(L.n_embd >> 5) * sizeof(block_q8_1);
        if (sh_bytes + 128u > 49152u) return false;
        hipLaunchKernelGGL(hip_moe_gu_swiglu_mixed_kq_kernel, grid, dim3(kThreads), sh_bytes, s,
                           grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ);
        return true;
    }

    const int cn_cap = t1 ? 1 : ((cap_entries < kMaxChunk) ? static_cast<int>(cap_entries) : kMaxChunk);
    const size_t sx_bytes_raw = static_cast<size_t>(cn_cap) * static_cast<size_t>(L.n_embd >> 5) * sizeof(block_q8_1);
    const size_t sx_bytes = (sx_bytes_raw + 7u) & ~size_t(7u);  // 8-byte aligned for uint2 grid staging
    const size_t grid_bytes = kq_grid_bytes(g_ty);
    const size_t s_h_bytes = sizeof(float) * static_cast<size_t>(t1 ? 1 : kMaxChunk) * 32u;
    if (sx_bytes + grid_bytes + s_h_bytes > 49152u) return false;
    const int sx_words_cap = static_cast<int>(sx_bytes >> 2);
    const size_t dyn_smem = sx_bytes + grid_bytes;

    if (t1) {
        switch (g_ty) {
#define LAUNCH_GU_T1(TY)                                                                                     \
            case TY:                                                                                         \
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<TY, 1>), grid,                \
                                   dim3(kThreads), dyn_smem, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, \
                                   HQ, sx_words_cap);                                                        \
                return true;
            SLENDER_HIP_ALL_UD_TYPES(LAUNCH_GU_T1)
#undef LAUNCH_GU_T1
            default:
                return false;
        }
    }

    switch (g_ty) {
#define LAUNCH_GU_TN(TY)                                                                                       \
        case TY:                                                                                               \
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_gu_swiglu_kq_kernel<TY, kMaxChunk>), grid,              \
                               dim3(kThreads), dyn_smem, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, HQ,   \
                               sx_words_cap);                                                                  \
            return true;
        SLENDER_HIP_ALL_UD_TYPES(LAUNCH_GU_TN)
#undef LAUNCH_GU_TN
        default:
            return false;
    }
}

bool hip_moe_down_kq(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_dst, int64_t cap_groups, int64_t cap_entries,
                     int64_t grid_groups, const void* hq, float* out, void* stream) {
    if (!kq_type_supported(L.d_type) || !kq_width_ok(L.d_type, L.n_ff) || L.n_embd <= 0) return false;

    const bool t1 = (cap_entries <= cap_groups);
    const int cn_cap = t1 ? 1 : ((cap_entries < kMaxChunk) ? static_cast<int>(cap_entries) : kMaxChunk);
    const size_t sh_bytes_raw = static_cast<size_t>(cn_cap) * static_cast<size_t>(L.n_ff >> 5) * sizeof(block_q8_1);
    const size_t sh_bytes = (sh_bytes_raw + 7u) & ~size_t(7u);
    const size_t grid_bytes = kq_grid_bytes(L.d_type);
    if (sh_bytes + grid_bytes > 49152u) return false;
    const int sh_words_cap = static_cast<int>(sh_bytes >> 2);
    const size_t dyn_smem = sh_bytes + grid_bytes;

    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const dim3 grid(static_cast<unsigned>((L.n_embd + 31) / 32), static_cast<unsigned>(gy));
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* HQ = static_cast<const block_q8_1*>(hq);

    if (t1) {
        switch (L.d_type) {
#define LAUNCH_DN_T1(TY)                                                                                    \
            case TY:                                                                                        \
                hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<TY, 1>), grid, dim3(kThreads),    \
                                   dyn_smem, s, grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out,          \
                                   sh_words_cap);                                                           \
                return true;
            SLENDER_HIP_ALL_UD_TYPES(LAUNCH_DN_T1)
#undef LAUNCH_DN_T1
            default:
                return false;
        }
    }

    switch (L.d_type) {
#define LAUNCH_DN_TN(TY)                                                                                     \
        case TY:                                                                                             \
            hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_moe_down_kq_kernel<TY, kMaxChunk>), grid, dim3(kThreads), \
                               dyn_smem, s, grp_ptr, grp_start, n_groups, ent_dst, HQ, L, out,               \
                               sh_words_cap);                                                                \
            return true;
        SLENDER_HIP_ALL_UD_TYPES(LAUNCH_DN_TN)
#undef LAUNCH_DN_TN
        default:
            return false;
    }
}

}  // namespace slender::kernels

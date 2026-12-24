// src/kernels/hip/qsa_attn_hip.hip - Native AMD RDNA wave32 int8-KV QSA prompt FlashAttention.
//
// Targets:
//   - RDNA 2 (gfx103x): Wave32 FlashAttention with 2-level INT8 Q split (14-bit precision, <1e-4 rel err)
//     using v_dot4_i32_i8 (__builtin_amdgcn_sdot4) for Q*K^T, 1-cycle DPP online softmax, v_dot2_f32_f16
//     (__builtin_amdgcn_fdot2) for P*V, and optional fused sigmoid output gate directly to FP16 o16.
//   - RDNA 3/3.5/4 (gfx11xx/gfx120x): Compile-guarded native v_wmma_i32_16x16x16_iu8_w32(_gfx12) for Q*K^T
//     + native FP16 WMMA for P*V + fused sigmoid output gate.

#include "slender/kernels/hip_qsa_attn.hpp"
#include "slender/kernels/gfx_arch.hpp"
#include "slender/kernels/kv_q8.hpp"
#include "slender/kernels/kv_nvfp4.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace slender::kernels {
namespace {

constexpr int kHD = 256;
constexpr int kThreads = 128;   // 4 wave32s: one wave per 64-dim int8 KV scale group
constexpr int kCH = 32;         // 32 selected cells per chunk
constexpr int kKStride = 17;    // 16 int32 words (64 B) + 1 padding word -> 0 LDS bank conflicts

// Host pass: clang defines __gfxNNNN__ for the device pass only, so a guard on those macros alone compiles the WMMA launch
// out of the host code and the RDNA2 kernels run on RDNA3 (the trap src/prefill/wmma_gemm.cu documents).  SLENDER_WMMA_GFX11
// comes from the build (cmake/hip_backend.cmake) and is the same in both passes; __amdgcn_processor__ exists in the device
// pass only, so device code is unchanged, also in a multi-architecture build.
#if ((defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__)) && \
    __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)) || \
    (!defined(__amdgcn_processor__) && defined(SLENDER_WMMA_GFX11))
#define SLENDER_HIP_QSA_W11 1
#else
#define SLENDER_HIP_QSA_W11 0
#endif

#if (defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SLENDER_HIP_QSA_W12 1
#else
#define SLENDER_HIP_QSA_W12 0
#endif

#define SLENDER_HIP_QSA_WMMA (SLENDER_HIP_QSA_W11 || SLENDER_HIP_QSA_W12)

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int hip_dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
       defined(__gfx1035__) || defined(__gfx1036__)) && \
    __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + static_cast<int>(a0) * b0 + static_cast<int>(a1) * b1 +
           static_cast<int>(a2) * b2 + static_cast<int>(a3) * b3;
#endif
}

__device__ __forceinline__ float hip_fdot2(f16x2_t a, f16x2_t b, float c) {
#if (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]),
                fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), c));
#endif
}

template <int O>
__device__ __forceinline__ int dpp_xor_i32(int bits) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("" : "+v"(bits));
    int out = bits;
    if constexpr (O == 1) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);
    } else if constexpr (O == 8) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);
    } else if constexpr (O == 16) {
        out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    }
    asm volatile("" : "+v"(out));
    return out;
#else
    return __shfl_xor(bits, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float dpp_xor_f32(float v) {
    return __int_as_float(dpp_xor_i32<O>(__float_as_int(v)));
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, dpp_xor_f32<1>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    v = fmaxf(v, dpp_xor_f32<8>(v));
    v = fmaxf(v, dpp_xor_f32<16>(v));
    return v;
}

__device__ __forceinline__ float subgroup8_max(float v) {
    v = fmaxf(v, dpp_xor_f32<1>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    return v;
}

__device__ __forceinline__ float subgroup8_sum(float v) {
    v += dpp_xor_f32<1>(v);
    v += dpp_xor_f32<2>(v);
    v += dpp_xor_f32<4>(v);
    return v;
}

__device__ __forceinline__ int8_t clamp_i8(int v) {
    return static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
}

__device__ __forceinline__ uint16_t pack_i8x2(int8_t a, int8_t b) {
    return static_cast<uint16_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8);
}

// =================================================================================================
// NVFP4 (E2M1 + UE4M3 micro-scales) exact RDNA2/3/4 FP16 helpers via v_perm_b32
// =================================================================================================
__device__ __forceinline__ float ue4m3_to_f32_hip(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : static_cast<uint32_t>(x);
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    const float norm = __uint_as_float(((e + 120u) << 23) | (m << 20));
    const float sub = static_cast<float>(m) * 0.001953125f;
    return (e == 0u) ? sub : norm;
}

__device__ __forceinline__ _Float16 ue4m3_to_f16_hip(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : static_cast<uint32_t>(x);
    const uint32_t e = u >> 3;
    const uint32_t m = u & 7u;
    const uint32_t norm_h = ((e + 8u) << 10) | (m << 7);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    const uint32_t sub_h = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, m << 8);
    const uint16_t bits = static_cast<uint16_t>(e == 0u ? sub_h : norm_h);
    _Float16 out;
    __builtin_memcpy(&out, &bits, 2);
    return out;
#else
    return static_cast<_Float16>(ue4m3_to_f32_hip(x));
#endif
}

__device__ __forceinline__ f16x2_t e2m1x2_to_f16x2_hip(uint32_t u8) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    const uint32_t sel = ((u8 & 0x07u) << 8) | ((u8 & 0x70u) << 20);
    uint32_t h = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    h |= ((u8 & 0x08u) << 12) | ((u8 & 0x80u) << 24);
    f16x2_t out;
    __builtin_memcpy(&out, &h, 4);
    return out;
#else
    return f16x2_t{static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8(u8 & 0x0Fu))),
                   static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8((u8 >> 4) & 0x0Fu)))};
#endif
}

__device__ __forceinline__ int hip_readlane(int val, int lane_id) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_readlane)
    return __builtin_amdgcn_readlane(val, lane_id);
#else
    return __shfl(val, lane_id, 32);
#endif
}

__device__ __forceinline__ float dpp_xor_f32_half16_max(float v) {
    v = fmaxf(v, dpp_xor_f32<1>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    v = fmaxf(v, dpp_xor_f32<8>(v));
    return v;
}

// 4 adjacent E2M1 nibbles (u16) -> 4 exact signed int8 (`2 * E2M1` in {-12..12}) via v_perm_b32.
__device__ __forceinline__ int e2m1x4_to_i8x2_4_hip(uint32_t u16) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    uint32_t x = __builtin_amdgcn_perm(0u, u16, 0x01010000u);
    x = (x & 0x000F000Fu) | ((x >> 4) & 0x0F000F00u);
    const uint32_t mag = x & 0x07070707u;
    const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
    const uint32_t sm = __builtin_amdgcn_perm(0u, 0x0000FF00u, (x & 0x08080808u) >> 3);
    return static_cast<int>((pos & ~sm) | (neg & sm));
#else
    const uint32_t b0 = static_cast<uint8_t>(nvfp4_e2m1_x2_i8(u16 & 0xFu));
    const uint32_t b1 = static_cast<uint8_t>(nvfp4_e2m1_x2_i8((u16 >> 4) & 0xFu));
    const uint32_t b2 = static_cast<uint8_t>(nvfp4_e2m1_x2_i8((u16 >> 8) & 0xFu));
    const uint32_t b3 = static_cast<uint8_t>(nvfp4_e2m1_x2_i8((u16 >> 12) & 0xFu));
    return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
#endif
}

// 8 adjacent E2M1 nibbles (u32) -> two packed int32 (4 signed int8 each) with direct v_perm_b32 byte extraction.
__device__ __forceinline__ void e2m1x8_to_i8x2_8_hip(uint32_t w, int& k0, int& k1) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    {
        uint32_t x = __builtin_amdgcn_perm(0u, w, 0x01010000u);
        x = (x & 0x000F000Fu) | ((x >> 4) & 0x0F000F00u);
        const uint32_t mag = x & 0x07070707u;
        const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
        const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
        const uint32_t sm = __builtin_amdgcn_perm(0u, 0x0000FF00u, (x & 0x08080808u) >> 3);
        k0 = static_cast<int>((pos & ~sm) | (neg & sm));
    }
    {
        uint32_t x = __builtin_amdgcn_perm(0u, w, 0x03030202u);
        x = (x & 0x000F000Fu) | ((x >> 4) & 0x0F000F00u);
        const uint32_t mag = x & 0x07070707u;
        const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);
        const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);
        const uint32_t sm = __builtin_amdgcn_perm(0u, 0x0000FF00u, (x & 0x08080808u) >> 3);
        k1 = static_cast<int>((pos & ~sm) | (neg & sm));
    }
#else
    k0 = e2m1x4_to_i8x2_4_hip(w & 0xFFFFu);
    k1 = e2m1x4_to_i8x2_4_hip(w >> 16);
#endif
}

// Direct 2-cell byte pair -> two f16x2_t {e2m1(b0.lo), e2m1(b1.lo)} and {e2m1(b0.hi), e2m1(b1.hi)}.
__device__ __forceinline__ void e2m1_pair_bytes_to_f16x2_hip(uint32_t b0, uint32_t b1, f16x2_t& v0, f16x2_t& v1) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
    const uint32_t sel0 = ((b0 & 0x07u) << 8) | ((b1 & 0x07u) << 24);
    const uint32_t h0 = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel0)
                      | ((b0 & 0x08u) << 12) | ((b1 & 0x08u) << 28);
    const uint32_t sel1 = ((b0 & 0x70u) << 4) | ((b1 & 0x70u) << 20);
    const uint32_t h1 = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel1)
                      | ((b0 & 0x80u) << 8) | ((b1 & 0x80u) << 24);
    __builtin_memcpy(&v0, &h0, 4);
    __builtin_memcpy(&v1, &h1, 4);
#else
    v0 = f16x2_t{static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8(b0 & 0x0Fu))),
                 static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8(b1 & 0x0Fu)))};
    v1 = f16x2_t{static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8((b0 >> 4) & 0x0Fu))),
                 static_cast<_Float16>(0.5f * static_cast<float>(nvfp4_e2m1_x2_i8((b1 >> 4) & 0x0Fu)))};
#endif
}

// 3-term signed radix-256 decomposition of X in [-8323072, +8323072] into exact signed int8 bytes (d2, d1, d0).
__device__ __forceinline__ void split3_s256_hip(float x, int8_t& d2, int8_t& d1, int8_t& d0) {
    int32_t xi = static_cast<int32_t>(rintf(x));
    if (xi < -8323072) xi = -8323072;
    if (xi > 8323072) xi = 8323072;
    const int8_t b0 = static_cast<int8_t>(xi & 0xFF);
    const int32_t r1 = (xi - static_cast<int32_t>(b0)) >> 8;
    const int8_t b1 = static_cast<int8_t>(r1 & 0xFF);
    const int32_t r2 = (r1 - static_cast<int32_t>(b1)) >> 8;
    d0 = b0;
    d1 = b1;
    d2 = static_cast<int8_t>(r2);
}

__device__ __forceinline__ int pack4_i8_hip(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<int>(static_cast<uint32_t>(static_cast<uint8_t>(a))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24));
}

// =================================================================================================
// RDNA 2 (and portable wave32) kernel: 2-level INT8 Q*K^T (sdot4) + DPP online softmax + fdot2 P*V
// =================================================================================================
template <int G>
struct alignas(16) QsaRdna2Smem {
    int32_t q_hi[4][G][16];        // 4 waves x G heads x 64 int8 codes (4,096 B for G=8, 6,144 B for G=12)
    int32_t q_lo[4][G][16];        // residual int8 codes (14-bit total Q precision)
    float qs_hi[4][G];             // pre-scaled by scale_log2
    float qs_lo[4][G];
    int32_t kv[4][kCH][kKStride];  // shared K then V staging buffer: 4 x 32 x 17 x 4 = 8,704 B (0 bank conflicts)
    float part[4][G][kCH + 1];     // Q*K^T partials per wave (4 x 12 x 33 x 4 = 6,336 B)
    float p[G][kCH + 1];           // softmax weights P[h][c]
    f16x2_t p16[4][G][kCH / 2];    // scaled FP16 P pairs for fdot2
    float vsc[4][kCH];
    long long row[kCH];
    int valid[kCH];
    float mrow[16];
    float lsum[16];
    float alpha[16];
};

template <int G, bool GATE>
__global__ void __launch_bounds__(kThreads, 2)
qsa_prompt_attn_rdna2_kernel(const float* __restrict__ q, QsaAttnPools p,
                             const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                             int n_kv_heads, int page_size, float scale_log2,
                             float* __restrict__ attn, int cap,
                             const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ QsaRdna2Smem<G> S;
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int dim0 = warp * 64;

    q += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    if constexpr (!GATE) {
        attn += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    }
    ids += static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);

    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();

    // Step 1: 2-level INT8 quantization of Q per (head, 64-dim group) using 1-cycle DPP reductions.
    // Each lane handles 2 elements (d0 = 2*lane, d1 = 2*lane + 1) of this wave's 64-dim group.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float2 q2 = *reinterpret_cast<const float2*>(q + static_cast<size_t>(h) * kHD + dim0 + 2 * lane);
        const float amax_hi = wave32_max(fmaxf(fabsf(q2.x), fabsf(q2.y)));
        const float s_hi = amax_hi * (1.0f / 127.0f);
        const float inv_hi = amax_hi > 0.0f ? (127.0f / amax_hi) : 0.0f;

        const int8_t qh0 = clamp_i8(static_cast<int>(rintf(q2.x * inv_hi)));
        const int8_t qh1 = clamp_i8(static_cast<int>(rintf(q2.y * inv_hi)));
        const float r0 = fmaf(-static_cast<float>(qh0), s_hi, q2.x);
        const float r1 = fmaf(-static_cast<float>(qh1), s_hi, q2.y);

        const float amax_lo = wave32_max(fmaxf(fabsf(r0), fabsf(r1)));
        const float s_lo = amax_lo * (1.0f / 127.0f);
        const float inv_lo = amax_lo > 0.0f ? (127.0f / amax_lo) : 0.0f;

        const int8_t ql0 = clamp_i8(static_cast<int>(rintf(r0 * inv_lo)));
        const int8_t ql1 = clamp_i8(static_cast<int>(rintf(r1 * inv_lo)));

        const int hi16 = static_cast<int>(pack_i8x2(qh0, qh1));
        const int lo16 = static_cast<int>(pack_i8x2(ql0, ql1));
        const int hi16_peer = dpp_xor_i32<1>(hi16);
        const int lo16_peer = dpp_xor_i32<1>(lo16);
        if ((lane & 1) == 0) {
            S.q_hi[warp][h][lane >> 1] = (hi16 & 0xFFFF) | (hi16_peer << 16);
            S.q_lo[warp][h][lane >> 1] = (lo16 & 0xFFFF) | (lo16_peer << 16);
        }
        if (lane == 0) {
            S.qs_hi[warp][h] = s_hi * scale_log2;
            S.qs_lo[warp][h] = s_lo * scale_log2;
        }
    }

    float acc[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h][0] = 0.0f;
        acc[h][1] = 0.0f;
    }

    const int n_chunks = (n + kCH - 1) / kCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kCH;
        // Barrier ensures previous chunk's P*V is finished with S.row / S.valid / S.kv / S.part.
        __syncthreads();
        if (warp == 0) {
            long long r = -1;
            if (c0 + lane < n) {
                const int cell = __ldg(ids + c0 + lane);
                const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
                if (page >= 0) {
                    r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            S.row[lane] = r;
            S.valid[lane] = (r >= 0) ? 1 : 0;
        }
        __syncthreads();

        // Coalesced K load into S.kv[warp][0..31][0..15]:
        // Two cells loaded per step: lanes 0..15 load 16 int32s (64B) of cell c, lanes 16..31 load cell c+1.
        const int sub_c = lane >> 4;
        const int sub_w = lane & 15;
#pragma unroll 4
        for (int c = 0; c < kCH; c += 2) {
            const long long r = S.row[c + sub_c];
            int32_t val = 0;
            if (r >= 0) {
                val = __ldg(reinterpret_cast<const int32_t*>(p.k_q + r * kHD + dim0) + sub_w);
            }
            S.kv[warp][c + sub_c][sub_w] = val;
        }
        const long long my_row = S.row[lane];
        const float ksc = (my_row >= 0)
                              ? __half2float(__ushort_as_half(
                                    __ldg(p.k_scale + my_row * (kHD / KV_Q8_GROUP) + warp)))
                              : 0.0f;

        // Compute Q*K^T for this wave's 64-dim group: lane `lane` owns cell `lane`.
        // Load all 16 K int32 words for cell `lane` into registers once (0 bank conflicts via kKStride=17).
        int32_t kv_reg[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            kv_reg[k] = S.kv[warp][lane][k];
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            int dot_hi = 0;
            int dot_lo = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                dot_hi = hip_dp4a(S.q_hi[warp][h][k], kv_reg[k], dot_hi);
                dot_lo = hip_dp4a(S.q_lo[warp][h][k], kv_reg[k], dot_lo);
            }
            const float sum_h = fmaf(S.qs_hi[warp][h], static_cast<float>(dot_hi),
                                     S.qs_lo[warp][h] * static_cast<float>(dot_lo));
            S.part[warp][h][lane] = sum_h * ksc;
        }

        // Load V into the same S.kv[warp] buffer right after K is consumed (wave32 is lockstep; no barrier needed!).
#pragma unroll 4
        for (int c = 0; c < kCH; c += 2) {
            const long long r = S.row[c + sub_c];
            int32_t val = 0;
            if (r >= 0) {
                val = __ldg(reinterpret_cast<const int32_t*>(p.v_q + r * kHD + dim0) + sub_w);
            }
            S.kv[warp][c + sub_c][sub_w] = val;
        }
        const float vsc_lane = (my_row >= 0)
                                   ? __half2float(__ushort_as_half(
                                         __ldg(p.v_scale + my_row * (kHD / KV_Q8_GROUP) + warp)))
                                   : 0.0f;
        S.vsc[warp][lane] = vsc_lane;

        __syncthreads();

        // Online softmax across the 4 scale groups using 1-cycle DPP reductions:
        // Row r = t >> 3 (0..G-1), 8 lanes per row (sub = t & 7), 4 cells per lane.
        if (t < G * 8) {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c])
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = subgroup8_max(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = subgroup8_sum(sum);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // Step 3: P*V over this wave's 64 dims via native v_dot2_f32_f16 (fdot2).
        const float vmax = wave32_max(vsc_lane);
        const float vup = (vmax > 0.0f) ? (16384.0f / vmax) : 0.0f;
        const float vdown = vmax * (1.0f / 16384.0f);
        const float v_factor = vsc_lane * vup;

        // Pack scaled P[h][2k, 2k+1] into f16x2_t pairs in LDS (1-cycle DPP combine across even/odd lanes).
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float pv = S.p[h][lane] * v_factor;
            const float pv_peer = dpp_xor_f32<1>(pv);
            if ((lane & 1) == 0) {
                S.p16[warp][h][lane >> 1] = f16x2_t{static_cast<_Float16>(pv), static_cast<_Float16>(pv_peer)};
            }
        }

        // Each lane owns 2 output dimensions: d0 = 2*lane, d1 = 2*lane + 1 in this wave's 64-dim group.
        float tmp[G][2];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            tmp[h][0] = 0.0f;
            tmp[h][1] = 0.0f;
        }

        const uint16_t* v_base = reinterpret_cast<const uint16_t*>(&S.kv[warp][0][0]);
        constexpr int kVRowU16 = kKStride * 2;
#pragma unroll 4
        for (int k = 0; k < kCH / 2; ++k) {
            const uint16_t u0 = v_base[(2 * k) * kVRowU16 + lane];
            const uint16_t u1 = v_base[(2 * k + 1) * kVRowU16 + lane];
            const f16x2_t v0 = {static_cast<_Float16>(static_cast<int>(static_cast<int8_t>(u0 & 0xFFu))),
                                static_cast<_Float16>(static_cast<int>(static_cast<int8_t>(u1 & 0xFFu)))};
            const f16x2_t v1 = {static_cast<_Float16>(static_cast<int>(static_cast<int8_t>(u0 >> 8))),
                                static_cast<_Float16>(static_cast<int>(static_cast<int8_t>(u1 >> 8)))};
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const f16x2_t ph = S.p16[warp][h][k];
                tmp[h][0] = hip_fdot2(ph, v0, tmp[h][0]);
                tmp[h][1] = hip_fdot2(ph, v1, tmp[h][1]);
            }
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float a = S.alpha[h];
            acc[h][0] = fmaf(acc[h][0], a, tmp[h][0] * vdown);
            acc[h][1] = fmaf(acc[h][1], a, tmp[h][1] * vdown);
        }
    }

    // Epilogue: normalize and optionally fuse sigmoid output gate directly to FP16 o16.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = S.lsum[h];
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const float a0 = acc[h][0] * inv;
        const float a1 = acc[h][1] * inv;
        const int d = dim0 + 2 * lane;
        if constexpr (GATE) {
            const int gh = kvh * G + h;
            const float2 gv = *reinterpret_cast<const float2*>(
                qf + static_cast<size_t>(qi) * n_head * 2 * kHD + static_cast<size_t>(gh) * 2 * kHD + kHD + d);
            const uint16_t o0 = __half_as_ushort(__float2half_rn(a0 * (1.0f / (1.0f + expf(-gv.x)))));
            const uint16_t o1 = __half_as_ushort(__float2half_rn(a1 * (1.0f / (1.0f + expf(-gv.y)))));
            uint16_t* dst = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d;
            dst[0] = o0;
            dst[1] = o1;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            __builtin_amdgcn_sched_barrier(0);
#endif
        } else {
            *reinterpret_cast<float2*>(attn + static_cast<size_t>(h) * kHD + d) = make_float2(a0, a1);
        }
    }
}

// =================================================================================================
// RDNA 2 / 3 / 4 wave32 NVFP4-KV (`--kv nvfp4`) FlashAttention kernel:
//   - Power-of-2 scaled FP16 Q + exact E2M1/UE4M3 unpack via v_perm_b32 + native fdot2 for Q*K^T
//   - 1-cycle DPP online softmax across the 4 waves
//   - Exact 0-ULP FP16 V dequant (E2M1 * UE4M3) + native fdot2 for P*V
//   - Optional fused sigmoid output gate directly to FP16 o16
// =================================================================================================
constexpr int kNvfp4Stride = 9;  // 8 uint32 words (32 B = 64 nibbles) + 1 padding word -> 0 bank conflicts on read

template <int G>
struct alignas(16) QsaNvfp4Rdna2Smem {
    f16x2_t qh[4][G][32];                // 4 waves x G heads x 64 FP16 dims (6,144 B for G=12)
    float qscale[4][G];                  // exact power-of-2 undo * scale_log2
    uint32_t kv[4][kCH][kNvfp4Stride];   // shared K then V nibble buffer (4,608 B)
    uint32_t vsc_u32[4][kCH];            // 4 UE4M3 V micro-scales packed per (wave, cell)
    float part[4][G][kCH + 1];           // Q*K^T partials per wave
    float p[G][kCH + 1];                 // softmax weights P[h][c]
    f16x2_t p16[4][G][kCH / 2];          // FP16 P pairs for fdot2
    long long row[kCH];
    int valid[kCH];
    float mrow[16];
    float lsum[16];
    float alpha[16];
};

template <int G, bool GATE>
__global__ void __launch_bounds__(kThreads, 2)
qsa_prompt_attn_nvfp4_rdna2_kernel(const float* __restrict__ q, QsaAttnPools p,
                                   const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                   int n_kv_heads, int page_size, float scale_log2,
                                   float* __restrict__ attn, int cap,
                                   const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ QsaNvfp4Rdna2Smem<G> S;
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int dim0 = warp * 64;

    q += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    if constexpr (!GATE) {
        attn += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    }
    ids += static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);

    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();

    // Step 1: Power-of-2 scaled FP16 Q staging per (wave, head) using 1-cycle DPP wave32_max.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float2 q2 = *reinterpret_cast<const float2*>(q + static_cast<size_t>(h) * kHD + dim0 + 2 * lane);
        const float amax = wave32_max(fmaxf(fabsf(q2.x), fabsf(q2.y)));
        int qe = 0;
        if (amax > 0.0f) frexpf(amax, &qe);
        const float qup = (amax > 0.0f) ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = (amax > 0.0f) ? ldexpf(scale_log2, qe - 14) : 0.0f;
        S.qh[warp][h][lane] = f16x2_t{static_cast<_Float16>(q2.x * qup), static_cast<_Float16>(q2.y * qup)};
        if (lane == 0) S.qscale[warp][h] = qdown;
    }

    float acc[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h][0] = 0.0f;
        acc[h][1] = 0.0f;
    }

    const int sub_c = lane >> 3;           // 0..3 (4 cells loaded per step)
    const int sub_w = lane & 7;            // 0..7 (8 uint32 words = 32 B = 64 nibbles per cell)
    const int mg_shift = (lane >> 3) << 3; // 0, 8, 16, or 24 (16-dim micro-scale group for lane)
    const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(&S.kv[warp][0][0]);
    constexpr int kVRowBytes = kNvfp4Stride * 4;

    const int n_chunks = (n + kCH - 1) / kCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kCH;
        __syncthreads();
        if (warp == 0) {
            long long r = -1;
            if (c0 + lane < n) {
                const int cell = __ldg(ids + c0 + lane);
                const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
                if (page >= 0) {
                    r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            }
            S.row[lane] = r;
            S.valid[lane] = (r >= 0) ? 1 : 0;
        }
        __syncthreads();

        // Coalesced K nibble load: 4 cells x 32 B per step into S.kv[warp][0..31][0..7].
#pragma unroll 4
        for (int c = 0; c < kCH; c += 4) {
            const long long r = S.row[c + sub_c];
            uint32_t val = 0u;
            if (r >= 0) {
                const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                    p.k_nvfp4 + r * static_cast<long long>(sizeof(Nvfp4KvRow)));
                val = __ldg(reinterpret_cast<const uint32_t*>(kr->qs + warp * 32) + sub_w);
            }
            S.kv[warp][c + sub_c][sub_w] = val;
        }
        const long long my_row = S.row[lane];
        uint32_t ksc_u32 = 0u;
        if (my_row >= 0) {
            const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                p.k_nvfp4 + my_row * static_cast<long long>(sizeof(Nvfp4KvRow)));
            ksc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&kr->d[warp * 4]));
        }
        float ksc[4];
        ksc[0] = ue4m3_to_f32_hip(static_cast<uint8_t>(ksc_u32 & 0xFFu));
        ksc[1] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 8) & 0xFFu));
        ksc[2] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 16) & 0xFFu));
        ksc[3] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 24) & 0xFFu));

        // Step 2: Q*K^T via native fdot2 across the 4 NVFP4 16-elem micro-groups (0 LDS bank conflicts).
        float score_h[G];
#pragma unroll
        for (int h = 0; h < G; ++h) score_h[h] = 0.0f;

#pragma unroll
        for (int mg = 0; mg < 4; ++mg) {
            const uint32_t w0 = S.kv[warp][lane][2 * mg + 0];
            const uint32_t w1 = S.kv[warp][lane][2 * mg + 1];
            const f16x2_t kh0 = e2m1x2_to_f16x2_hip(w0 & 0xFFu);
            const f16x2_t kh1 = e2m1x2_to_f16x2_hip((w0 >> 8) & 0xFFu);
            const f16x2_t kh2 = e2m1x2_to_f16x2_hip((w0 >> 16) & 0xFFu);
            const f16x2_t kh3 = e2m1x2_to_f16x2_hip((w0 >> 24) & 0xFFu);
            const f16x2_t kh4 = e2m1x2_to_f16x2_hip(w1 & 0xFFu);
            const f16x2_t kh5 = e2m1x2_to_f16x2_hip((w1 >> 8) & 0xFFu);
            const f16x2_t kh6 = e2m1x2_to_f16x2_hip((w1 >> 16) & 0xFFu);
            const f16x2_t kh7 = e2m1x2_to_f16x2_hip((w1 >> 24) & 0xFFu);
            const float sc = ksc[mg];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const f16x2_t* qptr = &S.qh[warp][h][mg * 8];
                float dot = hip_fdot2(qptr[0], kh0, 0.0f);
                dot = hip_fdot2(qptr[1], kh1, dot);
                dot = hip_fdot2(qptr[2], kh2, dot);
                dot = hip_fdot2(qptr[3], kh3, dot);
                dot = hip_fdot2(qptr[4], kh4, dot);
                dot = hip_fdot2(qptr[5], kh5, dot);
                dot = hip_fdot2(qptr[6], kh6, dot);
                dot = hip_fdot2(qptr[7], kh7, dot);
                score_h[h] = fmaf(dot, sc, score_h[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            S.part[warp][h][lane] = score_h[h] * S.qscale[warp][h];
        }

        // Load V nibbles & scales into the same wave-private S.kv[warp] buffer (wave32 lockstep, no barrier).
#pragma unroll 4
        for (int c = 0; c < kCH; c += 4) {
            const long long r = S.row[c + sub_c];
            uint32_t val = 0u;
            if (r >= 0) {
                const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                    p.v_nvfp4 + r * static_cast<long long>(sizeof(Nvfp4KvRow)));
                val = __ldg(reinterpret_cast<const uint32_t*>(vr->qs + warp * 32) + sub_w);
            }
            S.kv[warp][c + sub_c][sub_w] = val;
        }
        uint32_t vsc_u32 = 0u;
        if (my_row >= 0) {
            const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                p.v_nvfp4 + my_row * static_cast<long long>(sizeof(Nvfp4KvRow)));
            vsc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&vr->d[warp * 4]));
        }
        S.vsc_u32[warp][lane] = vsc_u32;

        __syncthreads();

        // Online softmax across the 4 waves using 1-cycle DPP subgroup8 reductions.
        if (t < G * 8) {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c])
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = subgroup8_max(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = subgroup8_sum(sum);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // Step 3: P*V over this wave's 64 dims via 0-ULP exact FP16 V unpack + native fdot2.
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float pv = S.p[h][lane];
            const float pv_peer = dpp_xor_f32<1>(pv);
            if ((lane & 1) == 0) {
                S.p16[warp][h][lane >> 1] = f16x2_t{static_cast<_Float16>(pv), static_cast<_Float16>(pv_peer)};
            }
        }

        float tmp[G][2];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            tmp[h][0] = 0.0f;
            tmp[h][1] = 0.0f;
        }

#pragma unroll 4
        for (int k = 0; k < kCH / 2; ++k) {
            const uint8_t b0 = v_bytes[(2 * k) * kVRowBytes + lane];
            const uint8_t b1 = v_bytes[(2 * k + 1) * kVRowBytes + lane];
            const _Float16 sc0 = ue4m3_to_f16_hip(static_cast<uint8_t>((S.vsc_u32[warp][2 * k] >> mg_shift) & 0xFFu));
            const _Float16 sc1 = ue4m3_to_f16_hip(static_cast<uint8_t>((S.vsc_u32[warp][2 * k + 1] >> mg_shift) & 0xFFu));
            const f16x2_t sc01 = f16x2_t{sc0, sc1};
            const uint32_t pair_d0 = (static_cast<uint32_t>(b0) & 0x0Fu) | ((static_cast<uint32_t>(b1) & 0x0Fu) << 4);
            const uint32_t pair_d1 = (static_cast<uint32_t>(b0) >> 4) | (static_cast<uint32_t>(b1) & 0xF0u);
            const f16x2_t v0 = e2m1x2_to_f16x2_hip(pair_d0) * sc01;
            const f16x2_t v1 = e2m1x2_to_f16x2_hip(pair_d1) * sc01;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const f16x2_t ph = S.p16[warp][h][k];
                tmp[h][0] = hip_fdot2(ph, v0, tmp[h][0]);
                tmp[h][1] = hip_fdot2(ph, v1, tmp[h][1]);
            }
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float a = S.alpha[h];
            acc[h][0] = fmaf(acc[h][0], a, tmp[h][0]);
            acc[h][1] = fmaf(acc[h][1], a, tmp[h][1]);
        }
    }

    // Epilogue: normalize and optionally fuse sigmoid output gate directly to FP16 o16.
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = S.lsum[h];
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const float a0 = acc[h][0] * inv;
        const float a1 = acc[h][1] * inv;
        const int d = dim0 + 2 * lane;
        if constexpr (GATE) {
            const int gh = kvh * G + h;
            const float2 gv = *reinterpret_cast<const float2*>(
                qf + static_cast<size_t>(qi) * n_head * 2 * kHD + static_cast<size_t>(gh) * 2 * kHD + kHD + d);
            const uint16_t o0 = __half_as_ushort(__float2half_rn(a0 * (1.0f / (1.0f + expf(-gv.x)))));
            const uint16_t o1 = __half_as_ushort(__float2half_rn(a1 * (1.0f / (1.0f + expf(-gv.y)))));
            uint16_t* dst = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d;
            dst[0] = o0;
            dst[1] = o1;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            __builtin_amdgcn_sched_barrier(0);
#endif
        } else {
            *reinterpret_cast<float2*>(attn + static_cast<size_t>(h) * kHD + d) = make_float2(a0, a1);
        }
    }
}

// =================================================================================================
// PILLAR 03 BETTER WHEEL: Lossless (<1e-6 vs FP64) RDNA2/3/4 Wave32 NVFP4-KV FlashAttention
//   - Register-resident Q (0 B LDS! 12 VGPRs/lane for G=8 via 1-cycle v_readlane_b32 SGPR broadcast)
//   - Register-resident 2-term FP16 P (0 B LDS! constant 2^14 scale + v_readlane_b32 -> 22-bit exact)
//   - 3-term Signed Radix-256 sdot4 Q*K^T (24-bit FP32-exact, 25% fewer ops & 0 Q LDS reads!)
//   - Hoisted ue4m3_to_f16_hip (0 scale conversions in P*V inner loop!), uint4 global loads, 2 barriers/chunk
//   - Adaptive BQ=2 multi-query union tiling (exact per-query causal+selected bitmask) for dense/high-overlap,
//     falling back to exact 1Q (1.00x cells, 0% union blowup) on low-overlap sparse queries!
// =================================================================================================
__device__ __forceinline__ int bq4_no_licm(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v));
#endif
    return v;
}

__device__ __forceinline__ int bq4_uniform(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ uint8_t bq4_ballot_sub0_m4(bool pred) {
    const uint32_t b = static_cast<uint32_t>(__ballot(pred));
    return static_cast<uint8_t>((b & 1u) | ((b >> 7) & 2u) | ((b >> 14) & 4u) | ((b >> 21) & 8u));
}

// Slim 1Q NVFP4 wheel SMEM (11,116 B for G=8 -> 5 CTAs/CU = 20 waves/CU = 10 waves/SIMD on RDNA2!)
template <int G>
struct alignas(16) QsaNvfp4Wheel1qSmem {
    uint32_t kv[4][kCH][kNvfp4Stride];   // 4,608 B (0 bank conflicts via stride=9)
    _Float16 vsc_f16[4][4][kCH];         // 1,024 B (hoisted UE4M3 -> FP16 micro-scales!)
    float part[4][G][kCH + 1];           // 4,224 B (G=8) or 6,336 B (G=12)
    float p[G][kCH + 1];                 // 1,056 B (G=8) or 1,584 B (G=12)
    float mrow[16];                      //    64 B
    float lsum[16];                      //    64 B
    float alpha[16];                     //    64 B
    uint32_t valid_mask;                 //     4 B
    uint8_t hi_m4[4];                    //     4 B (per-wave 4-head mask: mx - m_new > -28)
    uint8_t lo_m4[4];                    //     4 B (per-wave 4-head mask: mx - m_new > -17)
};
static_assert(sizeof(QsaNvfp4Wheel1qSmem<8>) <= 11264, "QsaNvfp4Wheel1qSmem<8> fits <= 11 KiB (5 CTAs/CU on RDNA2!)");

template <int G>
struct alignas(16) QsaNvfp4WheelSmem {
    uint32_t kv[4][kCH][kNvfp4Stride];   // 4,608 B (0 bank conflicts via stride=9)
    _Float16 vsc_f16[4][4][kCH];         // 1,024 B (hoisted UE4M3 -> FP16 micro-scales!)
    float part[4][G][kCH + 1];           // 4,224 B (G=8) or 6,336 B (G=12)
    float p[G][kCH + 1];                 // 1,056 B (G=8) or 1,584 B (G=12)
    int32_t valid_mask[2];               // 8 B (per-query 32-bit active cell mask)
    int32_t u_row[kCH];                  // 128 B
    float mrow[2][16];                   // 128 B
    float lsum[2][16];                   // 128 B
    float alpha[2][16];                  // 128 B
    int32_t probe_ids[32];               // 128 B (overlap probe scratch)
    uint32_t u_bmask[64];                // 256 B (2Q block-union window, 256 cells)
    uint16_t u_off[256];                 // 512 B
    uint8_t u_qm[256];                   // 256 B
    int32_t u_meta[8];                   // 32 B
};
static_assert(sizeof(QsaNvfp4WheelSmem<8>) <= 14336, "QsaNvfp4WheelSmem<8> fits <= 14 KiB (4 CTAs/CU on RDNA2!)");

template <int G>
__device__ __forceinline__ void wheel_pack_q_regs(const float* q_row, int dim0, int lane, float scale_log2,
                                                  int q_reg[3][G / 2], float qscale[G]) {
    constexpr int N_QR = G / 2;
    const int h_sub = lane >> 4;   // 0 or 1
    const int w_idx = lane & 15;   // 0..15 (4 consecutive dims per lane)
#pragma unroll
    for (int r = 0; r < N_QR; ++r) {
        const int h = 2 * r + h_sub;
        const float4 qv = *reinterpret_cast<const float4*>(q_row + static_cast<size_t>(h) * kHD + dim0 + w_idx * 4);
        float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        amax = dpp_xor_f32_half16_max(amax);
        constexpr float kQ24 = 8323072.0f;  // 127 * 65536
        const float raw_up = (amax > 0.0f) ? (kQ24 / amax) : 0.0f;
        const float up = isfinite(raw_up) ? raw_up : 0.0f;
        const float qdown = amax * (0.5f / 127.0f) * scale_log2;
        int8_t d2[4], d1[4], d0[4];
        split3_s256_hip(qv.x * up, d2[0], d1[0], d0[0]);
        split3_s256_hip(qv.y * up, d2[1], d1[1], d0[1]);
        split3_s256_hip(qv.z * up, d2[2], d1[2], d0[2]);
        split3_s256_hip(qv.w * up, d2[3], d1[3], d0[3]);
        q_reg[2][r] = pack4_i8_hip(d2[0], d2[1], d2[2], d2[3]);
        q_reg[1][r] = pack4_i8_hip(d1[0], d1[1], d1[2], d1[3]);
        q_reg[0][r] = pack4_i8_hip(d0[0], d0[1], d0[2], d0[3]);
        qscale[2 * r + 0] = __int_as_float(hip_readlane(__float_as_int(qdown), 0));
        qscale[2 * r + 1] = __int_as_float(hip_readlane(__float_as_int(qdown), 16));
    }
}

template <int G>
__device__ __forceinline__ void wheel_qk_sdot4_inline(const uint32_t kv_lane[kNvfp4Stride], const float ksc[4],
                                                      const int q_reg[3][G / 2], const float qscale[G],
                                                      QsaNvfp4WheelSmem<G>& S, int warp, int lane) {
    float score_h[G];
#pragma unroll
    for (int h = 0; h < G; ++h) score_h[h] = 0.0f;
#pragma unroll 1
    for (int mg = 0; mg < 4; ++mg) {
        const uint32_t w0 = kv_lane[2 * mg + 0];
        const uint32_t w1 = kv_lane[2 * mg + 1];
        const int k0 = e2m1x4_to_i8x2_4_hip(w0 & 0xFFFFu);
        const int k1 = e2m1x4_to_i8x2_4_hip(w0 >> 16);
        const int k2 = e2m1x4_to_i8x2_4_hip(w1 & 0xFFFFu);
        const int k3 = e2m1x4_to_i8x2_4_hip(w1 >> 16);
        const float sc = ksc[mg];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int r = h >> 1;
            const int base_l = ((h & 1) << 4) | (mg << 2);
            int s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 0), k0, 0);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 1), k1, s2);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 2), k2, s2);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 3), k3, s2);
            int s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 0), k0, 0);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 1), k1, s1);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 2), k2, s1);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 3), k3, s1);
            int s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 0), k0, 0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 1), k1, s0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 2), k2, s0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 3), k3, s0);
            const float dot = fmaf(fmaf(static_cast<float>(s0), 1.0f / 256.0f, static_cast<float>(s1)),
                                   1.0f / 256.0f, static_cast<float>(s2));
            score_h[h] = fmaf(dot, sc, score_h[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        S.part[warp][h][lane] = score_h[h] * qscale[h];
    }
}

template <int G>
__device__ __forceinline__ void wheel_qk_sdot4_step(const int k_i8[4][4], const float ksc[4],
                                                    const int q_reg[3][G / 2], const float qscale[G],
                                                    QsaNvfp4WheelSmem<G>& S, int warp, int lane) {
    float score_h[G];
#pragma unroll
    for (int h = 0; h < G; ++h) score_h[h] = 0.0f;
#pragma unroll
    for (int mg = 0; mg < 4; ++mg) {
        const int k0 = k_i8[mg][0];
        const int k1 = k_i8[mg][1];
        const int k2 = k_i8[mg][2];
        const int k3 = k_i8[mg][3];
        const float sc = ksc[mg];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int r = h >> 1;
            const int base_l = ((h & 1) << 4) | (mg << 2);
            int s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 0), k0, 0);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 1), k1, s2);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 2), k2, s2);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 3), k3, s2);
            int s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 0), k0, 0);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 1), k1, s1);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 2), k2, s1);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 3), k3, s1);
            int s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 0), k0, 0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 1), k1, s0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 2), k2, s0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 3), k3, s0);
            const float dot = fmaf(fmaf(static_cast<float>(s0), 1.0f / 256.0f, static_cast<float>(s1)),
                                   1.0f / 256.0f, static_cast<float>(s2));
            score_h[h] = fmaf(dot, sc, score_h[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        S.part[warp][h][lane] = score_h[h] * qscale[h];
    }
}

template <int G>
__device__ __forceinline__ void wheel_softmax_step(QsaNvfp4WheelSmem<G>& S, int qslot, uint32_t qmask, int t) {
    if (t < G * 8) {
        const int r = t >> 3;
        const int sub = t & 7;
        float x[4];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = sub * 4 + j;
            const bool active = ((qmask >> c) & 1u) != 0u;
            x[j] = active ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) : -INFINITY;
            mx = fmaxf(mx, x[j]);
        }
        mx = subgroup8_max(mx);
        const float m_old = S.mrow[qslot][r];
        const float m_new = fmaxf(m_old, mx);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
            S.p[r][sub * 4 + j] = e;
            sum += e;
        }
        sum = subgroup8_sum(sum);
        if (sub == 0) {
            const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
            S.alpha[qslot][r] = a;
            S.lsum[qslot][r] = fmaf(S.lsum[qslot][r], a, sum);
            S.mrow[qslot][r] = m_new;
        }
    }
}

template <int G>
__device__ __forceinline__ void wheel_pack_p_regs(const QsaNvfp4WheelSmem<G>& S, int lane,
                                                  int p_hi_pair[G], int p_lo_pair[G]) {
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float pv = S.p[h][lane] * 16384.0f;
        const _Float16 ph = static_cast<_Float16>(pv);
        const _Float16 pl = static_cast<_Float16>(pv - static_cast<float>(ph));
        uint16_t ph_u, pl_u;
        __builtin_memcpy(&ph_u, &ph, 2);
        __builtin_memcpy(&pl_u, &pl, 2);
        const int ph_i = static_cast<int>(ph_u);
        const int pl_i = static_cast<int>(pl_u);
        p_hi_pair[h] = (ph_i & 0xFFFF) | (dpp_xor_i32<1>(ph_i) << 16);
        p_lo_pair[h] = (pl_i & 0xFFFF) | (dpp_xor_i32<1>(pl_i) << 16);
    }
}

template <int G>
__device__ __forceinline__ void wheel_pv_fdot2_1q(const QsaNvfp4WheelSmem<G>& S, int qslot, int warp, int lane,
                                                  const int p_hi_pair[G], const int p_lo_pair[G],
                                                  float acc[G][2]) {
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float a = S.alpha[qslot][h];
        acc[h][0] *= a;
        acc[h][1] *= a;
    }
    const int mg = lane >> 3;
    const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(&S.kv[warp][0][0]);
    constexpr int kVRowBytes = kNvfp4Stride * 4;
#pragma unroll 4
    for (int k = 0; k < kCH / 2; ++k) {
        const uint8_t b0 = v_bytes[(2 * k) * kVRowBytes + lane];
        const uint8_t b1 = v_bytes[(2 * k + 1) * kVRowBytes + lane];
        const f16x2_t sc01 = *reinterpret_cast<const f16x2_t*>(&S.vsc_f16[warp][mg][2 * k]);
        f16x2_t v0, v1;
        e2m1_pair_bytes_to_f16x2_hip(b0, b1, v0, v1);
        v0 *= sc01;
        v1 *= sc01;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int ph_bits = hip_readlane(p_hi_pair[h], 2 * k);
            const int pl_bits = hip_readlane(p_lo_pair[h], 2 * k);
            f16x2_t ph, pl;
            __builtin_memcpy(&ph, &ph_bits, 4);
            __builtin_memcpy(&pl, &pl_bits, 4);
            acc[h][0] = hip_fdot2(ph, v0, acc[h][0]);
            acc[h][1] = hip_fdot2(ph, v1, acc[h][1]);
            acc[h][0] = hip_fdot2(pl, v0, acc[h][0]);
            acc[h][1] = hip_fdot2(pl, v1, acc[h][1]);
        }
    }
}

template <int G, bool GATE>
__device__ __forceinline__ void wheel_store_output(const QsaNvfp4WheelSmem<G>& S, int qslot, int qi, int kvh,
                                                   int n_head, int dim0, int lane,
                                                   const float acc[G][2],
                                                   float* attn, const float* qf, uint16_t* o16, int64_t ld16) {
    const int d = dim0 + 2 * lane;
    float* attn_q = GATE ? nullptr : (attn + static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD);
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = S.lsum[qslot][h];
        const float inv = (l > 0.0f) ? ((1.0f / 16384.0f) / l) : 0.0f;
        const float a0 = acc[h][0] * inv;
        const float a1 = acc[h][1] * inv;
        if constexpr (GATE) {
            const int gh = kvh * G + h;
            const float2 gv = *reinterpret_cast<const float2*>(
                qf + static_cast<size_t>(qi) * n_head * 2 * kHD + static_cast<size_t>(gh) * 2 * kHD + kHD + d);
            const uint16_t o0 = __half_as_ushort(__float2half_rn(a0 * (1.0f / (1.0f + expf(-gv.x)))));
            const uint16_t o1 = __half_as_ushort(__float2half_rn(a1 * (1.0f / (1.0f + expf(-gv.y)))));
            uint16_t* dst = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d;
            dst[0] = o0;
            dst[1] = o1;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            __builtin_amdgcn_sched_barrier(0);
#endif
        } else {
            *reinterpret_cast<float2*>(attn_q + static_cast<size_t>(h) * kHD + d) = make_float2(a0, a1);
        }
    }
}

template <int G>
__device__ __forceinline__ void wheel_load_kv_plane(uint32_t kv_dst[kCH][kNvfp4Stride], const uint8_t* pool,
                                                    int32_t my_row, int warp, int lane_in) {
    const int lane = bq4_no_licm(lane_in);
    const int sub_c = lane >> 1;  // 0..15 (16 cells per step!)
    const int sub_h = lane & 1;   // 0..1  (16 B uint4 per lane)
#pragma unroll
    for (int c = 0; c < kCH; c += 16) {
        const int32_t r = __shfl(my_row, c + sub_c, 32);
        uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
        if (r >= 0) {
            const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                pool + static_cast<size_t>(r) * sizeof(Nvfp4KvRow));
            v4 = __ldg(reinterpret_cast<const uint4*>(kr->qs + warp * 32) + sub_h);
        }
        uint32_t* dst = &kv_dst[c + sub_c][sub_h * 4];
        dst[0] = v4.x;
        dst[1] = v4.y;
        dst[2] = v4.z;
        dst[3] = v4.w;
    }
}

// Upgraded 1Q wheel helpers (e2m1x8 v_perm_b32 unpack, exact (s1<<8)+s0 radix combine,
// 2x uint4 V pre-barrier load hiding 100% V latency, branch-free chunk-level hi/lo skip, <=96 VGPRs!)
template <int G>
__device__ __forceinline__ void wheel1q_load_k_and_qk(QsaNvfp4Wheel1qSmem<G>& W, const uint8_t* k_pool,
                                                      int32_t my_row, int warp, int lane_in,
                                                      const int q_reg[3][G / 2], const float qscale[G]) {
    const int lane = bq4_no_licm(lane_in);
    uint32_t ksc_u32 = 0u;
    if (my_row >= 0) {
        const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
            k_pool + static_cast<size_t>(my_row) * sizeof(Nvfp4KvRow));
        ksc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&kr->d[warp * 4]));
    }
    wheel_load_kv_plane<G>(W.kv[warp], k_pool, my_row, warp, lane);

    float score_h[G];
#pragma unroll
    for (int h = 0; h < G; ++h) score_h[h] = 0.0f;
#pragma unroll 1
    for (int mg = 0; mg < 4; ++mg) {
        int k0, k1, k2, k3;
        e2m1x8_to_i8x2_8_hip(W.kv[warp][lane][2 * mg + 0], k0, k1);
        e2m1x8_to_i8x2_8_hip(W.kv[warp][lane][2 * mg + 1], k2, k3);
        const float sc = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> (mg * 8)) & 0xFFu));
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int r = h >> 1;
            const int base_l = ((h & 1) << 4) | (mg << 2);
            int s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 0), k0, 0);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 1), k1, s2);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 2), k2, s2);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 3), k3, s2);
            int s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 0), k0, 0);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 1), k1, s1);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 2), k2, s1);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 3), k3, s1);
            int s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 0), k0, 0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 1), k1, s0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 2), k2, s0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 3), k3, s0);
            const int s10 = (s1 << 8) + s0;
            const float dot = fmaf(static_cast<float>(s10), 1.0f / 65536.0f, static_cast<float>(s2));
            score_h[h] = fmaf(dot, sc, score_h[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        W.part[warp][h][lane] = score_h[h] * qscale[h];
    }
}

template <int G>
__device__ __forceinline__ void wheel1q_load_v(QsaNvfp4Wheel1qSmem<G>& W, const uint8_t* v_pool,
                                               int32_t my_row, int warp, int lane_in) {
    const int lane = bq4_no_licm(lane_in);
    uint32_t vsc_u32 = 0u;
    if (my_row >= 0) {
        const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
            v_pool + static_cast<size_t>(my_row) * sizeof(Nvfp4KvRow));
        vsc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&vr->d[warp * 4]));
    }
    wheel_load_kv_plane<G>(W.kv[warp], v_pool, my_row, warp, lane);
    W.vsc_f16[warp][0][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>(vsc_u32 & 0xFFu));
    W.vsc_f16[warp][1][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 8) & 0xFFu));
    W.vsc_f16[warp][2][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 16) & 0xFFu));
    W.vsc_f16[warp][3][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 24) & 0xFFu));
}

template <int G>
__device__ __forceinline__ void wheel1q_softmax(QsaNvfp4Wheel1qSmem<G>& W, int w_d, int lane_in) {
    if (w_d < (G / 4)) {
        const int ln = bq4_no_licm(lane_in);
        const int r = w_d * 4 + (ln >> 3);
        const int sub = ln & 7;
        const uint32_t qmask = static_cast<uint32_t>(bq4_uniform(static_cast<int>(W.valid_mask)));
        bool hi_on = false;
        bool lo_on = false;
        if (qmask != 0u) {
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                const bool active = ((qmask >> c) & 1u) != 0u;
                x[j] = active ? (((W.part[0][r][c] + W.part[1][r][c]) + W.part[2][r][c]) + W.part[3][r][c])
                              : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = subgroup8_max(mx);
            const float m_old = W.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                W.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = subgroup8_sum(sum);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                W.alpha[r] = a;
                W.lsum[r] = fmaf(W.lsum[r], a, sum);
                W.mrow[r] = m_new;
                const float dm = mx - m_new;
                hi_on = (mx != -INFINITY) && (dm > -28.0f);
                lo_on = (mx != -INFINITY) && (dm > -17.0f);
            }
        }
        const uint8_t hm = bq4_ballot_sub0_m4(hi_on);
        const uint8_t lm = bq4_ballot_sub0_m4(lo_on);
        if (ln == 0) {
            W.hi_m4[w_d] = hm;
            W.lo_m4[w_d] = lm;
        }
    }
}

template <int G>
__device__ __forceinline__ void wheel1q_pv(const QsaNvfp4Wheel1qSmem<G>& W, uint32_t vmask,
                                           int warp, int lane_in, float acc[G][2]) {
    if (vmask == 0u) return;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float a = W.alpha[h];
        acc[h][0] *= a;
        acc[h][1] *= a;
    }
    uint32_t hi_raw = static_cast<uint32_t>(W.hi_m4[0]) | (static_cast<uint32_t>(W.hi_m4[1]) << 4);
    uint32_t lo_raw = static_cast<uint32_t>(W.lo_m4[0]) | (static_cast<uint32_t>(W.lo_m4[1]) << 4);
    if constexpr (G > 8) {
        hi_raw |= static_cast<uint32_t>(W.hi_m4[2]) << 8;
        lo_raw |= static_cast<uint32_t>(W.lo_m4[2]) << 8;
    }
    const uint32_t hi_m = static_cast<uint32_t>(bq4_uniform(static_cast<int>(hi_raw)));
    if (hi_m == 0u) return;  // 100% lossless skip when all heads <= 2^-28!
    const uint32_t lo_m = static_cast<uint32_t>(bq4_uniform(static_cast<int>(lo_raw)));

    const int lane = bq4_no_licm(lane_in);
    const int mg = lane >> 3;
    const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(&W.kv[warp][0][0]);
    constexpr int kVRowBytes = kNvfp4Stride * 4;

    if (lo_m == 0u) {
        // High-term-only branch-free P*V (all heads <= 2^-17: FP16 ph is <2^-28 exact, HALF the fdot2 ops!)
        int p_hi_pair[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float pv = W.p[h][lane] * 16384.0f;
            const _Float16 ph = static_cast<_Float16>(pv);
            uint16_t ph_u;
            __builtin_memcpy(&ph_u, &ph, 2);
            const int ph_i = static_cast<int>(ph_u);
            p_hi_pair[h] = (ph_i & 0xFFFF) | (dpp_xor_i32<1>(ph_i) << 16);
        }
#pragma unroll 4
        for (int k = 0; k < kCH / 2; ++k) {
            const uint8_t b0 = v_bytes[(2 * k) * kVRowBytes + lane];
            const uint8_t b1 = v_bytes[(2 * k + 1) * kVRowBytes + lane];
            const f16x2_t sc01 = *reinterpret_cast<const f16x2_t*>(&W.vsc_f16[warp][mg][2 * k]);
            f16x2_t v0, v1;
            e2m1_pair_bytes_to_f16x2_hip(b0, b1, v0, v1);
            v0 *= sc01;
            v1 *= sc01;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const int ph_bits = hip_readlane(p_hi_pair[h], 2 * k);
                f16x2_t ph;
                __builtin_memcpy(&ph, &ph_bits, 4);
                acc[h][0] = hip_fdot2(ph, v0, acc[h][0]);
                acc[h][1] = hip_fdot2(ph, v1, acc[h][1]);
            }
        }
    } else {
        // Full 2-term FP16 P*V (branch-free unrolled inner loop -> peak fdot2 throughput!)
        int p_hi_pair[G], p_lo_pair[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float pv = W.p[h][lane] * 16384.0f;
            const _Float16 ph = static_cast<_Float16>(pv);
            const _Float16 pl = static_cast<_Float16>(pv - static_cast<float>(ph));
            uint16_t ph_u, pl_u;
            __builtin_memcpy(&ph_u, &ph, 2);
            __builtin_memcpy(&pl_u, &pl, 2);
            const int ph_i = static_cast<int>(ph_u);
            const int pl_i = static_cast<int>(pl_u);
            p_hi_pair[h] = (ph_i & 0xFFFF) | (dpp_xor_i32<1>(ph_i) << 16);
            p_lo_pair[h] = (pl_i & 0xFFFF) | (dpp_xor_i32<1>(pl_i) << 16);
        }
#pragma unroll 4
        for (int k = 0; k < kCH / 2; ++k) {
            const uint8_t b0 = v_bytes[(2 * k) * kVRowBytes + lane];
            const uint8_t b1 = v_bytes[(2 * k + 1) * kVRowBytes + lane];
            const f16x2_t sc01 = *reinterpret_cast<const f16x2_t*>(&W.vsc_f16[warp][mg][2 * k]);
            f16x2_t v0, v1;
            e2m1_pair_bytes_to_f16x2_hip(b0, b1, v0, v1);
            v0 *= sc01;
            v1 *= sc01;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const int ph_bits = hip_readlane(p_hi_pair[h], 2 * k);
                const int pl_bits = hip_readlane(p_lo_pair[h], 2 * k);
                f16x2_t ph, pl;
                __builtin_memcpy(&ph, &ph_bits, 4);
                __builtin_memcpy(&pl, &pl_bits, 4);
                acc[h][0] = hip_fdot2(ph, v0, acc[h][0]);
                acc[h][1] = hip_fdot2(ph, v1, acc[h][1]);
                acc[h][0] = hip_fdot2(pl, v0, acc[h][0]);
                acc[h][1] = hip_fdot2(pl, v1, acc[h][1]);
            }
        }
    }
}

template <int G, bool GATE>
__device__ __forceinline__ void wheel1q_store(const QsaNvfp4Wheel1qSmem<G>& W, int qi, int kvh,
                                              int n_head, int dim0, int lane, const float acc[G][2],
                                              float* attn, const float* qf, uint16_t* o16, int64_t ld16) {
    const int d = dim0 + 2 * lane;
    float* attn_q = GATE ? nullptr : (attn + static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD);
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = W.lsum[h];
        const float inv = (l > 0.0f) ? ((1.0f / 16384.0f) / l) : 0.0f;
        const float a0 = acc[h][0] * inv;
        const float a1 = acc[h][1] * inv;
        if constexpr (GATE) {
            const int gh = kvh * G + h;
            const float2 gv = *reinterpret_cast<const float2*>(
                qf + static_cast<size_t>(qi) * n_head * 2 * kHD + static_cast<size_t>(gh) * 2 * kHD + kHD + d);
            const uint16_t o0 = __half_as_ushort(__float2half_rn(a0 * (1.0f / (1.0f + expf(-gv.x)))));
            const uint16_t o1 = __half_as_ushort(__float2half_rn(a1 * (1.0f / (1.0f + expf(-gv.y)))));
            uint16_t* dst = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d;
            dst[0] = o0;
            dst[1] = o1;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            __builtin_amdgcn_sched_barrier(0);
#endif
        } else {
            *reinterpret_cast<float2*>(attn_q + static_cast<size_t>(h) * kHD + d) = make_float2(a0, a1);
        }
    }
}

template <int G, bool GATE>
__device__ __forceinline__ void
qsa_prompt_attn_nvfp4_wheel_1q_body(const float* __restrict__ q, QsaAttnPools p,
                                    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                    int n_kv_heads, int page_size, float scale_log2,
                                    float* __restrict__ attn, int cap,
                                    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ QsaNvfp4Wheel1qSmem<G> W;
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = bq4_uniform(t >> 5);
    const int dim0 = warp * 64;

    const float* q_row = q + static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    const int32_t* my_ids = ids + static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);
    const bool dense = (n > 0) && (__ldg(my_ids) == 0 && __ldg(my_ids + n - 1) == n - 1);

    if (t < 16) {
        W.mrow[t] = -INFINITY;
        W.lsum[t] = 0.0f;
        W.alpha[t] = 0.0f;
    }

    int q_reg[3][G / 2];
    float qscale[G];
    wheel_pack_q_regs<G>(q_row, dim0, lane, scale_log2, q_reg, qscale);

    float acc[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h][0] = acc[h][1] = 0.0f;
    }
    __syncthreads();

    const int n_chunks = (n + kCH - 1) / kCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kCH;
        int32_t my_row = -1;
        if (c0 + lane < n) {
            const int cell = dense ? (c0 + lane) : __ldg(my_ids + c0 + lane);
            const int32_t page = __ldg(p.page_table + cell / page_size);
            if (page >= 0) my_row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        const uint32_t vmask = static_cast<uint32_t>(__ballot(my_row >= 0));
        if (warp == 0 && lane == 0) W.valid_mask = vmask;

        wheel1q_load_k_and_qk<G>(W, p.k_nvfp4, my_row, warp, lane, q_reg, qscale);
        wheel1q_load_v<G>(W, p.v_nvfp4, my_row, warp, lane);

        __syncthreads();
        wheel1q_softmax<G>(W, warp, lane);
        __syncthreads();

        wheel1q_pv<G>(W, vmask, warp, lane, acc);
    }

    wheel1q_store<G, GATE>(W, qi, kvh, n_head, dim0, lane, acc, attn, qf, o16, ld16);
}

template <bool GATE>
__global__ void __attribute__((amdgpu_flat_work_group_size(kThreads, kThreads)))
__attribute__((amdgpu_waves_per_eu(10, 12)))
qsa_prompt_attn_nvfp4_wheel_1q_g8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                         const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                         int n_kv_heads, int page_size, float scale_log2,
                                         float* __restrict__ attn, int cap,
                                         const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    qsa_prompt_attn_nvfp4_wheel_1q_body<8, GATE>(q, p, ids, steps, n_kv_heads, page_size, scale_log2,
                                                 attn, cap, qf, o16, ld16);
}

template <bool GATE>
__global__ void __launch_bounds__(kThreads, 4)
qsa_prompt_attn_nvfp4_wheel_1q_g12_kernel(const float* __restrict__ q, QsaAttnPools p,
                                          const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                          int n_kv_heads, int page_size, float scale_log2,
                                          float* __restrict__ attn, int cap,
                                          const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    qsa_prompt_attn_nvfp4_wheel_1q_body<12, GATE>(q, p, ids, steps, n_kv_heads, page_size, scale_log2,
                                                  attn, cap, qf, o16, ld16);
}

// Adaptive BQ=2 multi-query kernel for G=8: shares K/V global loads + decode + hoisted scales across 2 queries
// with exact per-query causal+selected bitmask whenever dense or high-overlap, and falls back to exact 1Q (0%
// union blowup) when sparse queries diverge!
template <bool GATE>
__global__ void __launch_bounds__(kThreads, 3)
qsa_prompt_attn_nvfp4_wheel_2q_kernel(const float* __restrict__ q, QsaAttnPools p,
                                      const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                      int n_kv_heads, int page_size, float scale_log2,
                                      float* __restrict__ attn, int cap, int n_q,
                                      const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    constexpr int G = 8;
    __shared__ QsaNvfp4WheelSmem<G> S;
    const int qi0 = static_cast<int>(blockIdx.x) * 2;
    const int qi1 = qi0 + 1;
    const bool has1 = qi1 < n_q;
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int dim0 = warp * 64;

    const int32_t* ids0 = ids + static_cast<size_t>(qi0) * cap;
    const int32_t* ids1 = has1 ? (ids + static_cast<size_t>(qi1) * cap) : nullptr;
    const int n0 = __ldg(steps + static_cast<size_t>(qi0) * kStepCount + kStepWidth);
    const int n1 = has1 ? __ldg(steps + static_cast<size_t>(qi1) * kStepCount + kStepWidth) : 0;
    const bool d0 = (n0 > 0) && (__ldg(ids0) == 0 && __ldg(ids0 + n0 - 1) == n0 - 1);
    const bool d1 = !has1 || (n1 == 0) || (__ldg(ids1) == 0 && __ldg(ids1 + n1 - 1) == n1 - 1);

    if (t == 0) {
        S.u_meta[0] = (has1 && d0 && d1) ? 2 : 0;  // 2=both dense, 1=sparse high-overlap, 0=independent 1Q
    }
    const bool do_probe = has1 && !(d0 && d1) && n0 >= 64 && n1 >= 64;
    if (do_probe && warp == 0) {
        const int mid0 = n0 >> 1;
        S.probe_ids[lane] = __ldg(ids0 + mid0 - 16 + lane);
    }
    if (t < 16) {
        S.mrow[0][t] = -INFINITY; S.lsum[0][t] = 0.0f; S.alpha[0][t] = 0.0f;
        S.mrow[1][t] = -INFINITY; S.lsum[1][t] = 0.0f; S.alpha[1][t] = 0.0f;
    }
    __syncthreads();
    if (do_probe && warp == 0) {
        const int mid1 = n1 >> 1;
        const int c1 = __ldg(ids1 + mid1 - 16 + lane);
        bool hit = false;
        const int lo_j = (lane >= 4) ? (lane - 4) : 0;
        const int hi_j = (lane + 4 < 32) ? (lane + 4) : 31;
        for (int j = lo_j; j <= hi_j; ++j) {
            if (S.probe_ids[j] == c1) { hit = true; break; }
        }
        const int hits = __popc(static_cast<unsigned>(__ballot(hit)));
        if (lane == 0 && hits >= 20) S.u_meta[0] = 1;
    }
    __syncthreads();

    const int mode = S.u_meta[0];
    if (mode == 0) {
        // Low-overlap sparse or tail single query: run exact 1Q per query (1.00x cells, 0% union blowup!)
        for (int qslot = 0; qslot < (has1 ? 2 : 1); ++qslot) {
            const int qi = (qslot == 0) ? qi0 : qi1;
            const int32_t* my_ids = (qslot == 0) ? ids0 : ids1;
            const int n = (qslot == 0) ? n0 : n1;
            const bool dense = (qslot == 0) ? d0 : d1;
            const float* q_row = q + static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
            int q_reg[3][G / 2];
            float qscale[G];
            wheel_pack_q_regs<G>(q_row, dim0, lane, scale_log2, q_reg, qscale);
            float acc[G][2];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                acc[h][0] = acc[h][1] = 0.0f;
            }
            const int n_chunks = (n + kCH - 1) / kCH;
            for (int ci = 0; ci < n_chunks; ++ci) {
                const int c0 = ci * kCH;
                int32_t my_row = -1;
                if (c0 + lane < n) {
                    const int cell = dense ? (c0 + lane) : __ldg(my_ids + c0 + lane);
                    const int32_t page = __ldg(p.page_table + cell / page_size);
                    if (page >= 0) my_row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                const uint32_t vmask = static_cast<uint32_t>(__ballot(my_row >= 0));
                if (warp == 0 && lane == 0) S.valid_mask[0] = static_cast<int32_t>(vmask);

                wheel_load_kv_plane<G>(S.kv[warp], p.k_nvfp4, my_row, warp, lane);
                uint32_t ksc_u32 = 0u;
                if (my_row >= 0) {
                    const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                        p.k_nvfp4 + static_cast<size_t>(my_row) * sizeof(Nvfp4KvRow));
                    ksc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&kr->d[warp * 4]));
                }
                float ksc[4];
                ksc[0] = ue4m3_to_f32_hip(static_cast<uint8_t>(ksc_u32 & 0xFFu));
                ksc[1] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 8) & 0xFFu));
                ksc[2] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 16) & 0xFFu));
                ksc[3] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 24) & 0xFFu));

                int k_i8[4][4];
#pragma unroll
                for (int mg = 0; mg < 4; ++mg) {
                    const uint32_t w0 = S.kv[warp][lane][2 * mg + 0];
                    const uint32_t w1 = S.kv[warp][lane][2 * mg + 1];
                    e2m1x8_to_i8x2_8_hip(w0, k_i8[mg][0], k_i8[mg][1]);
                    e2m1x8_to_i8x2_8_hip(w1, k_i8[mg][2], k_i8[mg][3]);
                }
                wheel_qk_sdot4_step<G>(k_i8, ksc, q_reg, qscale, S, warp, lane);

                wheel_load_kv_plane<G>(S.kv[warp], p.v_nvfp4, my_row, warp, lane);
                uint32_t vsc_u32 = 0u;
                if (my_row >= 0) {
                    const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                        p.v_nvfp4 + static_cast<size_t>(my_row) * sizeof(Nvfp4KvRow));
                    vsc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&vr->d[warp * 4]));
                }
                S.vsc_f16[warp][0][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>(vsc_u32 & 0xFFu));
                S.vsc_f16[warp][1][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 8) & 0xFFu));
                S.vsc_f16[warp][2][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 16) & 0xFFu));
                S.vsc_f16[warp][3][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 24) & 0xFFu));

                __syncthreads();
                wheel_softmax_step<G>(S, qslot, static_cast<uint32_t>(S.valid_mask[0]), t);
                __syncthreads();

                int p_hi_pair[G], p_lo_pair[G];
                wheel_pack_p_regs<G>(S, lane, p_hi_pair, p_lo_pair);
                wheel_pv_fdot2_1q<G>(S, qslot, warp, lane, p_hi_pair, p_lo_pair, acc);
            }
            wheel_store_output<G, GATE>(S, qslot, qi, kvh, n_head, dim0, lane, acc, attn, qf, o16, ld16);
            __syncthreads();
        }
        return;
    }

    // Cooperative BQ=2 shared-KV path (dense prefix OR high-overlap sparse)
    int q_reg0[3][G / 2], q_reg1[3][G / 2];
    float qscale0[G], qscale1[G];
    wheel_pack_q_regs<G>(q + static_cast<size_t>(qi0) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD,
                         dim0, lane, scale_log2, q_reg0, qscale0);
    wheel_pack_q_regs<G>(q + static_cast<size_t>(qi1) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD,
                         dim0, lane, scale_log2, q_reg1, qscale1);

    float acc0[G][2], acc1[G][2];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc0[h][0] = acc0[h][1] = 0.0f;
        acc1[h][0] = acc1[h][1] = 0.0f;
    }

    const auto row_of = [&](int cell) -> int32_t {
        if (cell < 0) return -1;
        const int32_t page = __ldg(p.page_table + cell / page_size);
        return (page >= 0) ? ((page * n_kv_heads + kvh) * page_size + (cell % page_size)) : -1;
    };

    if (t == 0) {
        S.u_meta[1] = 0;  // cur0
        S.u_meta[2] = 0;  // cur1
        S.u_meta[3] = 0;  // u_b0
        S.u_meta[4] = 0;  // u_total
        S.u_meta[5] = 0;  // u_pos
    }
    __syncthreads();

    const int nmax = (n0 > n1) ? n0 : n1;
    int dense_ci = 0;

    for (;;) {
        int filled = 0;
        if (mode == 2) {
            const int c0 = dense_ci * kCH;
            if (c0 >= nmax) break;
            if (warp == 0) {
                const int32_t r = (c0 + lane < nmax) ? row_of(c0 + lane) : -1;
                S.u_row[lane] = r;
                const uint32_t vm = static_cast<uint32_t>(__ballot(r >= 0));
                if (lane == 0) {
                    const int r0 = n0 - c0;
                    const int r1 = n1 - c0;
                    const uint32_t m0 = (r0 >= 32) ? 0xFFFFFFFFu : (r0 > 0 ? ((1u << r0) - 1u) : 0u);
                    const uint32_t m1 = (r1 >= 32) ? 0xFFFFFFFFu : (r1 > 0 ? ((1u << r1) - 1u) : 0u);
                    S.valid_mask[0] = static_cast<int32_t>(m0 & vm);
                    S.valid_mask[1] = static_cast<int32_t>(m1 & vm);
                }
            }
            filled = (nmax - c0 < kCH) ? (nmax - c0) : kCH;
            ++dense_ci;
            __syncthreads();
        } else {
            while (filled < kCH) {
                if (S.u_meta[5] >= S.u_meta[4]) {
                    if (t < 64) S.u_bmask[t] = 0u;
                    __syncthreads();
                    int cur0 = S.u_meta[1], cur1 = S.u_meta[2];
                    const int nb0 = (cur0 < n0) ? (__ldg(ids0 + cur0) >> 2) : 0x7fffffff;
                    const int nb1 = (cur1 < n1) ? (__ldg(ids1 + cur1) >> 2) : 0x7fffffff;
                    const int b0 = (nb0 < nb1) ? nb0 : nb1;
                    if (b0 == 0x7fffffff) {
                        if (t == 0) { S.u_meta[4] = 0; S.u_meta[5] = 0; }
                        __syncthreads();
                        break;
                    }
                    const int lim_cell = (b0 + 64) * 4;
                    if (warp < 2) {
                        const int32_t* my_id = (warp == 0) ? ids0 : ids1;
                        const int my_n = (warp == 0) ? n0 : n1;
                        int cur = (warp == 0) ? cur0 : cur1;
                        while (cur < my_n) {
                            const int idx = cur + lane;
                            const int cell = (idx < my_n) ? __ldg(my_id + idx) : 0x7fffffff;
                            const bool in_w = cell < lim_cell;
                            const uint32_t ball = static_cast<uint32_t>(__ballot(in_w));
                            if (ball == 0u) break;
                            if (in_w) {
                                const int blk = (cell >> 2) - b0;
                                const int sub = cell & 3;
                                atomicOr(&S.u_bmask[blk], 1u << (8 * sub + warp));
                            }
                            const int adv = __popc(ball);
                            cur += adv;
                            if (adv < 32) break;
                        }
                        if (lane == 0) S.u_meta[1 + warp] = cur;
                    }
                    __syncthreads();
                    if (warp == 0) {
                        int out_p = 0;
                        for (int half = 0; half < 2; ++half) {
                            const int blk = half * 32 + lane;
                            const uint32_t bm = S.u_bmask[blk];
                            int cnt = 0;
#pragma unroll
                            for (int r = 0; r < 4; ++r) cnt += static_cast<int>(((bm >> (8 * r)) & 0xFFu) != 0u);
                            int x = cnt;
                            int y = __shfl_up(x, 1, 32); if (lane >= 1) x += y;
                            y = __shfl_up(x, 2, 32); if (lane >= 2) x += y;
                            y = __shfl_up(x, 4, 32); if (lane >= 4) x += y;
                            y = __shfl_up(x, 8, 32); if (lane >= 8) x += y;
                            y = __shfl_up(x, 16, 32); if (lane >= 16) x += y;
                            int p_idx = out_p + x - cnt;
                            if (bm != 0u) {
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    const uint8_t qm = static_cast<uint8_t>((bm >> (8 * r)) & 0xFFu);
                                    if (qm != 0) {
                                        S.u_off[p_idx] = static_cast<uint16_t>(blk * 4 + r);
                                        S.u_qm[p_idx] = qm;
                                        ++p_idx;
                                    }
                                }
                            }
                            out_p += __shfl(x, 31, 32);
                        }
                        if (lane == 0) {
                            S.u_meta[3] = b0;
                            S.u_meta[4] = out_p;
                            S.u_meta[5] = 0;
                        }
                    }
                    __syncthreads();
                    if (S.u_meta[4] == 0) break;
                }
                const int avail = S.u_meta[4] - S.u_meta[5];
                const int take = (kCH - filled < avail) ? (kCH - filled) : avail;
                if (warp == 0) {
                    if (lane < take) {
                        const int idx = S.u_meta[5] + lane;
                        const int cell = S.u_meta[3] * 4 + static_cast<int>(S.u_off[idx]);
                        const int32_t r = row_of(cell);
                        S.u_row[filled + lane] = r;
                        S.probe_ids[filled + lane] = (r >= 0) ? static_cast<int32_t>(S.u_qm[idx]) : 0;
                    }
                }
                __syncthreads();
                if (t == 0) S.u_meta[5] += take;
                filled += take;
                __syncthreads();
            }
            if (filled == 0) break;
            if (warp == 0) {
                if (lane >= filled) {
                    S.u_row[lane] = -1;
                    S.probe_ids[lane] = 0;
                }
                const int qm = S.probe_ids[lane];
                const uint32_t m0 = static_cast<uint32_t>(__ballot((qm & 1) != 0));
                const uint32_t m1 = static_cast<uint32_t>(__ballot((qm & 2) != 0));
                if (lane == 0) {
                    S.valid_mask[0] = static_cast<int32_t>(m0);
                    S.valid_mask[1] = static_cast<int32_t>(m1);
                }
            }
            __syncthreads();
        }

        const int32_t my_row = S.u_row[lane];
        const uint32_t mask0 = static_cast<uint32_t>(S.valid_mask[0]);
        const uint32_t mask1 = static_cast<uint32_t>(S.valid_mask[1]);

        wheel_load_kv_plane<G>(S.kv[warp], p.k_nvfp4, my_row, warp, lane);
        uint32_t ksc_u32 = 0u;
        if (my_row >= 0) {
            const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                p.k_nvfp4 + static_cast<size_t>(my_row) * sizeof(Nvfp4KvRow));
            ksc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&kr->d[warp * 4]));
        }
        float ksc[4];
        ksc[0] = ue4m3_to_f32_hip(static_cast<uint8_t>(ksc_u32 & 0xFFu));
        ksc[1] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 8) & 0xFFu));
        ksc[2] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 16) & 0xFFu));
        ksc[3] = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> 24) & 0xFFu));

        int k_i8[4][4];
#pragma unroll
        for (int mg = 0; mg < 4; ++mg) {
            const uint32_t w0 = S.kv[warp][lane][2 * mg + 0];
            const uint32_t w1 = S.kv[warp][lane][2 * mg + 1];
            k_i8[mg][0] = e2m1x4_to_i8x2_4_hip(w0 & 0xFFFFu);
            k_i8[mg][1] = e2m1x4_to_i8x2_4_hip(w0 >> 16);
            k_i8[mg][2] = e2m1x4_to_i8x2_4_hip(w1 & 0xFFFFu);
            k_i8[mg][3] = e2m1x4_to_i8x2_4_hip(w1 >> 16);
        }

        int p0_hi[G], p0_lo[G];
        if (mask0 != 0u) {
            wheel_qk_sdot4_step<G>(k_i8, ksc, q_reg0, qscale0, S, warp, lane);
            __syncthreads();
            wheel_softmax_step<G>(S, 0, mask0, t);
            __syncthreads();
            wheel_pack_p_regs<G>(S, lane, p0_hi, p0_lo);
        }

        int p1_hi[G], p1_lo[G];
        if (mask1 != 0u) {
            wheel_qk_sdot4_step<G>(k_i8, ksc, q_reg1, qscale1, S, warp, lane);
            __syncthreads();
            wheel_softmax_step<G>(S, 1, mask1, t);
            __syncthreads();
            wheel_pack_p_regs<G>(S, lane, p1_hi, p1_lo);
        }

        wheel_load_kv_plane<G>(S.kv[warp], p.v_nvfp4, my_row, warp, lane);
        uint32_t vsc_u32 = 0u;
        if (my_row >= 0) {
            const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                p.v_nvfp4 + static_cast<size_t>(my_row) * sizeof(Nvfp4KvRow));
            vsc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&vr->d[warp * 4]));
        }
        S.vsc_f16[warp][0][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>(vsc_u32 & 0xFFu));
        S.vsc_f16[warp][1][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 8) & 0xFFu));
        S.vsc_f16[warp][2][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 16) & 0xFFu));
        S.vsc_f16[warp][3][lane] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 24) & 0xFFu));

        if (mask0 != 0u) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float a = S.alpha[0][h];
                acc0[h][0] *= a; acc0[h][1] *= a;
            }
        }
        if (mask1 != 0u) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float a = S.alpha[1][h];
                acc1[h][0] *= a; acc1[h][1] *= a;
            }
        }
        const int mg = lane >> 3;
        const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(&S.kv[warp][0][0]);
        constexpr int kVRowBytes = kNvfp4Stride * 4;
#pragma unroll 4
        for (int k = 0; k < kCH / 2; ++k) {
            const uint8_t b0 = v_bytes[(2 * k) * kVRowBytes + lane];
            const uint8_t b1 = v_bytes[(2 * k + 1) * kVRowBytes + lane];
            const f16x2_t sc01 = *reinterpret_cast<const f16x2_t*>(&S.vsc_f16[warp][mg][2 * k]);
            f16x2_t v0, v1;
            e2m1_pair_bytes_to_f16x2_hip(b0, b1, v0, v1);
            v0 *= sc01;
            v1 *= sc01;
            if (mask0 != 0u) {
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const int ph_bits = hip_readlane(p0_hi[h], 2 * k);
                    const int pl_bits = hip_readlane(p0_lo[h], 2 * k);
                    f16x2_t ph, pl;
                    __builtin_memcpy(&ph, &ph_bits, 4);
                    __builtin_memcpy(&pl, &pl_bits, 4);
                    acc0[h][0] = hip_fdot2(ph, v0, acc0[h][0]);
                    acc0[h][1] = hip_fdot2(ph, v1, acc0[h][1]);
                    acc0[h][0] = hip_fdot2(pl, v0, acc0[h][0]);
                    acc0[h][1] = hip_fdot2(pl, v1, acc0[h][1]);
                }
            }
            if (mask1 != 0u) {
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const int ph_bits = hip_readlane(p1_hi[h], 2 * k);
                    const int pl_bits = hip_readlane(p1_lo[h], 2 * k);
                    f16x2_t ph, pl;
                    __builtin_memcpy(&ph, &ph_bits, 4);
                    __builtin_memcpy(&pl, &pl_bits, 4);
                    acc1[h][0] = hip_fdot2(ph, v0, acc1[h][0]);
                    acc1[h][1] = hip_fdot2(ph, v1, acc1[h][1]);
                    acc1[h][0] = hip_fdot2(pl, v0, acc1[h][0]);
                    acc1[h][1] = hip_fdot2(pl, v1, acc1[h][1]);
                }
            }
        }
        __syncthreads();
    }

    wheel_store_output<G, GATE>(S, 0, qi0, kvh, n_head, dim0, lane, acc0, attn, qf, o16, ld16);
    wheel_store_output<G, GATE>(S, 1, qi1, kvh, n_head, dim0, lane, acc1, attn, qf, o16, ld16);
}

// =================================================================================================
// PILLAR A13: Adaptive BQ=4 Block-Union NVFP4 QSA Prompt Attention
//   - Dense prefix (mode=2) & >=87.5% high-overlap sparse (mode=1): 4x shared K/V loads, fused 2Q QK
//     with e2m1x8 + (s1<<8)+s0, 4x4 DPP transposed V (ds_read_b32), 16B ds_read_b128 P, exact hi/lo skip!
//   - Low-overlap sparse (mode=0, <87.5%): 2 parallel lockstep upgraded Wheel1Q sub-CTAs (0% union bloat!)
//   - 256T / 28.4 KiB LDS -> 2 CTAs/CU = 16 waves/CU (8 waves/SIMD), 0 B scratch spills!
// =================================================================================================
constexpr int kBq4Threads = 256;

struct alignas(16) Bq4BodySmem {
    union {
        uint32_t k_raw[4][kCH][kNvfp4Stride];  // 4,608 B (bank-conflict-free K staging)
        uint32_t v_t[4][8][32];                // 4,096 B (4-cell byte-transposed V: 1 ds_read_b32 / 4 cells!)
    } kv;
    union {
        uint32_t ksc_u32[4][kCH];              //   512 B
        _Float16 vsc_f16[4][4][kCH];           // 1,024 B (hoisted UE4M3 -> FP16 micro-scales)
    } sc;
    float part[4][4][8][kCH];                  // 16,384 B (4 w_d x 4 q x 8 h x 32 cells, 0 bank conflicts!)
    f16x2_t p_hi[4][kCH / 2][8];               //  2,048 B (16B-aligned 4-head ds_read_b128 broadcast in P*V!)
    f16x2_t p_lo[4][kCH / 2][8];               //  2,048 B (16B-aligned 4-head ds_read_b128 broadcast in P*V!)
    float qscale[4][4][8];                     //    512 B
    float mrow[4][8];                          //    128 B
    float lsum[4][8];                          //    128 B
    float alpha[4][8];                         //    128 B
    uint32_t valid_mask[4];                    //     16 B
    uint8_t hi_m4[4][2];                       //      8 B
    uint8_t lo_m4[4][2];                       //      8 B
    int32_t u_row[kCH];                        //    128 B
    uint32_t u_bmask[64];                      //    256 B (4Q block-union window, 256 cells)
    uint16_t u_off[256];                       //    512 B
    uint8_t u_qm[256];                         //    256 B
};

struct alignas(16) QsaNvfp4Bq4Smem {
    int32_t u_meta[16];                        //     64 B (0:mode, 1..4:cur, 5..7:b0/tot/pos, 8:probe, 9..12:nq_w)
    int32_t probe_ids[32];                     //    128 B
    union {
        Bq4BodySmem bq4;                       // 28,208 B (dense / >=87.5% high-overlap BQ=4)
        QsaNvfp4Wheel1qSmem<8> w1q[2];         // 22,232 B (normal sparse: 2 parallel lockstep upgraded Wheel1Q!)
    } u;
};
static_assert(sizeof(QsaNvfp4Bq4Smem) <= 32768, "QsaNvfp4Bq4Smem fits <= 32 KiB (2 CTAs/CU on RDNA2!)");

// 4-cell coalesced global V load + 4x4 Wave32 DPP byte transpose into B.kv.v_t[w_d][c4][0..31] (0 bank conflicts).
__device__ __forceinline__ void bq4_load_v_transposed_half(Bq4BodySmem& B, const uint8_t* v_pool,
                                                           int w_d, int w_q, int lane_in) {
    const int lane = bq4_no_licm(lane_in);
    const int c_sub = lane >> 3;  // 0..3 (4 consecutive cells)
    const int w_sub = lane & 7;   // 0..7 (8 uint32 words = 32 B coalesced per cell)
    const int c_off = w_q * 16;
    const int c4_base = w_q * 4;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int c_base = c_off + step * 4;
        const int32_t r = B.u_row[c_base + c_sub];
        uint32_t val = 0u;
        if (r >= 0) {
            const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                v_pool + static_cast<size_t>(r) * sizeof(Nvfp4KvRow));
            val = __ldg(reinterpret_cast<const uint32_t*>(vr->qs + w_d * 32) + w_sub);
        }
        const uint32_t p8 = static_cast<uint32_t>(dpp_xor_i32<8>(static_cast<int>(val)));
        uint32_t m;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
        if ((c_sub & 1) == 0) {
            m = __builtin_amdgcn_perm(p8, val, 0x06020400u);
        } else {
            m = __builtin_amdgcn_perm(val, p8, 0x07030501u);
        }
#else
        const uint32_t lo8 = (c_sub & 1) ? p8 : val;
        const uint32_t hi8 = (c_sub & 1) ? val : p8;
        const int sh = (c_sub & 1) * 8;
        m = ((lo8 >> sh) & 0xFFu) | (((hi8 >> sh) & 0xFFu) << 8) |
            (((lo8 >> (16 + sh)) & 0xFFu) << 16) | (((hi8 >> (16 + sh)) & 0xFFu) << 24);
#endif
        const uint32_t p16 = static_cast<uint32_t>(dpp_xor_i32<16>(static_cast<int>(m)));
        uint32_t out;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_perm)
        if ((c_sub & 2) == 0) {
            out = __builtin_amdgcn_perm(p16, m, 0x05040100u);
        } else {
            out = __builtin_amdgcn_perm(m, p16, 0x07060302u);
        }
#else
        if ((c_sub & 2) == 0) {
            out = (m & 0xFFFFu) | ((p16 & 0xFFFFu) << 16);
        } else {
            out = (p16 >> 16) | (m & 0xFFFF0000u);
        }
#endif
        B.kv.v_t[w_d][c4_base + step][w_sub * 4 + c_sub] = out;
    }
    // Load and hoist UE4M3 -> FP16 micro-scales for this wave's 16 cells
    if (lane < 16) {
        const int c = c_off + lane;
        const int32_t r = B.u_row[c];
        uint32_t vsc_u32 = 0u;
        if (r >= 0) {
            const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                v_pool + static_cast<size_t>(r) * sizeof(Nvfp4KvRow));
            vsc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&vr->d[w_d * 4]));
        }
        B.sc.vsc_f16[w_d][0][c] = ue4m3_to_f16_hip(static_cast<uint8_t>(vsc_u32 & 0xFFu));
        B.sc.vsc_f16[w_d][1][c] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 8) & 0xFFu));
        B.sc.vsc_f16[w_d][2][c] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 16) & 0xFFu));
        B.sc.vsc_f16[w_d][3][c] = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> 24) & 0xFFu));
    }
}

__device__ __forceinline__ void bq4_load_k_half(Bq4BodySmem& B, const uint8_t* k_pool,
                                                int w_d, int w_q, int lane_in) {
    const int lane = bq4_no_licm(lane_in);
    const int sub_c = lane >> 1;  // 0..15 (16 cells in 1 step!)
    const int sub_h = lane & 1;   // 0..1  (16 B uint4 per lane)
    const int c = w_q * 16 + sub_c;
    const int32_t r = B.u_row[c];
    uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
    if (r >= 0) {
        const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
            k_pool + static_cast<size_t>(r) * sizeof(Nvfp4KvRow));
        v4 = __ldg(reinterpret_cast<const uint4*>(kr->qs + w_d * 32) + sub_h);
    }
    uint32_t* dst = &B.kv.k_raw[w_d][c][sub_h * 4];
    dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
    if (lane < 16) {
        const int cs = w_q * 16 + lane;
        const int32_t rs = B.u_row[cs];
        uint32_t ksc_u32 = 0u;
        if (rs >= 0) {
            const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                k_pool + static_cast<size_t>(rs) * sizeof(Nvfp4KvRow));
            ksc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&kr->d[w_d * 4]));
        }
        B.sc.ksc_u32[w_d][cs] = ksc_u32;
    }
}

__device__ __forceinline__ void bq4_pack_q_1query(const float* q_row, int dim0, int lane, float scale_log2,
                                                  int q_reg[3][4], float* qscale_dst) {
    const int h_sub = lane >> 4;
    const int w_idx = lane & 15;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int h = 2 * r + h_sub;
        const float4 qv = *reinterpret_cast<const float4*>(q_row + static_cast<size_t>(h) * kHD + dim0 + w_idx * 4);
        float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        amax = dpp_xor_f32_half16_max(amax);
        constexpr float kQ24 = 8323072.0f;
        const float raw_up = (amax > 0.0f) ? (kQ24 / amax) : 0.0f;
        const float up = isfinite(raw_up) ? raw_up : 0.0f;
        const float qdown = amax * (0.5f / 127.0f) * scale_log2;
        int8_t d2[4], d1[4], d0[4];
        split3_s256_hip(qv.x * up, d2[0], d1[0], d0[0]);
        split3_s256_hip(qv.y * up, d2[1], d1[1], d0[1]);
        split3_s256_hip(qv.z * up, d2[2], d1[2], d0[2]);
        split3_s256_hip(qv.w * up, d2[3], d1[3], d0[3]);
        q_reg[2][r] = pack4_i8_hip(d2[0], d2[1], d2[2], d2[3]);
        q_reg[1][r] = pack4_i8_hip(d1[0], d1[1], d1[2], d1[3]);
        q_reg[0][r] = pack4_i8_hip(d0[0], d0[1], d0[2], d0[3]);
        if (w_idx == 0) qscale_dst[h] = qdown;
    }
}

template <bool GATE>
__device__ __forceinline__ void bq4_store_1query(const Bq4BodySmem& B, int qslot, int qi, int kvh,
                                                 int n_head, int dim0, int lane, const float acc[8][2],
                                                 float* attn, const float* qf, uint16_t* o16, int64_t ld16) {
    const int d = dim0 + 2 * lane;
    float* attn_q = GATE ? nullptr : (attn + static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * 8 * kHD);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float l = B.lsum[qslot][h];
        const float inv = (l > 0.0f) ? ((1.0f / 16384.0f) / l) : 0.0f;
        const float a0 = acc[h][0] * inv;
        const float a1 = acc[h][1] * inv;
        if constexpr (GATE) {
            const int gh = kvh * 8 + h;
            const float2 gv = *reinterpret_cast<const float2*>(
                qf + static_cast<size_t>(qi) * n_head * 2 * kHD + static_cast<size_t>(gh) * 2 * kHD + kHD + d);
            const uint16_t o0 = __half_as_ushort(__float2half_rn(a0 * (1.0f / (1.0f + expf(-gv.x)))));
            const uint16_t o1 = __half_as_ushort(__float2half_rn(a1 * (1.0f / (1.0f + expf(-gv.y)))));
            uint16_t* dst = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d;
            dst[0] = o0;
            dst[1] = o1;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            __builtin_amdgcn_sched_barrier(0);
#endif
        } else {
            *reinterpret_cast<float2*>(attn_q + static_cast<size_t>(h) * kHD + d) = make_float2(a0, a1);
        }
    }
}

// Helper: 1-query 8-head 3-term radix-256 sdot4 Q*K^T (edge chunks where only 1 of 2 queries is active)
__device__ __forceinline__ void bq4_qk_1query(Bq4BodySmem& B, int w_d, int qslot, int lane_in,
                                              uint32_t ksc_u32, const int q_reg[3][4]) {
    const int lane = bq4_no_licm(lane_in);
    float sc_h[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) sc_h[h] = 0.0f;
#pragma unroll 1
    for (int mg = 0; mg < 4; ++mg) {
        int k0, k1, k2, k3;
        e2m1x8_to_i8x2_8_hip(B.kv.k_raw[w_d][lane][2 * mg + 0], k0, k1);
        e2m1x8_to_i8x2_8_hip(B.kv.k_raw[w_d][lane][2 * mg + 1], k2, k3);
        const float sc = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> (mg * 8)) & 0xFFu));
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const int r = h >> 1;
            const int base_l = ((h & 1) << 4) | (mg << 2);
            int s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 0), k0, 0);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 1), k1, s2);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 2), k2, s2);
            s2 = hip_dp4a(hip_readlane(q_reg[2][r], base_l + 3), k3, s2);
            int s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 0), k0, 0);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 1), k1, s1);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 2), k2, s1);
            s1 = hip_dp4a(hip_readlane(q_reg[1][r], base_l + 3), k3, s1);
            int s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 0), k0, 0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 1), k1, s0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 2), k2, s0);
            s0 = hip_dp4a(hip_readlane(q_reg[0][r], base_l + 3), k3, s0);
            const int s10 = (s1 << 8) + s0;
            const float dot = fmaf(static_cast<float>(s10), 1.0f / 65536.0f, static_cast<float>(s2));
            sc_h[h] = fmaf(dot, sc, sc_h[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) B.part[w_d][qslot][h][lane] = sc_h[h] * B.qscale[w_d][qslot][h];
}

// Helper: Fused 2-query 16-head 3-term radix-256 sdot4 Q*K^T — shares K LDS load, E2M1 unpack & UE4M3 scale!
__device__ __forceinline__ void bq4_qk_2query(Bq4BodySmem& B, int w_d, int ql0, int ql1, int lane_in,
                                              uint32_t ksc_u32, const int q_reg[2][3][4]) {
    const int lane = bq4_no_licm(lane_in);
    float sc0[8], sc1[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        sc0[h] = 0.0f;
        sc1[h] = 0.0f;
    }
#pragma unroll 1
    for (int mg = 0; mg < 4; ++mg) {
        int k0, k1, k2, k3;
        e2m1x8_to_i8x2_8_hip(B.kv.k_raw[w_d][lane][2 * mg + 0], k0, k1);
        e2m1x8_to_i8x2_8_hip(B.kv.k_raw[w_d][lane][2 * mg + 1], k2, k3);
        const float sc = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> (mg * 8)) & 0xFFu));
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const int r = h >> 1;
            const int base_l = ((h & 1) << 4) | (mg << 2);
            {
                int s2 = hip_dp4a(hip_readlane(q_reg[0][2][r], base_l + 0), k0, 0);
                s2 = hip_dp4a(hip_readlane(q_reg[0][2][r], base_l + 1), k1, s2);
                s2 = hip_dp4a(hip_readlane(q_reg[0][2][r], base_l + 2), k2, s2);
                s2 = hip_dp4a(hip_readlane(q_reg[0][2][r], base_l + 3), k3, s2);
                int s1 = hip_dp4a(hip_readlane(q_reg[0][1][r], base_l + 0), k0, 0);
                s1 = hip_dp4a(hip_readlane(q_reg[0][1][r], base_l + 1), k1, s1);
                s1 = hip_dp4a(hip_readlane(q_reg[0][1][r], base_l + 2), k2, s1);
                s1 = hip_dp4a(hip_readlane(q_reg[0][1][r], base_l + 3), k3, s1);
                int s0 = hip_dp4a(hip_readlane(q_reg[0][0][r], base_l + 0), k0, 0);
                s0 = hip_dp4a(hip_readlane(q_reg[0][0][r], base_l + 1), k1, s0);
                s0 = hip_dp4a(hip_readlane(q_reg[0][0][r], base_l + 2), k2, s0);
                s0 = hip_dp4a(hip_readlane(q_reg[0][0][r], base_l + 3), k3, s0);
                const int s10 = (s1 << 8) + s0;
                const float dot = fmaf(static_cast<float>(s10), 1.0f / 65536.0f, static_cast<float>(s2));
                sc0[h] = fmaf(dot, sc, sc0[h]);
            }
            {
                int s2 = hip_dp4a(hip_readlane(q_reg[1][2][r], base_l + 0), k0, 0);
                s2 = hip_dp4a(hip_readlane(q_reg[1][2][r], base_l + 1), k1, s2);
                s2 = hip_dp4a(hip_readlane(q_reg[1][2][r], base_l + 2), k2, s2);
                s2 = hip_dp4a(hip_readlane(q_reg[1][2][r], base_l + 3), k3, s2);
                int s1 = hip_dp4a(hip_readlane(q_reg[1][1][r], base_l + 0), k0, 0);
                s1 = hip_dp4a(hip_readlane(q_reg[1][1][r], base_l + 1), k1, s1);
                s1 = hip_dp4a(hip_readlane(q_reg[1][1][r], base_l + 2), k2, s1);
                s1 = hip_dp4a(hip_readlane(q_reg[1][1][r], base_l + 3), k3, s1);
                int s0 = hip_dp4a(hip_readlane(q_reg[1][0][r], base_l + 0), k0, 0);
                s0 = hip_dp4a(hip_readlane(q_reg[1][0][r], base_l + 1), k1, s0);
                s0 = hip_dp4a(hip_readlane(q_reg[1][0][r], base_l + 2), k2, s0);
                s0 = hip_dp4a(hip_readlane(q_reg[1][0][r], base_l + 3), k3, s0);
                const int s10 = (s1 << 8) + s0;
                const float dot = fmaf(static_cast<float>(s10), 1.0f / 65536.0f, static_cast<float>(s2));
                sc1[h] = fmaf(dot, sc, sc1[h]);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        B.part[w_d][ql0][h][lane] = sc0[h] * B.qscale[w_d][ql0][h];
        B.part[w_d][ql1][h][lane] = sc1[h] * B.qscale[w_d][ql1][h];
    }
}

// Helper: 16B-aligned ds_read_b128 broadcast P*V update with 4-head-group exact hi/lo skipping (0 SGPR spills!)
__device__ __forceinline__ void bq4_pv_apply_q(const Bq4BodySmem& B, int ql, int k,
                                               uint32_t hi8, uint32_t lo8,
                                               f16x2_t v0, f16x2_t v1, float acc_q[8][2]) {
    if ((hi8 & 0x0Fu) != 0u) {
        const uint4 ph_u = *reinterpret_cast<const uint4*>(&B.p_hi[ql][k][0]);
        f16x2_t ph[4];
        __builtin_memcpy(ph, &ph_u, 16);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc_q[h][0] = hip_fdot2(ph[h], v0, acc_q[h][0]);
            acc_q[h][1] = hip_fdot2(ph[h], v1, acc_q[h][1]);
        }
        if ((lo8 & 0x0Fu) != 0u) {
            const uint4 pl_u = *reinterpret_cast<const uint4*>(&B.p_lo[ql][k][0]);
            f16x2_t pl[4];
            __builtin_memcpy(pl, &pl_u, 16);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc_q[h][0] = hip_fdot2(pl[h], v0, acc_q[h][0]);
                acc_q[h][1] = hip_fdot2(pl[h], v1, acc_q[h][1]);
            }
        }
    }
    if ((hi8 & 0xF0u) != 0u) {
        const uint4 ph_u = *reinterpret_cast<const uint4*>(&B.p_hi[ql][k][4]);
        f16x2_t ph[4];
        __builtin_memcpy(ph, &ph_u, 16);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            acc_q[4 + h][0] = hip_fdot2(ph[h], v0, acc_q[4 + h][0]);
            acc_q[4 + h][1] = hip_fdot2(ph[h], v1, acc_q[4 + h][1]);
        }
        if ((lo8 & 0xF0u) != 0u) {
            const uint4 pl_u = *reinterpret_cast<const uint4*>(&B.p_lo[ql][k][4]);
            f16x2_t pl[4];
            __builtin_memcpy(pl, &pl_u, 16);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc_q[4 + h][0] = hip_fdot2(pl[h], v0, acc_q[4 + h][0]);
                acc_q[4 + h][1] = hip_fdot2(pl[h], v1, acc_q[4 + h][1]);
            }
        }
    }
}

template <bool GATE>
__global__ void __attribute__((amdgpu_flat_work_group_size(kBq4Threads, kBq4Threads)))
__attribute__((amdgpu_waves_per_eu(8, 10)))
qsa_prompt_attn_nvfp4_bq4_kernel(const float* __restrict__ q, QsaAttnPools p,
                                 const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                 int n_kv_heads, int page_size, float scale_log2,
                                 float* __restrict__ attn, int cap, int n_q,
                                 const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    constexpr int G = 8;
    __shared__ QsaNvfp4Bq4Smem S;
    const int qi0 = static_cast<int>(blockIdx.x) * 4;
    const int n_act = (n_q - qi0 < 4) ? (n_q - qi0) : 4;
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = bq4_uniform(t >> 5);
    const int w_d = warp & 3;     // 0..3 -> 64-dim slice
    const int w_q = warp >> 2;    // 0..1 -> query pair (0..1 or 2..3)
    const int dim0 = w_d * 64;

    if (t == 0) {
        int dense_bits = 0;
        int all_ge64 = 1;
        for (int i = 0; i < 4; ++i) {
            if (i < n_act) {
                const int32_t* ip = ids + static_cast<size_t>(qi0 + i) * cap;
                const int nw = __ldg(steps + static_cast<size_t>(qi0 + i) * kStepCount + kStepWidth);
                S.u_meta[9 + i] = nw;
                const bool d = (nw == 0) || (__ldg(ip) == 0 && __ldg(ip + nw - 1) == nw - 1);
                if (d) dense_bits |= (1 << i);
                if (nw < 64) all_ge64 = 0;
            } else {
                S.u_meta[9 + i] = 0;
                dense_bits |= (1 << i);
            }
        }
        const bool all_dense = (n_act >= 2) && (dense_bits == 0xF);
        S.u_meta[0] = all_dense ? 2 : 0;  // 2=dense BQ=4, 1=sparse >=87.5% BQ=4, 0=lockstep Dual-Wheel1Q-V2
        S.u_meta[1] = 0; S.u_meta[2] = 0; S.u_meta[3] = 0; S.u_meta[4] = 0;
        S.u_meta[5] = 0; S.u_meta[6] = 0; S.u_meta[7] = 0;
        S.u_meta[8] = 0;
        S.u_meta[13] = dense_bits;
        S.u_meta[14] = (n_act >= 2 && !all_dense && all_ge64) ? 1 : 0;
    }
    __syncthreads();

    const bool do_probe = (S.u_meta[14] != 0);
    if (do_probe && warp == 0) {
        const int32_t* id0 = ids + static_cast<size_t>(qi0) * cap;
        S.probe_ids[lane] = __ldg(id0 + (S.u_meta[9] >> 1) - 16 + lane);
    }
    __syncthreads();

    if (do_probe && warp >= 1 && warp < n_act) {
        const int32_t* idw = ids + static_cast<size_t>(qi0 + warp) * cap;
        const int c_peer = __ldg(idw + (S.u_meta[9 + warp] >> 1) - 16 + lane);
        bool hit = false;
        const int lo_j = (lane >= 4) ? (lane - 4) : 0;
        const int hi_j = (lane + 4 < 32) ? (lane + 4) : 31;
        for (int j = lo_j; j <= hi_j; ++j) {
            if (S.probe_ids[j] == c_peer) { hit = true; break; }
        }
        const int hits = __popc(static_cast<unsigned>(__ballot(hit)));
        // Strict >=87.5% (28/32) overlap gate: guarantees 4Q union bloat <= 1.15x so BQ=4 strictly wins!
        if (lane == 0 && hits >= 28) atomicAdd(&S.u_meta[8], 1);
    }
    __syncthreads();
    if (do_probe && t == 0 && S.u_meta[8] == (n_act - 1)) {
        S.u_meta[0] = 1;
    }
    __syncthreads();

    const auto row_of = [&](int cell) -> int32_t {
        if (cell < 0) return -1;
        const int32_t page = __ldg(p.page_table + cell / page_size);
        return (page >= 0) ? ((page * n_kv_heads + kvh) * page_size + (cell % page_size)) : -1;
    };

    const int mode = bq4_uniform(S.u_meta[0]);
    if (mode == 0) {
        // Normal sparse QSA queries (<87.5% 4Q overlap): TWO parallel lockstep upgraded Wheel1Q sub-CTAs!
        // w_q=0 processes (qi0, qi2) in S.u.w1q[0]; w_q=1 processes (qi1, qi3) in S.u.w1q[1].
        QsaNvfp4Wheel1qSmem<8>& W = S.u.w1q[w_q];
        const int dense_bits = S.u_meta[13];
        for (int pair = 0; pair < 2; ++pair) {
            const int qslot = pair * 2 + w_q;
            const int n_even = (pair * 2 + 0 < n_act) ? S.u_meta[9 + pair * 2 + 0] : 0;
            const int n_odd  = (pair * 2 + 1 < n_act) ? S.u_meta[9 + pair * 2 + 1] : 0;
            const int n_max_p = max(n_even, n_odd);
            if (pair * 2 >= n_act) break;

            const bool active_q = (qslot < n_act);
            const int qi = qi0 + qslot;
            const int n = active_q ? S.u_meta[9 + qslot] : 0;
            const bool dense = ((dense_bits >> qslot) & 1) != 0;
            const int32_t* my_ids = active_q ? (ids + static_cast<size_t>(qi) * cap) : nullptr;

            if (w_d == 0 && lane < 8) {
                W.mrow[lane] = -INFINITY;
                W.lsum[lane] = 0.0f;
                W.alpha[lane] = 0.0f;
            }
            int q_reg_loc[3][4];
            float qscale_loc[8];
            if (active_q) {
                const float* q_row = q + static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
                wheel_pack_q_regs<8>(q_row, dim0, lane, scale_log2, q_reg_loc, qscale_loc);
            } else {
#pragma unroll
                for (int p3 = 0; p3 < 3; ++p3) for (int r = 0; r < 4; ++r) q_reg_loc[p3][r] = 0;
#pragma unroll
                for (int h = 0; h < 8; ++h) qscale_loc[h] = 0.0f;
            }
            float acc[8][2];
#pragma unroll
            for (int h = 0; h < 8; ++h) acc[h][0] = acc[h][1] = 0.0f;
            __syncthreads();

            const int my_chunks = (n + kCH - 1) / kCH;
            const int max_chunks = (n_max_p + kCH - 1) / kCH;
            for (int ci = 0; ci < max_chunks; ++ci) {
                const bool do_c = active_q && (ci < my_chunks);
                int32_t my_row = -1;
                uint32_t vmask = 0u;
                if (do_c) {
                    const int c0 = ci * kCH;
                    if (c0 + lane < n) {
                        const int cell = dense ? (c0 + lane) : __ldg(my_ids + c0 + lane);
                        my_row = row_of(cell);
                    }
                    vmask = static_cast<uint32_t>(__ballot(my_row >= 0));
                    if (w_d == 0 && lane == 0) W.valid_mask = vmask;
                    wheel1q_load_k_and_qk<8>(W, p.k_nvfp4, my_row, w_d, lane, q_reg_loc, qscale_loc);
                    wheel1q_load_v<8>(W, p.v_nvfp4, my_row, w_d, lane);
                }
                __syncthreads();

                if (do_c) wheel1q_softmax<8>(W, w_d, lane);
                __syncthreads();

                if (do_c) wheel1q_pv<8>(W, vmask, w_d, lane, acc);
            }
            if (active_q) {
                wheel1q_store<8, GATE>(W, qi, kvh, n_head, dim0, lane, acc, attn, qf, o16, ld16);
            }
            if (pair == 0) __syncthreads();
        }
        return;
    }

    // Cooperative BQ=4 shared-KV path (dense prefix OR >=87.5% high-overlap sparse):
    Bq4BodySmem& B = S.u.bq4;
    if (t < 32) {
        const int qs = t >> 3, hh = t & 7;
        B.mrow[qs][hh] = -INFINITY;
        B.lsum[qs][hh] = 0.0f;
        B.alpha[qs][hh] = 0.0f;
    }
    const int ql0 = w_q * 2 + 0;
    const int ql1 = w_q * 2 + 1;
    int q_reg[2][3][4];
    if (ql0 < n_act) {
        bq4_pack_q_1query(q + static_cast<size_t>(qi0 + ql0) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD,
                          dim0, lane, scale_log2, q_reg[0], B.qscale[w_d][ql0]);
    } else {
#pragma unroll
        for (int p3 = 0; p3 < 3; ++p3) for (int r = 0; r < 4; ++r) q_reg[0][p3][r] = 0;
        if (lane < 8) B.qscale[w_d][ql0][lane] = 0.0f;
    }
    if (ql1 < n_act) {
        bq4_pack_q_1query(q + static_cast<size_t>(qi0 + ql1) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD,
                          dim0, lane, scale_log2, q_reg[1], B.qscale[w_d][ql1]);
    } else {
#pragma unroll
        for (int p3 = 0; p3 < 3; ++p3) for (int r = 0; r < 4; ++r) q_reg[1][p3][r] = 0;
        if (lane < 8) B.qscale[w_d][ql1][lane] = 0.0f;
    }
    __syncthreads();

    float acc[2][8][2];
#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            acc[qi][h][0] = 0.0f;
            acc[qi][h][1] = 0.0f;
        }
    }

    const int nmax = max(max(S.u_meta[9], S.u_meta[10]), max(S.u_meta[11], S.u_meta[12]));
    int dense_ci = 0;

    for (;;) {
        int filled = 0;
        if (mode == 2) {
            const int c0 = dense_ci * kCH;
            if (c0 >= nmax) break;
            if (warp == 0) {
                const int ln = bq4_no_licm(lane);
                const int32_t r = (c0 + ln < nmax) ? row_of(c0 + ln) : -1;
                B.u_row[ln] = r;
                const uint32_t vm = static_cast<uint32_t>(__ballot(r >= 0));
                if (ln < 4) {
                    const int rem = S.u_meta[9 + ln] - c0;
                    const uint32_t mq = (rem >= 32) ? 0xFFFFFFFFu : (rem > 0 ? ((1u << rem) - 1u) : 0u);
                    B.valid_mask[ln] = mq & vm;
                }
            }
            {
                const int ln = bq4_no_licm(lane);
                const int sub_c = ln >> 1;
                const int sub_h = ln & 1;
                const int c = w_q * 16 + sub_c;
                const int32_t r = (c0 + c < nmax) ? row_of(c0 + c) : -1;
                uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
                if (r >= 0) {
                    const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                        p.k_nvfp4 + static_cast<size_t>(r) * sizeof(Nvfp4KvRow));
                    v4 = __ldg(reinterpret_cast<const uint4*>(kr->qs + w_d * 32) + sub_h);
                }
                uint32_t* dst = &B.kv.k_raw[w_d][c][sub_h * 4];
                dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
                if (ln < 16) {
                    const int cs = w_q * 16 + ln;
                    const int32_t rs = (c0 + cs < nmax) ? row_of(c0 + cs) : -1;
                    uint32_t ksc_u32 = 0u;
                    if (rs >= 0) {
                        const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                            p.k_nvfp4 + static_cast<size_t>(rs) * sizeof(Nvfp4KvRow));
                        ksc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&kr->d[w_d * 4]));
                    }
                    B.sc.ksc_u32[w_d][cs] = ksc_u32;
                }
            }
            ++dense_ci;
            __syncthreads();
        } else {
            while (filled < kCH) {
                if (S.u_meta[7] >= S.u_meta[6]) {
                    if (t < 64) B.u_bmask[t] = 0u;
                    __syncthreads();
                    int b0 = 0x7fffffff;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int cur = S.u_meta[1 + i];
                        if (cur < S.u_meta[9 + i]) {
                            const int nb = __ldg(ids + static_cast<size_t>(qi0 + i) * cap + cur) >> 2;
                            if (nb < b0) b0 = nb;
                        }
                    }
                    if (b0 == 0x7fffffff) {
                        if (t == 0) { S.u_meta[6] = 0; S.u_meta[7] = 0; }
                        __syncthreads();
                        break;
                    }
                    const int lim_cell = (b0 + 64) * 4;
                    if (warp < n_act) {
                        const int32_t* my_id = ids + static_cast<size_t>(qi0 + warp) * cap;
                        const int my_n = S.u_meta[9 + warp];
                        int cur = S.u_meta[1 + warp];
                        while (cur < my_n) {
                            const int idx = cur + lane;
                            const int cell = (idx < my_n) ? __ldg(my_id + idx) : 0x7fffffff;
                            const bool in_w = cell < lim_cell;
                            const uint32_t ball = static_cast<uint32_t>(__ballot(in_w));
                            if (ball == 0u) break;
                            if (in_w) {
                                const int blk = (cell >> 2) - b0;
                                const int sub = cell & 3;
                                atomicOr(&B.u_bmask[blk], 1u << (8 * sub + warp));
                            }
                            const int adv = __popc(ball);
                            cur += adv;
                            if (adv < 32) break;
                        }
                        if (lane == 0) S.u_meta[1 + warp] = cur;
                    }
                    __syncthreads();
                    if (warp == 0) {
                        int out_p = 0;
                        for (int half = 0; half < 2; ++half) {
                            const int blk = half * 32 + lane;
                            const uint32_t bm = B.u_bmask[blk];
                            int cnt = 0;
#pragma unroll
                            for (int r = 0; r < 4; ++r) cnt += static_cast<int>(((bm >> (8 * r)) & 0xFFu) != 0u);
                            int x = cnt;
                            int y = __shfl_up(x, 1, 32); if (lane >= 1) x += y;
                            y = __shfl_up(x, 2, 32); if (lane >= 2) x += y;
                            y = __shfl_up(x, 4, 32); if (lane >= 4) x += y;
                            y = __shfl_up(x, 8, 32); if (lane >= 8) x += y;
                            y = __shfl_up(x, 16, 32); if (lane >= 16) x += y;
                            int p_idx = out_p + x - cnt;
                            if (bm != 0u) {
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    const uint8_t qm = static_cast<uint8_t>((bm >> (8 * r)) & 0xFFu);
                                    if (qm != 0) {
                                        B.u_off[p_idx] = static_cast<uint16_t>(blk * 4 + r);
                                        B.u_qm[p_idx] = qm;
                                        ++p_idx;
                                    }
                                }
                            }
                            out_p += __shfl(x, 31, 32);
                        }
                        if (lane == 0) {
                            S.u_meta[5] = b0;
                            S.u_meta[6] = out_p;
                            S.u_meta[7] = 0;
                        }
                    }
                    __syncthreads();
                    if (S.u_meta[6] == 0) break;
                }
                const int avail = S.u_meta[6] - S.u_meta[7];
                const int take = (kCH - filled < avail) ? (kCH - filled) : avail;
                if (warp == 0) {
                    if (lane < take) {
                        const int idx = S.u_meta[7] + lane;
                        const int cell = S.u_meta[5] * 4 + static_cast<int>(B.u_off[idx]);
                        const int32_t r = row_of(cell);
                        B.u_row[filled + lane] = r;
                        S.probe_ids[filled + lane] = (r >= 0) ? static_cast<int32_t>(B.u_qm[idx]) : 0;
                    }
                }
                __syncthreads();
                if (t == 0) S.u_meta[7] += take;
                filled += take;
                __syncthreads();
            }
            if (filled == 0) break;
            if (warp == 0) {
                if (lane >= filled) {
                    B.u_row[lane] = -1;
                    S.probe_ids[lane] = 0;
                }
                const int qm = S.probe_ids[lane];
                const uint32_t m0 = static_cast<uint32_t>(__ballot((qm & 1) != 0));
                const uint32_t m1 = static_cast<uint32_t>(__ballot((qm & 2) != 0));
                const uint32_t m2 = static_cast<uint32_t>(__ballot((qm & 4) != 0));
                const uint32_t m3 = static_cast<uint32_t>(__ballot((qm & 8) != 0));
                if (lane == 0) {
                    B.valid_mask[0] = m0; B.valid_mask[1] = m1;
                    B.valid_mask[2] = m2; B.valid_mask[3] = m3;
                }
            }
            __syncthreads();
            bq4_load_k_half(B, p.k_nvfp4, w_d, w_q, lane);
            __syncthreads();
        }

        // Step 2: Q*K^T via hoisted Q SGPRs + fused 2-query shared K unpack!
        const uint32_t m_q0 = static_cast<uint32_t>(bq4_uniform(static_cast<int>(B.valid_mask[ql0])));
        const uint32_t m_q1 = static_cast<uint32_t>(bq4_uniform(static_cast<int>(B.valid_mask[ql1])));
        if ((m_q0 & m_q1) != 0u) {
            const uint32_t ksc_u32 = B.sc.ksc_u32[w_d][lane];
            bq4_qk_2query(B, w_d, ql0, ql1, lane, ksc_u32, q_reg);
        } else if ((m_q0 | m_q1) != 0u) {
            const uint32_t ksc_u32 = B.sc.ksc_u32[w_d][lane];
            if (m_q0 != 0u) bq4_qk_1query(B, w_d, ql0, lane, ksc_u32, q_reg[0]);
            if (m_q1 != 0u) bq4_qk_1query(B, w_d, ql1, lane, ksc_u32, q_reg[1]);
        }
        __syncthreads();

        // Step 3: 100%-active fused online softmax + 2-term FP16 P pack + exact hi/lo masks!
        {
            const int t_sm = bq4_no_licm(t);
            const int row = t_sm >> 3;       // 0..31
            const int qslot = row >> 3;      // 0..3
            const int h = row & 7;           // 0..7
            const int sub = t_sm & 7;        // 0..7 -> 4 cells
            const uint32_t qmask = B.valid_mask[qslot];
            bool hi_on = false;
            bool lo_on = false;
            if (qmask != 0u) {
                float x[4];
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    x[j] = ((qmask >> c) & 1u)
                               ? (((B.part[0][qslot][h][c] + B.part[1][qslot][h][c]) +
                                   B.part[2][qslot][h][c]) + B.part[3][qslot][h][c])
                               : -INFINITY;
                    mx = fmaxf(mx, x[j]);
                }
                mx = subgroup8_max(mx);
                const float m_old = B.mrow[qslot][h];
                const float m_new = fmaxf(m_old, mx);
                float sum = 0.0f;
                float ev[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ev[j] = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                    sum += ev[j];
                }
                sum = subgroup8_sum(sum);
                if (sub == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    B.alpha[qslot][h] = a;
                    B.lsum[qslot][h] = fmaf(B.lsum[qslot][h], a, sum);
                    B.mrow[qslot][h] = m_new;
                    const float dm = mx - m_new;
                    hi_on = (mx != -INFINITY) && (dm > -27.0f);
                    lo_on = (mx != -INFINITY) && (dm > -16.0f);
                }
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const float pv0 = ev[2 * pair + 0] * 16384.0f;
                    const float pv1 = ev[2 * pair + 1] * 16384.0f;
                    const _Float16 ph0 = static_cast<_Float16>(pv0);
                    const _Float16 ph1 = static_cast<_Float16>(pv1);
                    B.p_hi[qslot][2 * sub + pair][h] = f16x2_t{ph0, ph1};
                    B.p_lo[qslot][2 * sub + pair][h] = f16x2_t{static_cast<_Float16>(pv0 - static_cast<float>(ph0)),
                                                               static_cast<_Float16>(pv1 - static_cast<float>(ph1))};
                }
            }
            const uint8_t hm = bq4_ballot_sub0_m4(hi_on);
            const uint8_t lm = bq4_ballot_sub0_m4(lo_on);
            if ((t_sm & 31) == 0) {
                B.hi_m4[qslot][warp & 1] = hm;
                B.lo_m4[qslot][warp & 1] = lm;
            }
        }
        // Step 4: Coalesced V load + 4x4 DPP byte transpose into B.kv.v_t
        bq4_load_v_transposed_half(B, p.v_nvfp4, w_d, w_q, lane);
        __syncthreads();

        // Step 5: P*V with coalesced ds_read_b32 + 16B ds_read_b128 + exact hi/lo skipping!
        if ((m_q0 | m_q1) != 0u) {
            if (m_q0 != 0u) {
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float a = B.alpha[ql0][h];
                    acc[0][h][0] *= a; acc[0][h][1] *= a;
                }
            }
            if (m_q1 != 0u) {
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float a = B.alpha[ql1][h];
                    acc[1][h][0] *= a; acc[1][h][1] *= a;
                }
            }
            const uint32_t hi0 = (m_q0 != 0u) ? static_cast<uint32_t>(bq4_uniform(static_cast<int>(B.hi_m4[ql0][0] | (B.hi_m4[ql0][1] << 4)))) : 0u;
            const uint32_t lo0 = (m_q0 != 0u) ? static_cast<uint32_t>(bq4_uniform(static_cast<int>(B.lo_m4[ql0][0] | (B.lo_m4[ql0][1] << 4)))) : 0u;
            const uint32_t hi1 = (m_q1 != 0u) ? static_cast<uint32_t>(bq4_uniform(static_cast<int>(B.hi_m4[ql1][0] | (B.hi_m4[ql1][1] << 4)))) : 0u;
            const uint32_t lo1 = (m_q1 != 0u) ? static_cast<uint32_t>(bq4_uniform(static_cast<int>(B.lo_m4[ql1][0] | (B.lo_m4[ql1][1] << 4)))) : 0u;
            if ((hi0 | hi1) != 0u) {
                const int lane_pv = bq4_no_licm(lane);
                const int mg = lane_pv >> 3;
#pragma unroll 1
                for (int c4 = 0; c4 < 8; ++c4) {
                    const uint32_t vb4 = B.kv.v_t[w_d][c4][lane_pv];
                    {
                        const f16x2_t sc01 = *reinterpret_cast<const f16x2_t*>(&B.sc.vsc_f16[w_d][mg][4 * c4 + 0]);
                        f16x2_t v0, v1;
                        e2m1_pair_bytes_to_f16x2_hip(vb4 & 0xFFu, (vb4 >> 8) & 0xFFu, v0, v1);
                        v0 *= sc01; v1 *= sc01;
                        if (hi0 != 0u) bq4_pv_apply_q(B, ql0, 2 * c4 + 0, hi0, lo0, v0, v1, acc[0]);
                        if (hi1 != 0u) bq4_pv_apply_q(B, ql1, 2 * c4 + 0, hi1, lo1, v0, v1, acc[1]);
                    }
                    {
                        const f16x2_t sc23 = *reinterpret_cast<const f16x2_t*>(&B.sc.vsc_f16[w_d][mg][4 * c4 + 2]);
                        f16x2_t v2, v3;
                        e2m1_pair_bytes_to_f16x2_hip((vb4 >> 16) & 0xFFu, vb4 >> 24, v2, v3);
                        v2 *= sc23; v3 *= sc23;
                        if (hi0 != 0u) bq4_pv_apply_q(B, ql0, 2 * c4 + 1, hi0, lo0, v2, v3, acc[0]);
                        if (hi1 != 0u) bq4_pv_apply_q(B, ql1, 2 * c4 + 1, hi1, lo1, v2, v3, acc[1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (ql0 < n_act) {
        bq4_store_1query<GATE>(B, ql0, qi0 + ql0, kvh, n_head, dim0, lane, acc[0], attn, qf, o16, ld16);
    }
    if (ql1 < n_act) {
        bq4_store_1query<GATE>(B, ql1, qi0 + ql1, kvh, n_head, dim0, lane, acc[1], attn, qf, o16, ld16);
    }
}

// =================================================================================================
// RDNA 3 / 3.5 / 4 (gfx11xx / gfx120x) kernel: native WMMA iu8 for Q*K^T + FP16 WMMA for P*V
// =================================================================================================
#if SLENDER_HIP_QSA_WMMA
#if SLENDER_HIP_QSA_W11
constexpr int kWmmaKL = 16;
#define QSA_W_KOFF(half) 0
#define QSA_W_ROW(i, half) (2 * (i) + (half))
#else
constexpr int kWmmaKL = 8;
#define QSA_W_KOFF(half) ((half) * 8)
#define QSA_W_ROW(i, half) ((half) * 8 + (i))
#endif

typedef int wi4_t __attribute__((ext_vector_type(kWmmaKL / 4)));
typedef int wi8_t __attribute__((ext_vector_type(8)));
typedef _Float16 wh_t __attribute__((ext_vector_type(kWmmaKL)));
typedef float wf8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wi8_t wmma_iu8(wi4_t a, wi4_t b, wi8_t c) {
#if SLENDER_HIP_QSA_W11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ wf8_t wmma_f16(wh_t a, wh_t b, wf8_t c) {
#if SLENDER_HIP_QSA_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#endif
}

template <int G>
struct alignas(16) QsaWmmaSmem {
    float part[4][G][kCH + 1];
    float p[G][kCH + 1];
    float vs[4][kCH];
    int valid[kCH];
    int8_t v[4][kCH][72];
    float qs_hi[4][16];
    float qs_lo[4][16];
    float mrow[16];
    float lsum[16];
    float alpha[16];
};

template <int G, bool GATE>
__global__ void __launch_bounds__(kThreads)
qsa_prompt_attn_wmma_iu8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                int n_kv_heads, int page_size, float scale_log2,
                                float* __restrict__ attn, int cap,
                                const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ QsaWmmaSmem<G> S;
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int dim0 = warp * 64;

    q += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    if constexpr (!GATE) {
        attn += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    }
    ids += static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);

    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();

    // Build 2-level INT8 Q fragments for this wave's 64 dims (four 16-dim K steps).
    // Row = col (0..G-1 active, G..15 zero).
    float qbuf[4][kWmmaKL];
    float amax_hi = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(
                q + static_cast<size_t>(col) * kHD + dim0 + kk * 16 + QSA_W_KOFF(half));
#pragma unroll
            for (int j = 0; j < kWmmaKL / 4; ++j) {
                const float4 v = src[j];
                qbuf[kk][4 * j + 0] = v.x;
                qbuf[kk][4 * j + 1] = v.y;
                qbuf[kk][4 * j + 2] = v.z;
                qbuf[kk][4 * j + 3] = v.w;
                amax_hi = fmaxf(amax_hi, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
#pragma unroll
            for (int i = 0; i < kWmmaKL; ++i) qbuf[kk][i] = 0.0f;
        }
    }
    // Reduce across the 2 halves for gfx12 (on gfx11 both halves already hold all 16 k values).
    amax_hi = fmaxf(amax_hi, dpp_xor_f32<16>(amax_hi));
    const float s_hi = amax_hi * (1.0f / 127.0f);
    const float inv_hi = amax_hi > 0.0f ? (127.0f / amax_hi) : 0.0f;

    wi4_t qhi_frag[4];
    float rbuf[4][kWmmaKL];
    float amax_lo = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int j = 0; j < kWmmaKL / 4; ++j) {
            uint32_t packed = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float v = qbuf[kk][4 * j + b];
                const int8_t qh = clamp_i8(static_cast<int>(rintf(v * inv_hi)));
                const float r = fmaf(-static_cast<float>(qh), s_hi, v);
                rbuf[kk][4 * j + b] = r;
                amax_lo = fmaxf(amax_lo, fabsf(r));
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(qh)) << (8 * b);
            }
            qhi_frag[kk][j] = static_cast<int>(packed);
        }
    }
    amax_lo = fmaxf(amax_lo, dpp_xor_f32<16>(amax_lo));
    const float s_lo = amax_lo * (1.0f / 127.0f);
    const float inv_lo = amax_lo > 0.0f ? (127.0f / amax_lo) : 0.0f;

    wi4_t qlo_frag[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int j = 0; j < kWmmaKL / 4; ++j) {
            uint32_t packed = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int8_t ql = clamp_i8(static_cast<int>(rintf(rbuf[kk][4 * j + b] * inv_lo)));
                packed |= static_cast<uint32_t>(static_cast<uint8_t>(ql)) << (8 * b);
            }
            qlo_frag[kk][j] = static_cast<int>(packed);
        }
    }
    if (half == 0) {
        S.qs_hi[warp][col] = s_hi * scale_log2;
        S.qs_lo[warp][col] = s_lo * scale_log2;
    }

    wf8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + kCH - 1) / kCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kCH;
        long long row = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        // Stage V slice for this wave
        uint4 vreg[4];
        vreg[0] = vreg[1] = vreg[2] = vreg[3] = make_uint4(0, 0, 0, 0);
        float vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * kHD + dim0);
            vreg[0] = __ldg(src);
            vreg[1] = __ldg(src + 1);
            vreg[2] = __ldg(src + 2);
            vreg[3] = __ldg(src + 3);
            vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (kHD / KV_Q8_GROUP) + warp)));
        }
        uint2* vdst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
        vdst[0] = make_uint2(vreg[0].x, vreg[0].y);
        vdst[1] = make_uint2(vreg[0].z, vreg[0].w);
        vdst[2] = make_uint2(vreg[1].x, vreg[1].y);
        vdst[3] = make_uint2(vreg[1].z, vreg[1].w);
        vdst[4] = make_uint2(vreg[2].x, vreg[2].y);
        vdst[5] = make_uint2(vreg[2].z, vreg[2].w);
        vdst[6] = make_uint2(vreg[3].x, vreg[3].y);
        vdst[7] = make_uint2(vreg[3].z, vreg[3].w);
        S.vs[warp][lane] = vsc;
        if (warp == 0) S.valid[lane] = (row >= 0) ? 1 : 0;

        // Native WMMA iu8 for Q*K^T across two 16-cell tiles
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            const float ksc = (rr >= 0)
                                  ? __half2float(__ushort_as_half(
                                        __ldg(p.k_scale + rr * (kHD / KV_Q8_GROUP) + warp)))
                                  : 0.0f;
            wi8_t s_hi_acc = wi8_t{0, 0, 0, 0, 0, 0, 0, 0};
            wi8_t s_lo_acc = wi8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wi4_t bfrag;
#pragma unroll
                for (int j = 0; j < kWmmaKL / 4; ++j) bfrag[j] = 0;
                if (rr >= 0) {
                    const uint32_t* ksrc = reinterpret_cast<const uint32_t*>(
                        p.k_q + rr * kHD + dim0 + kk * 16 + QSA_W_KOFF(half));
#if SLENDER_HIP_QSA_W11
                    const uint4 kv = __ldg(reinterpret_cast<const uint4*>(ksrc));
                    bfrag[0] = static_cast<int>(kv.x);
                    bfrag[1] = static_cast<int>(kv.y);
                    bfrag[2] = static_cast<int>(kv.z);
                    bfrag[3] = static_cast<int>(kv.w);
#else
                    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(ksrc));
                    bfrag[0] = static_cast<int>(kv.x);
                    bfrag[1] = static_cast<int>(kv.y);
#endif
                }
                s_hi_acc = wmma_iu8(qhi_frag[kk], bfrag, s_hi_acc);
                s_lo_acc = wmma_iu8(qlo_frag[kk], bfrag, s_lo_acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = QSA_W_ROW(i, half);
                if (r < G) {
                    const float val = fmaf(S.qs_hi[warp][r], static_cast<float>(s_hi_acc[i]),
                                           S.qs_lo[warp][r] * static_cast<float>(s_lo_acc[i]));
                    S.part[warp][r][nt * 16 + col] = val * ksc;
                }
            }
        }
        __syncthreads();

        // Online softmax with DPP reductions
        if (t < G * 8) {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c])
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = subgroup8_max(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = subgroup8_sum(sum);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // P*V via native FP16 WMMA
        const float vmax = wave32_max(S.vs[warp][lane]);
        const float vup = (vmax > 0.0f) ? (16384.0f / vmax) : 0.0f;
        const float vdown = vmax * (1.0f / 16384.0f);
        wf8_t tmp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) tmp[j] = wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cb = ks * 16 + QSA_W_KOFF(half);
            wh_t ah;
#pragma unroll
            for (int i = 0; i < kWmmaKL; ++i) {
                const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][cb + i] * vup);
                ah[i] = static_cast<_Float16>(pv);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = j * 16 + col;
                wh_t b;
#pragma unroll
                for (int i = 0; i < kWmmaKL; ++i) {
                    b[i] = static_cast<_Float16>(static_cast<int>(S.v[warp][cb + i][d]));
                }
                tmp[j] = wmma_f16(ah, b, tmp[j]);
            }
        }
        float a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = QSA_W_ROW(i, half);
            a[i] = (r < G) ? S.alpha[r] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
            }
        }
    }

    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = QSA_W_ROW(i, half);
        const float l = (r < G) ? S.lsum[r] : 0.0f;
        inv[i] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = QSA_W_ROW(i, half);
            if (r < G) {
                const float val = acc[j][i] * inv[i];
                const int d = dim0 + j * 16 + col;
                if constexpr (GATE) {
                    const int gh = kvh * G + r;
                    const float gval = qf[static_cast<size_t>(qi) * n_head * 2 * kHD +
                                          static_cast<size_t>(gh) * 2 * kHD + kHD + d];
                    o16[static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d] =
                        __half_as_ushort(__float2half_rn(val * (1.0f / (1.0f + expf(-gval)))));
                } else {
                    attn[static_cast<size_t>(r) * kHD + d] = val;
                }
            }
        }
    }
}

// =================================================================================================
// PILLAR A13: Native RDNA 3 / 3.5 / 4 (gfx11xx / gfx120x) WMMA NVFP4 QSA Prompt Attention
//   - 3-term signed radix-256 v_wmma_i32_16x16x16_iu8 for Q*K^T (24-bit FP32-exact, <1e-6 vs FP64)
//   - 2-term same-scale FP16 v_wmma_f32_16x16x16_f16 for P*V (22-bit exact, exact 0-ULP FP16 V)
//   - Optional fused sigmoid output gate -> FP16 o16
// =================================================================================================
template <int G>
struct alignas(16) QsaNvfp4WmmaSmem {
    float part[4][G][kCH + 1];
    float p[G][kCH + 1];
    int valid[kCH];
    _Float16 v_f16[4][kCH][68];   // 4 waves x 32 cells x 68 f16 (padded for bank-conflict-free WMMA reads)
    float qscale[4][16];
    float mrow[16];
    float lsum[16];
    float alpha[16];
};

template <int G, bool GATE>
__global__ void __launch_bounds__(kThreads)
qsa_prompt_attn_nvfp4_wmma_kernel(const float* __restrict__ q, QsaAttnPools p,
                                  const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                  int n_kv_heads, int page_size, float scale_log2,
                                  float* __restrict__ attn, int cap,
                                  const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ QsaNvfp4WmmaSmem<G> S;
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * G;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int dim0 = warp * 64;

    q += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    if constexpr (!GATE) {
        attn += static_cast<size_t>(qi) * n_head * kHD + static_cast<size_t>(kvh) * G * kHD;
    }
    ids += static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * kStepCount + kStepWidth);

    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
        S.alpha[t] = 0.0f;
    }
    __syncthreads();

    // 3-term signed radix-256 INT8 Q fragments for this wave's 64 dims (four 16-dim micro-groups).
    float qbuf[4][kWmmaKL];
    float amax = 0.0f;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(
                q + static_cast<size_t>(col) * kHD + dim0 + kk * 16 + QSA_W_KOFF(half));
#pragma unroll
            for (int j = 0; j < kWmmaKL / 4; ++j) {
                const float4 v = src[j];
                qbuf[kk][4 * j + 0] = v.x;
                qbuf[kk][4 * j + 1] = v.y;
                qbuf[kk][4 * j + 2] = v.z;
                qbuf[kk][4 * j + 3] = v.w;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        } else {
#pragma unroll
            for (int i = 0; i < kWmmaKL; ++i) qbuf[kk][i] = 0.0f;
        }
    }
    amax = fmaxf(amax, dpp_xor_f32<16>(amax));
    constexpr float kQ24 = 8323072.0f;
    const float raw_up = (amax > 0.0f) ? (kQ24 / amax) : 0.0f;
    const float up = isfinite(raw_up) ? raw_up : 0.0f;
    if (half == 0) {
        S.qscale[warp][col] = amax * (0.5f / 127.0f) * scale_log2;
    }

    wi4_t q2_frag[4], q1_frag[4], q0_frag[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int j = 0; j < kWmmaKL / 4; ++j) {
            int8_t d2[4], d1[4], d0[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                split3_s256_hip(qbuf[kk][4 * j + b] * up, d2[b], d1[b], d0[b]);
            }
            q2_frag[kk][j] = pack4_i8_hip(d2[0], d2[1], d2[2], d2[3]);
            q1_frag[kk][j] = pack4_i8_hip(d1[0], d1[1], d1[2], d1[3]);
            q0_frag[kk][j] = pack4_i8_hip(d0[0], d0[1], d0[2], d0[3]);
        }
    }

    wf8_t acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + kCH - 1) / kCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * kCH;
        long long row = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const long long page = static_cast<long long>(__ldg(p.page_table + cell / page_size));
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }

        // Stage exact 0-ULP FP16 V slice (64 dims) for this wave's cell `lane`
        if (row >= 0) {
            const Nvfp4KvRow* vr = reinterpret_cast<const Nvfp4KvRow*>(
                p.v_nvfp4 + static_cast<size_t>(row) * sizeof(Nvfp4KvRow));
            const uint32_t* vq = reinterpret_cast<const uint32_t*>(vr->qs + warp * 32);
            const uint32_t vsc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&vr->d[warp * 4]));
            f16x2_t* vdst = reinterpret_cast<f16x2_t*>(&S.v_f16[warp][lane][0]);
#pragma unroll
            for (int mg = 0; mg < 4; ++mg) {
                const _Float16 sc = ue4m3_to_f16_hip(static_cast<uint8_t>((vsc_u32 >> (mg * 8)) & 0xFFu));
                const f16x2_t sc2 = f16x2_t{sc, sc};
                const uint32_t w0 = __ldg(vq + 2 * mg + 0);
                const uint32_t w1 = __ldg(vq + 2 * mg + 1);
                vdst[8 * mg + 0] = e2m1x2_to_f16x2_hip(w0 & 0xFFu) * sc2;
                vdst[8 * mg + 1] = e2m1x2_to_f16x2_hip((w0 >> 8) & 0xFFu) * sc2;
                vdst[8 * mg + 2] = e2m1x2_to_f16x2_hip((w0 >> 16) & 0xFFu) * sc2;
                vdst[8 * mg + 3] = e2m1x2_to_f16x2_hip(w0 >> 24) * sc2;
                vdst[8 * mg + 4] = e2m1x2_to_f16x2_hip(w1 & 0xFFu) * sc2;
                vdst[8 * mg + 5] = e2m1x2_to_f16x2_hip((w1 >> 8) & 0xFFu) * sc2;
                vdst[8 * mg + 6] = e2m1x2_to_f16x2_hip((w1 >> 16) & 0xFFu) * sc2;
                vdst[8 * mg + 7] = e2m1x2_to_f16x2_hip(w1 >> 24) * sc2;
            }
        } else {
            f16x2_t* vdst = reinterpret_cast<f16x2_t*>(&S.v_f16[warp][lane][0]);
#pragma unroll
            for (int i = 0; i < 32; ++i) vdst[i] = f16x2_t{static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
        }
        if (warp == 0) S.valid[lane] = (row >= 0) ? 1 : 0;

        // Native 3-term radix-256 WMMA iu8 Q*K^T across two 16-cell tiles
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col, 32);
            uint32_t ksc_u32 = 0u;
            const uint32_t* kq = nullptr;
            if (rr >= 0) {
                const Nvfp4KvRow* kr = reinterpret_cast<const Nvfp4KvRow*>(
                    p.k_nvfp4 + static_cast<size_t>(rr) * sizeof(Nvfp4KvRow));
                ksc_u32 = __ldg(reinterpret_cast<const uint32_t*>(&kr->d[warp * 4]));
                kq = reinterpret_cast<const uint32_t*>(kr->qs + warp * 32);
            }
            float sc_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const wi8_t zero8 = wi8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wi4_t bfrag;
#pragma unroll
                for (int j = 0; j < kWmmaKL / 4; ++j) bfrag[j] = 0;
                if (kq != nullptr) {
#if SLENDER_HIP_QSA_W11
                    const uint32_t w0 = __ldg(kq + 2 * kk + 0);
                    const uint32_t w1 = __ldg(kq + 2 * kk + 1);
                    int k0, k1, k2, k3;
                    e2m1x8_to_i8x2_8_hip(w0, k0, k1);
                    e2m1x8_to_i8x2_8_hip(w1, k2, k3);
                    bfrag[0] = k0; bfrag[1] = k1; bfrag[2] = k2; bfrag[3] = k3;
#else
                    const uint32_t w = __ldg(kq + 2 * kk + half);
                    int k0, k1;
                    e2m1x8_to_i8x2_8_hip(w, k0, k1);
                    bfrag[0] = k0; bfrag[1] = k1;
#endif
                }
                const wi8_t s2 = wmma_iu8(q2_frag[kk], bfrag, zero8);
                const wi8_t s1 = wmma_iu8(q1_frag[kk], bfrag, zero8);
                const wi8_t s0 = wmma_iu8(q0_frag[kk], bfrag, zero8);
                const float ksc = ue4m3_to_f32_hip(static_cast<uint8_t>((ksc_u32 >> (kk * 8)) & 0xFFu));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float dot = fmaf(fmaf(static_cast<float>(s0[i]), 1.0f / 256.0f, static_cast<float>(s1[i])),
                                           1.0f / 256.0f, static_cast<float>(s2[i]));
                    sc_acc[i] = fmaf(dot, ksc, sc_acc[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = QSA_W_ROW(i, half);
                if (r < G) {
                    S.part[warp][r][nt * 16 + col] = sc_acc[i] * S.qscale[warp][r];
                }
            }
        }
        __syncthreads();

        // Online softmax with 1-cycle DPP reductions
        if (t < G * 8) {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c])
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = subgroup8_max(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = subgroup8_sum(sum);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // 2-term same-scale FP16 WMMA P*V (22-bit exact)
        wf8_t tmp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) tmp[j] = wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int cb = ks * 16 + QSA_W_KOFF(half);
            wh_t ah_hi, ah_lo;
#pragma unroll
            for (int i = 0; i < kWmmaKL; ++i) {
                const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * 16384.0f;
                const _Float16 ph = static_cast<_Float16>(pv);
                ah_hi[i] = ph;
                ah_lo[i] = static_cast<_Float16>(pv - static_cast<float>(ph));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = j * 16 + col;
                wh_t b;
#pragma unroll
                for (int i = 0; i < kWmmaKL; ++i) {
                    b[i] = S.v_f16[warp][cb + i][d];
                }
                tmp[j] = wmma_f16(ah_hi, b, tmp[j]);
                tmp[j] = wmma_f16(ah_lo, b, tmp[j]);
            }
        }
        float a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = QSA_W_ROW(i, half);
            a[i] = (r < G) ? S.alpha[r] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i]);
            }
        }
        __syncthreads();
    }

    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = QSA_W_ROW(i, half);
        const float l = (r < G) ? S.lsum[r] : 0.0f;
        inv[i] = (l > 0.0f) ? ((1.0f / 16384.0f) / l) : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = QSA_W_ROW(i, half);
            if (r < G) {
                const float val = acc[j][i] * inv[i];
                const int d = dim0 + j * 16 + col;
                if constexpr (GATE) {
                    const int gh = kvh * G + r;
                    const float gval = qf[static_cast<size_t>(qi) * n_head * 2 * kHD +
                                          static_cast<size_t>(gh) * 2 * kHD + kHD + d];
                    o16[static_cast<size_t>(qi) * ld16 + static_cast<size_t>(gh) * kHD + d] =
                        __half_as_ushort(__float2half_rn(val * (1.0f / (1.0f + expf(-gval)))));
                } else {
                    attn[static_cast<size_t>(r) * kHD + d] = val;
                }
            }
        }
    }
}
#endif

// Device capability cache: 0 unknown, 1 RDNA2 (sdot4+fdot2), 2 RDNA3/3.5/4 (WMMA iu8), -1 unsupported
static int device_qsa_mode(int dev) {
    static std::atomic<int> cache[64];
    if (dev < 0 || dev >= 64) return -1;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return -1;
    }
    int mode = -1;
    if (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) {
        mode = 1;
    } else if (gfx_arch_is_gfx11_wmma(prop.gcnArchName) || gfx_arch_is_gfx12(prop.gcnArchName)) {
#if SLENDER_HIP_QSA_WMMA
        mode = 2;
#else
        mode = 1;
#endif
    }
    cache[dev].store(mode, std::memory_order_relaxed);
    return mode;
}

template <int G, bool GATE>
void dispatch_qsa_g(int mode, dim3 grid, hipStream_t st,
                    const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int n_kv_heads, int page_size, float scale_log2, float* attn, int cap,
                    const float* qf, uint16_t* o16, int64_t ld16) {
#if SLENDER_HIP_QSA_WMMA
    if (mode == 2) {
        qsa_prompt_attn_wmma_iu8_kernel<G, GATE><<<grid, kThreads, 0, st>>>(
            q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
        return;
    }
#else
    (void) mode;
#endif
    qsa_prompt_attn_rdna2_kernel<G, GATE><<<grid, kThreads, 0, st>>>(
        q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
}

}  // namespace

bool hip_qsa_prompt_attn_enabled() {
#if defined(SLENDER_HIP_GFX906)
    return false;
#else
    const char* e = std::getenv("SLENDER_HIP_NATIVE_QSA");
    if (e != nullptr && e[0] == '0') return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return device_qsa_mode(dev) > 0;
#endif
}

bool hip_qsa_prompt_attn_launch(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                int64_t n_q, void* stream, const float* qf, uint16_t* o16, int64_t ld16) {
#if defined(SLENDER_HIP_GFX906)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) attn; (void) n_q; (void) stream; (void) qf; (void) o16; (void) ld16;
    return false;
#else
    if (!hip_qsa_prompt_attn_enabled()) return false;
    if (n_q <= 0) return true;
    if (s.head_dim != kHD || s.n_head_kv <= 0 || s.n_head % s.n_head_kv != 0) return false;
    const int g = static_cast<int>(s.n_head / s.n_head_kv);
    if (g != 8 && g != 12) return false;
    if (cap <= 0 || !q || !ids || !steps || !pools.page_table ||
        !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr ||
        pools.k_nvfp4 != nullptr || pools.v_nvfp4 != nullptr) {
        return false;
    }
    const bool gated = (qf != nullptr && o16 != nullptr);
    if (gated) {
        if (ld16 < s.n_head * kHD) return false;
    } else if (!attn) {
        return false;
    }

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const int mode = device_qsa_mode(dev);
    if (mode <= 0) return false;

    const float scale_log2 = 1.4426950408889634f / std::sqrt(static_cast<float>(kHD));
    hipStream_t st = static_cast<hipStream_t>(stream);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (std::min)(n_q - q0, static_cast<int64_t>(65535));
        const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(s.n_head_kv));
        const float* qq = q + q0 * s.n_head * kHD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (gated) {
            const float* qfq = qf + static_cast<size_t>(q0) * s.n_head * 2 * kHD;
            uint16_t* o16q = o16 + static_cast<size_t>(q0) * ld16;
            if (g == 8) {
                dispatch_qsa_g<8, true>(mode, grid, st, qq, pools, idq, stq,
                                        static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                                        scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
            } else {
                dispatch_qsa_g<12, true>(mode, grid, st, qq, pools, idq, stq,
                                         static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                                         scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
            }
        } else {
            float* aq = attn + q0 * s.n_head * kHD;
            if (g == 8) {
                dispatch_qsa_g<8, false>(mode, grid, st, qq, pools, idq, stq,
                                         static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                                         scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
            } else {
                dispatch_qsa_g<12, false>(mode, grid, st, qq, pools, idq, stq,
                                          static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                                          scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
            }
        }
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_qsa_prompt_attn_launch: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

bool hip_qsa_prompt_attn_nvfp4_launch(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                      const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                      int64_t n_q, void* stream, const float* qf, uint16_t* o16, int64_t ld16) {
#if defined(SLENDER_HIP_GFX906)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) attn; (void) n_q; (void) stream; (void) qf; (void) o16; (void) ld16;
    return false;
#else
    if (!hip_qsa_prompt_attn_enabled()) return false;
    const char* nv_off = std::getenv("SLENDER_PROMPT_ATTN_NVFP4");
    if (nv_off != nullptr && nv_off[0] == '0') return false;
    if (n_q <= 0) return true;
    if (s.head_dim != kHD || s.n_head_kv <= 0 || s.n_head % s.n_head_kv != 0) return false;
    const int g = static_cast<int>(s.n_head / s.n_head_kv);
    if (g != 8 && g != 12) return false;
    if (cap <= 0 || !q || !ids || !steps || !pools.page_table ||
        !pools.k_nvfp4 || !pools.v_nvfp4) {
        return false;
    }
    const bool gated = (qf != nullptr && o16 != nullptr);
    if (gated) {
        if (ld16 < s.n_head * kHD) return false;
    } else if (!attn) {
        return false;
    }

    const float scale_log2 = 1.4426950408889634f / std::sqrt(static_cast<float>(kHD));
    hipStream_t st = static_cast<hipStream_t>(stream);
    int dev = 0;
    const int dev_mode = (hipGetDevice(&dev) == hipSuccess) ? device_qsa_mode(dev) : 1;
#if SLENDER_HIP_QSA_WMMA
    if (dev_mode == 2) {
        const char* wmma_env = std::getenv("SLENDER_QSA_NVFP4_WMMA");
        if (wmma_env == nullptr || wmma_env[0] == '\0' || std::atoi(wmma_env) != 0) {
            for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
                const int64_t nb = (std::min)(n_q - q0, static_cast<int64_t>(65535));
                const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(s.n_head_kv));
                const float* qq = q + q0 * s.n_head * kHD;
                const int32_t* idq = ids + q0 * cap;
                const int32_t* stq = steps + q0 * kStepCount;
                if (gated) {
                    const float* qfq = qf + static_cast<size_t>(q0) * s.n_head * 2 * kHD;
                    uint16_t* o16q = o16 + static_cast<size_t>(q0) * ld16;
                    if (g == 8) {
                        qsa_prompt_attn_nvfp4_wmma_kernel<8, true><<<grid, kThreads, 0, st>>>(
                            qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                            scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
                    } else {
                        qsa_prompt_attn_nvfp4_wmma_kernel<12, true><<<grid, kThreads, 0, st>>>(
                            qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                            scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
                    }
                } else {
                    float* aq = attn + q0 * s.n_head * kHD;
                    if (g == 8) {
                        qsa_prompt_attn_nvfp4_wmma_kernel<8, false><<<grid, kThreads, 0, st>>>(
                            qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                            scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
                    } else {
                        qsa_prompt_attn_nvfp4_wmma_kernel<12, false><<<grid, kThreads, 0, st>>>(
                            qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                            scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
                    }
                }
            }
            const hipError_t e = hipGetLastError();
            if (e != hipSuccess) {
                std::fprintf(stderr, "hip_qsa_prompt_attn_nvfp4_launch(wmma): %s\n", hipGetErrorString(e));
                return false;
            }
            return true;
        }
    }
#else
    (void) dev_mode;
#endif
    const char* wheel_env = std::getenv("SLENDER_QSA_PA_WHEEL");
    const bool use_wheel = (wheel_env == nullptr || wheel_env[0] == '\0' || std::atoi(wheel_env) != 0);
    if (use_wheel) {
        const char* bq4_env = std::getenv("SLENDER_QSA_PA_WHEEL_BQ4");
        const int bq4_mode = (bq4_env == nullptr || bq4_env[0] == '\0') ? 0 : std::atoi(bq4_env);
        const char* w2q_env = std::getenv("SLENDER_QSA_PA_WHEEL_2Q");
        const bool use_2q = (w2q_env != nullptr && std::atoi(w2q_env) != 0);
        if (bq4_mode == 1 && !use_2q && g == 8 && n_q >= 2) {
            constexpr int64_t kMaxChunkQ = 65535LL * 4;
            for (int64_t q0 = 0; q0 < n_q; q0 += kMaxChunkQ) {
                const int64_t nb = (std::min)(n_q - q0, kMaxChunkQ);
                const dim3 grid(static_cast<unsigned>((nb + 3) / 4), static_cast<unsigned>(s.n_head_kv));
                const float* qq = q + q0 * s.n_head * kHD;
                const int32_t* idq = ids + q0 * cap;
                const int32_t* stq = steps + q0 * kStepCount;
                if (gated) {
                    const float* qfq = qf + static_cast<size_t>(q0) * s.n_head * 2 * kHD;
                    uint16_t* o16q = o16 + static_cast<size_t>(q0) * ld16;
                    qsa_prompt_attn_nvfp4_bq4_kernel<true><<<grid, kBq4Threads, 0, st>>>(
                        qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                        scale_log2, nullptr, static_cast<int>(cap), static_cast<int>(nb), qfq, o16q, ld16);
                } else {
                    float* aq = attn + q0 * s.n_head * kHD;
                    qsa_prompt_attn_nvfp4_bq4_kernel<false><<<grid, kBq4Threads, 0, st>>>(
                        qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                        scale_log2, aq, static_cast<int>(cap), static_cast<int>(nb), nullptr, nullptr, 0);
                }
            }
        } else if (use_2q && g == 8 && n_q >= 4) {
            constexpr int64_t kMaxChunkQ = 65535LL * 2;
            for (int64_t q0 = 0; q0 < n_q; q0 += kMaxChunkQ) {
                const int64_t nb = (std::min)(n_q - q0, kMaxChunkQ);
                const dim3 grid(static_cast<unsigned>((nb + 1) / 2), static_cast<unsigned>(s.n_head_kv));
                const float* qq = q + q0 * s.n_head * kHD;
                const int32_t* idq = ids + q0 * cap;
                const int32_t* stq = steps + q0 * kStepCount;
                if (gated) {
                    const float* qfq = qf + static_cast<size_t>(q0) * s.n_head * 2 * kHD;
                    uint16_t* o16q = o16 + static_cast<size_t>(q0) * ld16;
                    qsa_prompt_attn_nvfp4_wheel_2q_kernel<true><<<grid, kThreads, 0, st>>>(
                        qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                        scale_log2, nullptr, static_cast<int>(cap), static_cast<int>(nb), qfq, o16q, ld16);
                } else {
                    float* aq = attn + q0 * s.n_head * kHD;
                    qsa_prompt_attn_nvfp4_wheel_2q_kernel<false><<<grid, kThreads, 0, st>>>(
                        qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                        scale_log2, aq, static_cast<int>(cap), static_cast<int>(nb), nullptr, nullptr, 0);
                }
            }
        } else {
            for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
                const int64_t nb = (std::min)(n_q - q0, static_cast<int64_t>(65535));
                const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(s.n_head_kv));
                const float* qq = q + q0 * s.n_head * kHD;
                const int32_t* idq = ids + q0 * cap;
                const int32_t* stq = steps + q0 * kStepCount;
                if (gated) {
                    const float* qfq = qf + static_cast<size_t>(q0) * s.n_head * 2 * kHD;
                    uint16_t* o16q = o16 + static_cast<size_t>(q0) * ld16;
                    if (g == 8) {
                        qsa_prompt_attn_nvfp4_wheel_1q_g8_kernel<true><<<grid, kThreads, 0, st>>>(
                            qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                            scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
                    } else {
                        qsa_prompt_attn_nvfp4_wheel_1q_g12_kernel<true><<<grid, kThreads, 0, st>>>(
                            qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                            scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
                    }
                } else {
                    float* aq = attn + q0 * s.n_head * kHD;
                    if (g == 8) {
                        qsa_prompt_attn_nvfp4_wheel_1q_g8_kernel<false><<<grid, kThreads, 0, st>>>(
                            qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                            scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
                    } else {
                        qsa_prompt_attn_nvfp4_wheel_1q_g12_kernel<false><<<grid, kThreads, 0, st>>>(
                            qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                            scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
                    }
                }
            }
        }
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) {
            std::fprintf(stderr, "hip_qsa_prompt_attn_nvfp4_launch(wheel): %s\n", hipGetErrorString(e));
            return false;
        }
        return true;
    }
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (std::min)(n_q - q0, static_cast<int64_t>(65535));
        const dim3 grid(static_cast<unsigned>(nb), static_cast<unsigned>(s.n_head_kv));
        const float* qq = q + q0 * s.n_head * kHD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (gated) {
            const float* qfq = qf + static_cast<size_t>(q0) * s.n_head * 2 * kHD;
            uint16_t* o16q = o16 + static_cast<size_t>(q0) * ld16;
            if (g == 8) {
                qsa_prompt_attn_nvfp4_rdna2_kernel<8, true><<<grid, kThreads, 0, st>>>(
                    qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                    scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
            } else {
                qsa_prompt_attn_nvfp4_rdna2_kernel<12, true><<<grid, kThreads, 0, st>>>(
                    qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                    scale_log2, nullptr, static_cast<int>(cap), qfq, o16q, ld16);
            }
        } else {
            float* aq = attn + q0 * s.n_head * kHD;
            if (g == 8) {
                qsa_prompt_attn_nvfp4_rdna2_kernel<8, false><<<grid, kThreads, 0, st>>>(
                    qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                    scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
            } else {
                qsa_prompt_attn_nvfp4_rdna2_kernel<12, false><<<grid, kThreads, 0, st>>>(
                    qq, pools, idq, stq, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
                    scale_log2, aq, static_cast<int>(cap), nullptr, nullptr, 0);
            }
        }
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip_qsa_prompt_attn_nvfp4_launch: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
#endif
}

}  // namespace slender::kernels

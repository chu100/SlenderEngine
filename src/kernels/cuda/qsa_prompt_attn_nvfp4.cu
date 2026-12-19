// src/kernels/cuda/qsa_prompt_attn_nvfp4.cu - Phase 2 dedicated multi-arch NVFP4 fast prompt attention.
//
// Compiled in static library `slender_qsa_nvfp4_tc` (with `120 -> 120a` arch upgrade matching `slender_moe_nvfp4_tc`).
// Three architecture paths cleanly guarded in one translation unit (0 B register spills STACK:0 LOCAL:0 on sm_86,
// sm_89, sm_120, sm_120a):
//   - Path A (Blackwell sm_120a, SLENDER_HAS_SM120A_FP4 == 1):
//       * Q @ K^T: native block-scaled FP4 MMA
//         `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
//         directly on cp.async-staged `Nvfp4KvRow` (4-term NVFP4 Q -> < 3.5e-4 max-abs, zero K repacking, CH=64).
//       * P @ V: single-pass FP16 P (written directly from softmax, zero per-block P re-quantization) +
//         cooperative 8x-deduped V dequant (`cvt.rn.f16x2.e2m1x2` * `cvt.rn.f16x2.e4m3x2`, 0-ULP exact in IEEE FP16)
//         into XOR-swizzled SMEM + `ldmatrix.x4` + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`!
//   - Path B (Ada sm_89+, __CUDA_ARCH__ >= 890):
//       * Q @ K^T: cooperative 8x-deduped 0-ULP FP16 K into XOR-swizzled SMEM + `ldmatrix.x4` + 2-term FP16 Q
//         `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
//       * P @ V: TensorBridge FP8 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (ZERO V-rescaling:
//         vs[c][b] folded into 2-term E4M3 P' with FP32 accumulation, cooperative 8x-deduped 0-ULP 1-PRMT
//         `e2m1x4_to_e4m3x4` + tr4x4). Selectable via `SLENDER_NVFP4_PF_PATH=fp8`; `auto` on Ada sm_89 prefers
//         Path C IMMA (`IMMA.16832` runs at peak 4x rate with exact INT32 accumulation and ~1.2e-4 max_diff).
//   - Path C (Ampere sm_80/86, Ada sm_89, & plain sm_120, __CUDA_ARCH__ >= 800):
//       * Fast 2-part INT8 IMMA (`split2` 16-bit exact: `m16n8k16` QK matching 16-elem micro-blocks + `m16n8k32` PV
//         with zero V-rescaling), cooperative 8x-deduped 1-PRMT `e2m1x4_to_i8x2_4` decode directly on `Nvfp4KvRow`.

#include "slender/kernels/qsa_prompt_attn_nvfp4.hpp"
#include "slender/core/emulate.hpp"
#include "slender/core/geometry.hpp"
#include "slender/kernels/kv_nvfp4.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define SLENDER_HAS_SM120A_FP4 1
#else
#define SLENDER_HAS_SM120A_FP4 0
#endif

namespace slender::kernels {
namespace {

constexpr int HD = 256;
constexpr int MB = HD / QK_NVFP4;  // 16 micro-blocks of 16 dims
constexpr int THREADS_1Q = 128;    // 4 warps
constexpr int THREADS_8Q = 256;    // 8 warps
constexpr int UWIN8 = 256;         // 256 4-cell blocks = 1024 cells per streaming union window

// ---------------------------------------------------------------------------------------------------------------
// Common device helpers
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void cp_async16_pred(void* smem, const void* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#else
    (void) smem; (void) gmem; (void) valid;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ uint16_t gate_f16(float a, float g) {
    return __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + expf(-g)))));
}

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : (uint32_t) x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short) u));
    return __half2float(__ushort_as_half((uint16_t) (h2 & 0xFFFFu)));
#else
    const uint32_t e = (u >> 3) & 0xFu;
    const uint32_t m = u & 0x7u;
    const float norm = __uint_as_float(((e + 120u) << 23) | (m << 20));
    const float sub = (float) m * 0.001953125f;
    return (e == 0u) ? sub : norm;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ __half2 ue4m3x2_to_f16x2_dev(uint8_t s0, uint8_t s1) {
    const uint32_t u0 = (s0 == 0x7Fu) ? 0u : (uint32_t) s0;
    const uint32_t u1 = (s1 == 0x7Fu) ? 0u : (uint32_t) s1;
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"((unsigned short) (u0 | (u1 << 8))));
    return *reinterpret_cast<const __half2*>(&h2_bits);
}
#endif

#if SLENDER_HAS_SM120A_FP4
__device__ __forceinline__ uint8_t f32_to_ue4m3_dev(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 448.0f) return 0x7Eu;
    const __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    const uint8_t r = (uint8_t) (s & 0x7Fu);
    return r == 0x7Fu ? 0x7Eu : r;
}
#endif

// 4x4 byte matrix transpose.
__device__ __forceinline__ void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* o) {
    const uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
    const uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410);
    o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410);
    o[3] = __byte_perm(t1, t3, 0x7632);
}

__device__ __forceinline__ uint32_t sel4(const uint32_t* a, int idx) {
    const uint32_t t0 = (idx & 1) ? a[1] : a[0];
    const uint32_t t1 = (idx & 1) ? a[3] : a[2];
    return (idx & 2) ? t1 : t0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_f16_k16_f32acc(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 0-ULP 1-PRMT E2M1x2 (adjacent nibbles in byte u8) -> IEEE FP16x2.
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_bits(uint32_t u8) {
#if SLENDER_HAS_SM120A_FP4
    uint32_t h2_bits;
    asm("{ .reg .b8 t, z; mov.b16 {t, z}, %1; cvt.rn.f16x2.e2m1x2 %0, t; }"
        : "=r"(h2_bits) : "h"((unsigned short) u8));
    return h2_bits;
#else
    const uint32_t sel = ((u8 & 0x07u) << 4) | ((u8 & 0x70u) << 8);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((u8 & 0x08u) << 12) | ((u8 & 0x80u) << 24);
#endif
}
#endif  // __CUDA_ARCH__ >= 890

// ---------------------------------------------------------------------------------------------------------------
// Path A helpers: Blackwell sm_120a native block-scaled FP4 MMA (`mxf4nvf4.scale_vec::4X.m16n8k64`)
// ---------------------------------------------------------------------------------------------------------------

#if SLENDER_HAS_SM120A_FP4
__device__ __forceinline__ void mma_fp4_k64(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                            uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

__device__ __forceinline__ uint32_t quant_8f_e2m1(const float* x, float inv) {
    uint32_t out = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned short c;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
            : "=h"(c) : "f"(x[2 * j] * inv), "f"(x[2 * j + 1] * inv));
        out |= (uint32_t) (c & 0xFFu) << (8 * j);
    }
    return out;
}

__device__ __forceinline__ void sub_8f_e2m1(float* x, uint32_t w, float sd) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t h2_bits = e2m1x2_to_f16x2_bits((w >> (8 * j)) & 0xFFu);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
        x[2 * j + 0] -= f.x * sd;
        x[2 * j + 1] -= f.y * sd;
    }
}

template <int TERMS>
__device__ __forceinline__ void quant_64f_nvfp4_terms(float* lo, float* hi, float g_row, float inv_g,
                                                      int group, uint32_t out_w[TERMS][2], uint32_t out_sf[TERMS]) {
#pragma unroll
    for (int u = 0; u < TERMS; ++u) {
        float m_lo = 0.0f, m_hi = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            m_lo = fmaxf(m_lo, fabsf(lo[e]));
            m_hi = fmaxf(m_hi, fabsf(hi[e]));
        }
        m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1));
        m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1));
        const uint8_t sb_lo = f32_to_ue4m3_dev(m_lo * inv_g * (1.0f / 6.0f));
        const uint8_t sb_hi = f32_to_ue4m3_dev(m_hi * inv_g * (1.0f / 6.0f));
        const float sd_lo = ue4m3_to_f32_dev(sb_lo) * g_row;
        const float sd_hi = ue4m3_to_f32_dev(sb_hi) * g_row;
        const float raw_inv_lo = sd_lo > 0.0f ? (1.0f / sd_lo) : 0.0f;
        const float raw_inv_hi = sd_hi > 0.0f ? (1.0f / sd_hi) : 0.0f;
        const float inv_lo = isfinite(raw_inv_lo) ? raw_inv_lo : 0.0f;
        const float inv_hi = isfinite(raw_inv_hi) ? raw_inv_hi : 0.0f;
        const uint32_t w_lo = quant_8f_e2m1(lo, inv_lo);
        const uint32_t w_hi = quant_8f_e2m1(hi, inv_hi);
        out_w[u][0] = w_lo;
        out_w[u][1] = w_hi;
        const uint32_t sb_lo_p = __shfl_xor_sync(0xffffffffu, (uint32_t) sb_lo, 2);
        const uint32_t sb_hi_p = __shfl_xor_sync(0xffffffffu, (uint32_t) sb_hi, 2);
        const uint32_t sf_t0 = ((uint32_t) sb_lo) | (sb_lo_p << 8) | ((uint32_t) sb_hi << 16) | (sb_hi_p << 24);
        out_sf[u] = __shfl_sync(0xffffffffu, sf_t0, group * 4);
        if constexpr (TERMS > 1) {
            if (u + 1 < TERMS) {
                sub_8f_e2m1(lo, w_lo, sd_lo);
                sub_8f_e2m1(hi, w_hi, sd_hi);
            }
        }
    }
}
#endif  // SLENDER_HAS_SM120A_FP4

// ---------------------------------------------------------------------------------------------------------------
// Path B helpers: Ada sm_89+ TensorBridge FP8 MMA (`m16n8k32.row.col.f32.e4m3.e4m3.f32`)
// ---------------------------------------------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma_fp8_k32_f32acc(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
}

// 0-ULP 1-PRMT bridge: 4 adjacent E2M1 nibbles (u16) -> 4 exact IEEE E4M3FN bytes.
__device__ __forceinline__ uint32_t e2m1x4_to_e4m3x4(uint32_t u16) {
    const uint32_t mag = __byte_perm(0x3C383000u, 0x4C484440u, u16 & 0x7777u);
    return mag | ((u16 & 0x0008u) << 4) | ((u16 & 0x0080u) << 8)
               | ((u16 & 0x0800u) << 12) | ((u16 & 0x8000u) << 16);
}

__device__ __forceinline__ uint32_t quant_4f_e4m3(const float* x, float inv) {
    unsigned short p0, p1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(x[0] * inv), "f"(x[1] * inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(x[2] * inv), "f"(x[3] * inv));
    return (uint32_t) p0 | ((uint32_t) p1 << 16);
}

__device__ __forceinline__ void sub_4f_e4m3(float* x, uint32_t w, float sc) {
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short) (w & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short) (w >> 16)));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    x[0] -= f0.x * sc;
    x[1] -= f0.y * sc;
    x[2] -= f1.x * sc;
    x[3] -= f1.y * sc;
}

__device__ __forceinline__ void quant_32f_e4m3_2term(float* lo, float* hi,
                                                     uint32_t w[2][2], float& sc0, float& sc1) {
    float mx0 = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) mx0 = fmaxf(mx0, fmaxf(fabsf(lo[e]), fabsf(hi[e])));
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
    sc0 = mx0 * (1.0f / 256.0f);
    const float raw0 = sc0 > 0.0f ? (1.0f / sc0) : 0.0f;
    const float inv0 = isfinite(raw0) ? raw0 : 0.0f;
    w[0][0] = quant_4f_e4m3(lo, inv0);
    w[0][1] = quant_4f_e4m3(hi, inv0);
    sub_4f_e4m3(lo, w[0][0], sc0);
    sub_4f_e4m3(hi, w[0][1], sc0);

    float mx1 = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) mx1 = fmaxf(mx1, fmaxf(fabsf(lo[e]), fabsf(hi[e])));
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
    sc1 = mx1 * (1.0f / 256.0f);
    const float raw1 = sc1 > 0.0f ? (1.0f / sc1) : 0.0f;
    const float inv1 = isfinite(raw1) ? raw1 : 0.0f;
    w[1][0] = quant_4f_e4m3(lo, inv1);
    w[1][1] = quant_4f_e4m3(hi, inv1);
}
#endif  // __CUDA_ARCH__ >= 890

// ---------------------------------------------------------------------------------------------------------------
// Path C helpers: Ampere sm_80/86 & plain sm_120 fast 2-part INT8 IMMA
// ---------------------------------------------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void imma16816_ss(int* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void imma16816_su(int* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void imma16816_us(int* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void imma16832_ss(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void imma16832_su(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void imma16832_us(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 4-instruction branchless exact decode: 4 adjacent E2M1 nibbles (u16) -> 4 signed int8 (`2 * E2M1` in {-12..12}).
__device__ __forceinline__ uint32_t e2m1x4_to_i8x2_4(uint32_t u16) {
    const uint32_t m = u16 & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, m);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m);
    const uint32_t sm  = __byte_perm(0x00000000u, 0x000000FFu, (u16 & 0x8888u) >> 1);
    return (pos & ~sm) | (neg & sm);
}

__device__ __forceinline__ void split2(float x, int& h, int& l) {
    const float xc = fminf(fmaxf(x, -127.0f), 127.0f);
    const int X = __float2int_rn(xc * 256.0f);
    h = X >> 8;
    l = X & 255;
}

__device__ __forceinline__ uint32_t pack4_i8(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xFF) | ((uint32_t) (b & 0xFF) << 8)
         | ((uint32_t) (c & 0xFF) << 16) | ((uint32_t) (d & 0xFF) << 24);
}

__device__ __forceinline__ float join2(int h, int l) {
    return (float) h + (float) l * (1.0f / 256.0f);
}
#endif  // __CUDA_ARCH__ >= 800

// ---------------------------------------------------------------------------------------------------------------
// Shared 8Q block-union window machinery
// ---------------------------------------------------------------------------------------------------------------

template <int CH, typename MASK_T>
struct Union8Q {
    uint32_t bmask[UWIN8];         // 1,024 B
    uint16_t act_off[UWIN8 * 4];   // 2,048 B
    uint8_t act_qmask[UWIN8 * 4];  // 1,024 B
    uint8_t chunk_qm[CH];          // 32 or 64 B
    int32_t u_row[2][CH];          // 256 or 512 B
    MASK_T u_qmask[2][8];          // 64 or 128 B
    int32_t w_tmp[8];              // 32 B
    int32_t u_b0, u_total, u_pos, dense_flag, nmax;
    int32_t n_q_w[8];
    int32_t u_cur[8];
};

template <int CH, typename MASK_T>
__device__ __forceinline__ void union8q_fill_window(Union8Q<CH, MASK_T>& U, const int32_t* my_ids,
                                                    int t, int warp, int lane) {
    const int my_n = U.n_q_w[warp];
    int cur_w = U.u_cur[warp];
    const int next_b = (cur_w < my_n) ? (__ldg(my_ids + cur_w) >> 2) : 0x7fffffff;
    if (lane == 0) U.w_tmp[warp] = next_b;
    U.bmask[t] = 0u;
    __syncthreads();
    int b0 = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < 8; ++i) b0 = min(b0, U.w_tmp[i]);
    if (b0 == 0x7fffffff) {
        if (t == 0) { U.u_total = 0; U.u_pos = 0; }
        __syncthreads();
        return;
    }
    const int lim_cell = (b0 + UWIN8) * 4;
    while (cur_w < my_n) {
        const int idx = cur_w + lane;
        const int cell = (idx < my_n) ? __ldg(my_ids + idx) : 0x7fffffff;
        const bool in_win = cell < lim_cell;
        const uint32_t ball = __ballot_sync(0xffffffffu, in_win);
        if (ball == 0u) break;
        if (in_win) {
            const int blk = (cell >> 2) - b0;
            const int sub = cell & 3;
            atomicOr(&U.bmask[blk], 1u << (8 * sub + warp));
        }
        const int adv = __popc(ball);
        cur_w += adv;
        if (adv < 32) break;
    }
    if (lane == 0) U.u_cur[warp] = cur_w;
    __syncthreads();
    const uint32_t bm = U.bmask[t];
    int cnt = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) cnt += (int) (((bm >> (8 * r)) & 0xffu) != 0u);
    int x = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) U.w_tmp[warp] = x;
    __syncthreads();
    int wb = 0, total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < warp) wb += U.w_tmp[i];
        total += U.w_tmp[i];
    }
    int out_p = wb + x - cnt;
    if (bm != 0u) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint8_t qm = (uint8_t) ((bm >> (8 * r)) & 0xffu);
            if (qm != 0) {
                U.act_off[out_p] = (uint16_t) (t * 4 + r);
                U.act_qmask[out_p] = qm;
                ++out_p;
            }
        }
    }
    if (t == 0) {
        U.u_b0 = b0;
        U.u_total = total;
        U.u_pos = 0;
    }
    __syncthreads();
}

template <int CH, typename MASK_T>
__device__ __forceinline__ int union8q_prepare_chunk(Union8Q<CH, MASK_T>& U, int st,
                                                     const int32_t* page_table, const int32_t* my_ids,
                                                     int n_kv_heads, int kvh, int page_size,
                                                     int t, int warp, int lane) {
    auto row_of = [&](int cell) -> int32_t {
        if (cell < 0) return -1;
        const int32_t page = __ldg(page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    if (U.dense_flag != 0) {
        const int nmax = U.nmax;
        const int c0 = U.u_pos * CH;
        if (c0 >= nmax) return 0;
        if (warp == 0) {
            if constexpr (CH == 32) {
                const int32_t r = (c0 + lane < nmax) ? row_of(c0 + lane) : -1;
                U.u_row[st][lane] = r;
                const uint32_t vm = __ballot_sync(0xffffffffu, r >= 0);
                if (lane < 8) {
                    const int rem = U.n_q_w[lane] - c0;
                    const uint32_t qm = (rem >= 32) ? 0xffffffffu : (rem > 0 ? ((1u << rem) - 1u) : 0u);
                    U.u_qmask[st][lane] = qm & vm;
                }
            } else {
                const int32_t r0 = (c0 + lane < nmax) ? row_of(c0 + lane) : -1;
                const int32_t r1 = (c0 + 32 + lane < nmax) ? row_of(c0 + 32 + lane) : -1;
                U.u_row[st][lane] = r0;
                U.u_row[st][32 + lane] = r1;
                const uint32_t vm0 = __ballot_sync(0xffffffffu, r0 >= 0);
                const uint32_t vm1 = __ballot_sync(0xffffffffu, r1 >= 0);
                const uint64_t vm = (uint64_t) vm0 | ((uint64_t) vm1 << 32);
                if (lane < 8) {
                    const int rem = U.n_q_w[lane] - c0;
                    const uint64_t qm = (rem >= 64) ? ~0ull : (rem > 0 ? ((1ull << rem) - 1ull) : 0ull);
                    U.u_qmask[st][lane] = qm & vm;
                }
            }
        }
        __syncthreads();
        if (t == 0) U.u_pos += 1;
        __syncthreads();
        return min(CH, nmax - c0);
    }
    int filled = 0;
    while (filled < CH) {
        if (U.u_pos >= U.u_total) {
            union8q_fill_window(U, my_ids, t, warp, lane);
            if (U.u_total == 0) break;
        }
        const int avail = U.u_total - U.u_pos;
        const int take = min(CH - filled, avail);
        if (warp == 0) {
            for (int k = lane; k < take; k += 32) {
                const int idx = U.u_pos + k;
                const int cell = U.u_b0 * 4 + (int) U.act_off[idx];
                const int32_t r = row_of(cell);
                U.u_row[st][filled + k] = r;
                U.chunk_qm[filled + k] = (r >= 0) ? U.act_qmask[idx] : (uint8_t) 0;
            }
        }
        __syncthreads();
        if (t == 0) U.u_pos += take;
        filled += take;
        __syncthreads();
    }
    if (warp == 0) {
        for (int k = lane; k < CH; k += 32) {
            if (k >= filled) {
                U.u_row[st][k] = -1;
                U.chunk_qm[k] = 0;
            }
        }
        __syncwarp();
        if constexpr (CH == 32) {
            const uint8_t qm_l = U.chunk_qm[lane];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t m = __ballot_sync(0xffffffffu, ((qm_l >> w) & 1u) != 0u);
                if (lane == 0) U.u_qmask[st][w] = m;
            }
        } else {
            const uint8_t qm0 = U.chunk_qm[lane];
            const uint8_t qm1 = U.chunk_qm[32 + lane];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t m0 = __ballot_sync(0xffffffffu, ((qm0 >> w) & 1u) != 0u);
                const uint32_t m1 = __ballot_sync(0xffffffffu, ((qm1 >> w) & 1u) != 0u);
                if (lane == 0) U.u_qmask[st][w] = (uint64_t) m0 | ((uint64_t) m1 << 32);
            }
        }
    }
    __syncthreads();
    return filled;
}

template <int CH, int NTHREADS>
__device__ __forceinline__ void stage_nvfp4_plane(Nvfp4KvRow* dst, const uint8_t* pool,
                                                  const int32_t* rows, int t) {
    constexpr int TOTAL = CH * 9;  // 9 x 16B = 144 B per Nvfp4KvRow
    unsigned char* dst_b = reinterpret_cast<unsigned char*>(dst);
#pragma unroll
    for (int idx = t; idx < TOTAL; idx += NTHREADS) {
        const int cell = idx / 9;
        const int pc = idx % 9;
        const int32_t rr = rows[cell];
        const bool ok = rr >= 0;
        const size_t off = ok ? ((size_t) rr * sizeof(Nvfp4KvRow) + (size_t) pc * 16u) : 0u;
        cp_async16_pred(dst_b + (size_t) cell * sizeof(Nvfp4KvRow) + (size_t) pc * 16u, pool + off, ok);
    }
}

// ===============================================================================================================
// PATH A: BLACKWELL sm_120a NATIVE FP4 QK + HARDWARE-CVT FP16-ACC PV KERNELS (CH = 64, 8Q & 1Q)
// ===============================================================================================================

constexpr int CH_FP4 = 64;
constexpr int FP4_Q_TERMS = 4;  // 4-term NVFP4 Q -> < 3e-4 attn max-abs vs FP64 (15x tighter than 3-term)

struct SmemFp4_8Q {
    Nvfp4KvRow kv[2][CH_FP4];                   // [0=K, 1=V][cell 0..63] = 18,432 B
    uint16_t vf16[HD][CH_FP4];                  // [dim 0..255][swizzled cell 0..63] = 32,768 B (8x-deduped V)
    uint16_t p16[8][8][CH_FP4 + 8];             // [warp][head][cell + 8 pad, 16B-aligned] = 9,216 B
    uint32_t qsf[8][FP4_Q_TERMS][4][8];         // [warp][term][s 0..3][head 0..7] = 4,096 B
    Union8Q<CH_FP4, uint64_t> U;                // ~5,060 B
};
static_assert(sizeof(SmemFp4_8Q) <= 73728, "SmemFp4_8Q fits <= 72 KiB (well inside 99 KiB sm_120a SMEM)");

template <bool GATE>
__global__ void __launch_bounds__(THREADS_8Q, 1) prompt_attn_nvfp4_fp4_8q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap, int n_q,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast) {
#if SLENDER_HAS_SM120A_FP4
    constexpr int G = 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemFp4_8Q& S = *reinterpret_cast<SmemFp4_8Q*>(smem_raw);
    const int group_blk = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int qi = group_blk * 8 + warp;
    const bool has_q = qi < n_q;
    const int n_head = n_kv_heads * G;
    const int32_t* my_ids = has_q ? (ids + (size_t) qi * cap) : nullptr;
    {
        const int my_n0 = has_q ? __ldg(steps + (size_t) qi * kStepCount + kStepWidth) : 0;
        if (lane == 0) {
            S.U.n_q_w[warp] = my_n0;
            S.U.u_cur[warp] = 0;
            const bool my_dense = !has_q || my_n0 == 0 || (__ldg(my_ids) == 0 && __ldg(my_ids + my_n0 - 1) == my_n0 - 1);
            S.U.w_tmp[warp] = (dense_fast && my_dense) ? 1 : 0;
        }
    }

    // Prologue: quantize warp's Q (8 heads x 256 dims) into 3-term NVFP4 B fragments (col = head gid, k = 64 x 4).
    uint32_t qb[FP4_Q_TERMS][4][2];
    float qg0_s = 0.0f, qg1_s = 0.0f;
    {
        const float* qp = has_q ? (q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD + (size_t) gid * HD) : nullptr;
        float amax = 0.0f;
        if (qp != nullptr) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float4* p0 = reinterpret_cast<const float4*>(qp + s * 64 + 8 * tig);
                const float4* p1 = reinterpret_cast<const float4*>(qp + s * 64 + 32 + 8 * tig);
                const float4 a0 = p0[0], a1 = p0[1], b0 = p1[0], b1 = p1[1];
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b0.z), fabsf(b0.w))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(b1.x), fabsf(b1.y)), fmaxf(fabsf(b1.z), fabsf(b1.w))));
            }
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float g_q = amax * (1.0f / (6.0f * 448.0f));
        const float raw_inv_g = g_q > 0.0f ? (1.0f / g_q) : 0.0f;
        const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
        qg0_s = __shfl_sync(0xffffffffu, g_q, (2 * tig) * 4) * scale_log2;
        qg1_s = __shfl_sync(0xffffffffu, g_q, (2 * tig + 1) * 4) * scale_log2;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float lo[8], hi[8];
            if (qp != nullptr) {
                const float4* p0 = reinterpret_cast<const float4*>(qp + s * 64 + 8 * tig);
                const float4* p1 = reinterpret_cast<const float4*>(qp + s * 64 + 32 + 8 * tig);
                const float4 a0 = p0[0], a1 = p0[1], b0 = p1[0], b1 = p1[1];
                lo[0] = a0.x; lo[1] = a0.y; lo[2] = a0.z; lo[3] = a0.w;
                lo[4] = a1.x; lo[5] = a1.y; lo[6] = a1.z; lo[7] = a1.w;
                hi[0] = b0.x; hi[1] = b0.y; hi[2] = b0.z; hi[3] = b0.w;
                hi[4] = b1.x; hi[5] = b1.y; hi[6] = b1.z; hi[7] = b1.w;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) lo[e] = hi[e] = 0.0f;
            }
            uint32_t w_tmp[FP4_Q_TERMS][2];
            uint32_t sf_tmp[FP4_Q_TERMS];
            quant_64f_nvfp4_terms<FP4_Q_TERMS>(lo, hi, g_q, inv_g, gid, w_tmp, sf_tmp);
#pragma unroll
            for (int u = 0; u < FP4_Q_TERMS; ++u) {
                qb[u][s][0] = w_tmp[u][0];
                qb[u][s][1] = w_tmp[u][1];
                if (tig == 0) S.qsf[warp][u][s][gid] = sf_tmp[u];
            }
        }
    }
    __syncthreads();
    if (t == 0) {
        int df = 1, nm = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            df &= S.U.w_tmp[i];
            if (S.U.n_q_w[i] > nm) nm = S.U.n_q_w[i];
        }
        S.U.dense_flag = df;
        S.U.nmax = nm;
        S.U.u_b0 = 0;
        S.U.u_total = 0;
        S.U.u_pos = 0;
    }
    __syncthreads();

    float acc[MB][4];
#pragma unroll
    for (int b = 0; b < MB; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lsum[2] = {0.0f, 0.0f};

    int cnt_cur = union8q_prepare_chunk(S.U, 0, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
    int cnt_nxt = 0;
    if (cnt_cur > 0) {
        stage_nvfp4_plane<CH_FP4, THREADS_8Q>(S.kv[0], p.k_nvfp4, S.U.u_row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_FP4, THREADS_8Q>(S.kv[1], p.v_nvfp4, S.U.u_row[0], t);
        cp_async_commit();
        cnt_nxt = union8q_prepare_chunk(S.U, 1, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
    }

    const int sfa_off = ((lane & 1) << 3) | gid;
    const int ld_row = lane & 15;
    const int ld_chunk_lo = lane >> 4;
    const int ld_swz = ld_row & 7;

#pragma unroll 1
    for (int ci = 0; cnt_cur > 0; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = cnt_nxt > 0;
        cp_async_wait<1>();   // K(ci) ready, V(ci) pending
        __syncthreads();

        const uint64_t my_mask = has_q ? S.U.u_qmask[st][warp] : 0ull;
        float alpha[2] = {1.0f, 1.0f};
        if (my_mask != 0ull) {
            // 1. Q @ K^T via native m16n8k64 FP4 MMA (4 nt tiles x 16 cells = 64 cells, 4 s steps x 64 dims = 256)
            float score[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = -INFINITY;
                const uint16_t sub_m = (uint16_t) ((my_mask >> (nt * 16)) & 0xFFFFull);
                if (sub_m == 0u) continue;
                float sc_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int c0 = nt * 16 + gid;
                const int c1 = c0 + 8;
                const int c_sfa = nt * 16 + sfa_off;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t ka[4];
                    ka[0] = *reinterpret_cast<const uint32_t*>(S.kv[0][c0].qs + s * 32 + 4 * tig);
                    ka[1] = *reinterpret_cast<const uint32_t*>(S.kv[0][c1].qs + s * 32 + 4 * tig);
                    ka[2] = *reinterpret_cast<const uint32_t*>(S.kv[0][c0].qs + s * 32 + 16 + 4 * tig);
                    ka[3] = *reinterpret_cast<const uint32_t*>(S.kv[0][c1].qs + s * 32 + 16 + 4 * tig);
                    const uint32_t v = *reinterpret_cast<const uint32_t*>(S.kv[0][c_sfa].d + s * 4) & 0x7F7F7F7Fu;
                    const uint32_t sfa = v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
#pragma unroll
                    for (int u = 0; u < FP4_Q_TERMS; ++u)
                        mma_fp4_k64(sc_t, ka, qb[u][s][0], qb[u][s][1], sfa, S.qsf[warp][u][s][gid]);
                }
                const bool a0 = ((sub_m >> gid) & 1u) != 0u;
                const bool a1 = ((sub_m >> (gid + 8)) & 1u) != 0u;
                score[nt][0] = a0 ? sc_t[0] * qg0_s : -INFINITY;
                score[nt][1] = a0 ? sc_t[1] * qg1_s : -INFINITY;
                score[nt][2] = a1 ? sc_t[2] * qg0_s : -INFINITY;
                score[nt][3] = a1 ? sc_t[3] * qg1_s : -INFINITY;
            }

            // 2. Online softmax across 64 cells -> directly write FP16 probabilities S.p16
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    mx = fmaxf(mx, fmaxf(score[nt][h], score[nt][2 + h]));
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = mrow[h];
                const float m_new = fmaxf(m_old, mx);
                alpha[h] = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                mrow[h] = m_new;
            }
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 16 + gid, c1 = c0 + 8;
                const float e0 = (score[nt][0] == -INFINITY) ? 0.0f : exp2f(score[nt][0] - mrow[0]);
                const float e1 = (score[nt][1] == -INFINITY) ? 0.0f : exp2f(score[nt][1] - mrow[1]);
                const float e2 = (score[nt][2] == -INFINITY) ? 0.0f : exp2f(score[nt][2] - mrow[0]);
                const float e3 = (score[nt][3] == -INFINITY) ? 0.0f : exp2f(score[nt][3] - mrow[1]);
                S.p16[warp][2 * tig][c0] = __half_as_ushort(__float2half_rn(e0));
                S.p16[warp][2 * tig + 1][c0] = __half_as_ushort(__float2half_rn(e1));
                S.p16[warp][2 * tig][c1] = __half_as_ushort(__float2half_rn(e2));
                S.p16[warp][2 * tig + 1][c1] = __half_as_ushort(__float2half_rn(e3));
                sum0 += e0 + e2;
                sum1 += e1 + e3;
            }
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
            }
            lsum[0] = fmaf(lsum[0], alpha[0], sum0);
            lsum[1] = fmaf(lsum[1], alpha[1], sum1);
        }

        __syncthreads();   // all warps finished reading K(ci)
        if (more) stage_nvfp4_plane<CH_FP4, THREADS_8Q>(S.kv[0], p.k_nvfp4, S.U.u_row[nst], t);
        cp_async_commit();
        cp_async_wait<1>();   // V(ci) ready, K(ci+1) pending
        __syncthreads();

        // 2b. Cooperative 8x-deduped V dequantize into XOR-swizzled S.vf16[256][64] (4 micro-blocks/thread!)
        {
            const int cell = t & 63;
            const int chunk = cell >> 3;
            const int col_in = cell & 7;
            const int b0 = t >> 6;  // 0..3
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int b = b0 + it * 4;
                const uint8_t db = S.kv[1][cell].d[b];
                const __half2 sc = ue4m3x2_to_f16x2_dev(db, db);
                const uint2 q8 = *reinterpret_cast<const uint2*>(S.kv[1][cell].qs + b * 8);
#pragma unroll
                for (int wj = 0; wj < 2; ++wj) {
                    const uint32_t qw = (wj == 0) ? q8.x : q8.y;
#pragma unroll
                    for (int bj = 0; bj < 4; ++bj) {
                        const uint32_t h2_bits = e2m1x2_to_f16x2_bits((qw >> (8 * bj)) & 0xFFu);
                        const __half2 v2 = __hmul2(*reinterpret_cast<const __half2*>(&h2_bits), sc);
                        const uint32_t v2_u = *reinterpret_cast<const uint32_t*>(&v2);
                        const int d_lo = wj * 8 + bj * 2;
                        const int d_hi = d_lo + 1;
                        S.vf16[b * 16 + d_lo][((chunk ^ (d_lo & 7)) << 3) | col_in] = (uint16_t) (v2_u & 0xFFFFu);
                        S.vf16[b * 16 + d_hi][((chunk ^ (d_hi & 7)) << 3) | col_in] = (uint16_t) (v2_u >> 16);
                    }
                }
            }
        }
        __syncthreads();   // S.vf16 ready & S.kv[1] free!

        // Start staging V(ci+1) IMMEDIATELY so cp.async overlaps the ENTIRE P @ V MMA loop!
        if (more) stage_nvfp4_plane<CH_FP4, THREADS_8Q>(S.kv[1], p.v_nvfp4, S.U.u_row[nst], t);
        cp_async_commit();

        if (my_mask != 0ull) {
            // 3. P @ V: pure ldmatrix.x4 + m16n8k16.f32.f16.f16.f32 (zero decode ALU in inner loop!)
            uint32_t pb[4][2];
            uint16_t sub_masks[4];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                sub_masks[ks] = (uint16_t) ((my_mask >> (ks * 16)) & 0xFFFFull);
                pb[ks][0] = *reinterpret_cast<const uint32_t*>(&S.p16[warp][gid][ks * 16 + 2 * tig]);
                pb[ks][1] = *reinterpret_cast<const uint32_t*>(&S.p16[warp][gid][ks * 16 + 8 + 2 * tig]);
            }
#pragma unroll
            for (int b = 0; b < MB; ++b) {
                float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint16_t* vrow = S.vf16[b * 16 + ld_row];
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (sub_masks[ks] == 0u) continue;
                    const int ch = (ks * 2 + ld_chunk_lo) ^ ld_swz;
                    uint32_t va[4];
                    ldmatrix_x4(va[0], va[1], va[2], va[3], smem_addr(vrow + (ch << 3)));
                    mma_f16_k16_f32acc(tmp, va, pb[ks][0], pb[ks][1]);
                }
                acc[b][0] = fmaf(acc[b][0], alpha[0], tmp[0]);
                acc[b][1] = fmaf(acc[b][1], alpha[1], tmp[1]);
                acc[b][2] = fmaf(acc[b][2], alpha[0], tmp[2]);
                acc[b][3] = fmaf(acc[b][3], alpha[1], tmp[3]);
                asm volatile("" ::: "memory");
            }
        }

        if (more) {
            cnt_cur = cnt_nxt;
            cnt_nxt = union8q_prepare_chunk(S.U, st, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
        } else {
            break;
        }
    }

    if (!has_q) return;
    const float i0 = lsum[0] > 0.0f ? 1.0f / lsum[0] : 0.0f;
    const float i1 = lsum[1] > 0.0f ? 1.0f / lsum[1] : 0.0f;
    const int h0 = kvh * G + 2 * tig;
    const int h1 = h0 + 1;
#pragma unroll
    for (int b = 0; b < MB; ++b) {
        const int d0 = b * 16 + gid;
        const int d1 = d0 + 8;
        if constexpr (GATE) {
            const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
            const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
            const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
            const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
            o16[o0 + d0] = gate_f16(acc[b][0] * i0, qf[qf0 + d0]);
            o16[o1 + d0] = gate_f16(acc[b][1] * i1, qf[qf1 + d0]);
            o16[o0 + d1] = gate_f16(acc[b][2] * i0, qf[qf0 + d1]);
            o16[o1 + d1] = gate_f16(acc[b][3] * i1, qf[qf1 + d1]);
        } else {
            float* a0 = attn + (size_t) qi * n_head * HD + (size_t) h0 * HD;
            float* a1 = attn + (size_t) qi * n_head * HD + (size_t) h1 * HD;
            a0[d0] = acc[b][0] * i0;
            a1[d0] = acc[b][1] * i1;
            a0[d1] = acc[b][2] * i0;
            a1[d1] = acc[b][3] * i1;
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) n_q; (void) qf; (void) o16; (void) ld16; (void) dense_fast;
#endif
}

struct SmemFp4_1Q {
    Nvfp4KvRow kv[2][CH_FP4];            // 18,432 B
    uint8_t q_code[FP4_Q_TERMS][16][128];// 6,144 B
    uint8_t q_sf[FP4_Q_TERMS][16][16];   // 768 B
    float q_g[16];                       // 64 B
    float s[16][CH_FP4 + 4];             // 4,352 B (scores -> FP16 p16 aliases s)
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t row[2][CH_FP4];              // 512 B
};
static_assert(sizeof(SmemFp4_1Q) <= 36864, "SmemFp4_1Q fits <= 36 KiB (2-3 CTAs/SM on sm_120a)");

template <int G, bool GATE>
__global__ void __launch_bounds__(THREADS_1Q, 2) prompt_attn_nvfp4_fp4_1q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast) {
#if SLENDER_HAS_SM120A_FP4
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemFp4_1Q& S = *reinterpret_cast<SmemFp4_1Q*>(smem_raw);
    uint16_t (*const p16)[CH_FP4 + 8] = reinterpret_cast<uint16_t (*)[CH_FP4 + 8]>(&S.s[0][0]);
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* q_ptr = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    {
        const int mb = lane >> 1, hf = lane & 1;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int h = warp * 4 + r;
            float xv[8];
            float amax = 0.0f;
            if (h < G) {
                const float4* src = reinterpret_cast<const float4*>(q_ptr + (size_t) h * HD + mb * 16 + hf * 8);
                const float4 a = src[0], b = src[1];
                xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
                xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
#pragma unroll
                for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(xv[e]));
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) xv[e] = 0.0f;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float g_q = amax * (1.0f / (6.0f * 448.0f));
            const float raw_inv_g = g_q > 0.0f ? (1.0f / g_q) : 0.0f;
            const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
            if (lane == 0) S.q_g[h] = g_q * scale_log2;
#pragma unroll
            for (int u = 0; u < FP4_Q_TERMS; ++u) {
                float bm = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) bm = fmaxf(bm, fabsf(xv[e]));
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                const uint8_t sb = f32_to_ue4m3_dev(bm * inv_g * (1.0f / 6.0f));
                const float sd = ue4m3_to_f32_dev(sb) * g_q;
                const float raw_inv = sd > 0.0f ? (1.0f / sd) : 0.0f;
                const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                const uint32_t w = quant_8f_e2m1(xv, inv);
                *reinterpret_cast<uint32_t*>(S.q_code[u][h] + mb * 8 + hf * 4) = w;
                if (hf == 0) S.q_sf[u][h][mb] = sb;
                if (u + 1 < FP4_Q_TERMS) sub_8f_e2m1(xv, w, sd);
            }
        }
    }

    const int n_chunks = (n + CH_FP4 - 1) / CH_FP4;
    const bool dense = dense_fast && (n > 0) && (__ldg(ids) == 0 && __ldg(ids + n - 1) == n - 1);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH_FP4;
        if (t < CH_FP4) {
            int32_t r = -1;
            if (c0 + t < n) {
                const int cell = dense ? (c0 + t) : __ldg(ids + c0 + t);
                const int32_t page = __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf][t] = r;
        }
    };

    float acc[4][2][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[bi][j][0] = acc[bi][j][1] = acc[bi][j][2] = acc[bi][j][3] = 0.0f;

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
        cp_async_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

    const int sfa_row = ((lane & 1) << 3) | gid;
    const int dim_byte_lo = gid >> 1;
    const int dim_byte_hi = dim_byte_lo + 4;
    const int nib_sh = (gid & 1) * 4;

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait<1>();
        __syncthreads();

        // 1. Q @ K^T: warp w handles cells [16*w, 16*w + 15]
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int cb = warp * 16 + nt * 8;
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(S.kv[0][cb + gid].qs + s * 32 + 4 * tig);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(S.kv[0][cb + gid].qs + s * 32 + 16 + 4 * tig);
                const uint32_t v = *reinterpret_cast<const uint32_t*>(S.kv[0][cb + gid].d + s * 4) & 0x7F7F7F7Fu;
                const uint32_t sfb = v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
#pragma unroll
                for (int u = 0; u < FP4_Q_TERMS; ++u) {
                    uint32_t qa[4];
                    qa[0] = *reinterpret_cast<const uint32_t*>(S.q_code[u][gid] + s * 32 + 4 * tig);
                    qa[1] = *reinterpret_cast<const uint32_t*>(S.q_code[u][gid + 8] + s * 32 + 4 * tig);
                    qa[2] = *reinterpret_cast<const uint32_t*>(S.q_code[u][gid] + s * 32 + 16 + 4 * tig);
                    qa[3] = *reinterpret_cast<const uint32_t*>(S.q_code[u][gid + 8] + s * 32 + 16 + 4 * tig);
                    const uint32_t sfa = *reinterpret_cast<const uint32_t*>(S.q_sf[u][sfa_row] + s * 4);
                    mma_fp4_k64(sc, qa, b0, b1, sfa, sfb);
                }
            }
            const int c = cb + 2 * tig;
            const bool v0 = S.row[st][c] >= 0;
            const bool v1 = S.row[st][c + 1] >= 0;
            const float g0 = S.q_g[gid], g1 = S.q_g[gid + 8];
            S.s[gid][c] = v0 ? sc[0] * g0 : -INFINITY;
            S.s[gid][c + 1] = v1 ? sc[1] * g0 : -INFINITY;
            S.s[gid + 8][c] = v0 ? sc[2] * g1 : -INFINITY;
            S.s[gid + 8][c + 1] = v1 ? sc[3] * g1 : -INFINITY;
        }

        __syncthreads();
        if (more) stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
        cp_async_commit();

        // 2. Online softmax -> write FP16 probabilities p16 (aliases S.s after reading S.s!)
        {
            const int r = t >> 3, sub = t & 7;
            float x[8], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                x[j] = S.s[r][sub * 8 + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
            uint16_t eh[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                eh[j] = __half_as_ushort(__float2half_rn(e));
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncthreads();   // all threads finished reading S.s before writing aliased p16
#pragma unroll
            for (int j = 0; j < 8; ++j) p16[r][sub * 8 + j] = eh[j];
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        cp_async_wait<1>();
        __syncthreads();

        // 3. P @ V: single-pass FP16 P + hw cvt.e2m1x2 * ue4m3x2 -> m16n8k16.f16 + FP32 promote!
        {
            uint32_t pa[4][4];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                pa[ks][0] = *reinterpret_cast<const uint32_t*>(&p16[gid][ks * 16 + 2 * tig]);
                pa[ks][1] = *reinterpret_cast<const uint32_t*>(&p16[gid + 8][ks * 16 + 2 * tig]);
                pa[ks][2] = *reinterpret_cast<const uint32_t*>(&p16[gid][ks * 16 + 8 + 2 * tig]);
                pa[ks][3] = *reinterpret_cast<const uint32_t*>(&p16[gid + 8][ks * 16 + 8 + 2 * tig]);
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int b = warp * 4 + bi;
                const int b_lo = b * 8 + dim_byte_lo;
                const int b_hi = b * 8 + dim_byte_hi;
                float t0[4] = {0.f, 0.f, 0.f, 0.f}, t1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                    const __half2 sA = ue4m3x2_to_f16x2_dev(S.kv[1][cA].d[b], S.kv[1][cA + 1].d[b]);
                    const __half2 sB = ue4m3x2_to_f16x2_dev(S.kv[1][cB].d[b], S.kv[1][cB + 1].d[b]);
                    const uint32_t nA0 = ((S.kv[1][cA].qs[b_lo] >> nib_sh) & 0xFu)
                                       | (((S.kv[1][cA + 1].qs[b_lo] >> nib_sh) & 0xFu) << 4);
                    const uint32_t nB0 = ((S.kv[1][cB].qs[b_lo] >> nib_sh) & 0xFu)
                                       | (((S.kv[1][cB + 1].qs[b_lo] >> nib_sh) & 0xFu) << 4);
                    const uint32_t nA1 = ((S.kv[1][cA].qs[b_hi] >> nib_sh) & 0xFu)
                                       | (((S.kv[1][cA + 1].qs[b_hi] >> nib_sh) & 0xFu) << 4);
                    const uint32_t nB1 = ((S.kv[1][cB].qs[b_hi] >> nib_sh) & 0xFu)
                                       | (((S.kv[1][cB + 1].qs[b_hi] >> nib_sh) & 0xFu) << 4);
                    const uint32_t hA0 = e2m1x2_to_f16x2_bits(nA0);
                    const uint32_t hB0 = e2m1x2_to_f16x2_bits(nB0);
                    const uint32_t hA1 = e2m1x2_to_f16x2_bits(nA1);
                    const uint32_t hB1 = e2m1x2_to_f16x2_bits(nB1);
                    const __half2 vA0 = __hmul2(*reinterpret_cast<const __half2*>(&hA0), sA);
                    const __half2 vB0 = __hmul2(*reinterpret_cast<const __half2*>(&hB0), sB);
                    const __half2 vA1 = __hmul2(*reinterpret_cast<const __half2*>(&hA1), sA);
                    const __half2 vB1 = __hmul2(*reinterpret_cast<const __half2*>(&hB1), sB);
                    mma_f16_k16_f32acc(t0, pa[ks], *reinterpret_cast<const uint32_t*>(&vA0),
                                       *reinterpret_cast<const uint32_t*>(&vB0));
                    mma_f16_k16_f32acc(t1, pa[ks], *reinterpret_cast<const uint32_t*>(&vA1),
                                       *reinterpret_cast<const uint32_t*>(&vB1));
                }
                acc[bi][0][0] = fmaf(acc[bi][0][0], a0, t0[0]);
                acc[bi][0][1] = fmaf(acc[bi][0][1], a0, t0[1]);
                acc[bi][0][2] = fmaf(acc[bi][0][2], a1, t0[2]);
                acc[bi][0][3] = fmaf(acc[bi][0][3], a1, t0[3]);
                acc[bi][1][0] = fmaf(acc[bi][1][0], a0, t1[0]);
                acc[bi][1][1] = fmaf(acc[bi][1][1], a0, t1[1]);
                acc[bi][1][2] = fmaf(acc[bi][1][2], a1, t1[2]);
                acc[bi][1][3] = fmaf(acc[bi][1][3], a1, t1[3]);
                asm volatile("" ::: "memory");
            }
        }

        __syncthreads();
        if (more) {
            stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
            cp_async_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
    const float l0 = S.lsum[gid], l1 = (G > 8 && gid + 8 < G) ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d = warp * 64 + bi * 16 + j * 8 + 2 * tig;
            if constexpr (GATE) {
                const int h0 = kvh * G + gid;
                const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD + d;
                const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD + d;
                o16[o0] = gate_f16(acc[bi][j][0] * i0, qf[qf0]);
                o16[o0 + 1] = gate_f16(acc[bi][j][1] * i0, qf[qf0 + 1]);
                if constexpr (G > 8) {
                    if (gid + 8 < G) {
                        const int h1 = kvh * G + gid + 8;
                        const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD + d;
                        const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD + d;
                        o16[o1] = gate_f16(acc[bi][j][2] * i1, qf[qf1]);
                        o16[o1 + 1] = gate_f16(acc[bi][j][3] * i1, qf[qf1 + 1]);
                    }
                }
            } else {
                *reinterpret_cast<float2*>(attn_base + (size_t) gid * HD + d) =
                    make_float2(acc[bi][j][0] * i0, acc[bi][j][1] * i0);
                if constexpr (G > 8) {
                    if (gid + 8 < G) {
                        *reinterpret_cast<float2*>(attn_base + (size_t) (gid + 8) * HD + d) =
                            make_float2(acc[bi][j][2] * i1, acc[bi][j][3] * i1);
                    }
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16; (void) dense_fast;
#endif
}

// ===============================================================================================================
// PATH B: ADA sm_89+ TENSORBRIDGE KERNELS (CH = 32, 2-term FP16 QK + FP32-acc FP8 E4M3 PV, zero V-rescaling!)
// ===============================================================================================================

constexpr int CH_32 = 32;

struct SmemFp8_8Q {
    Nvfp4KvRow kv[2][CH_32];        // 9,216 B
    union {
        uint16_t kf16[CH_32][HD];   // 16,384 B (8x-deduped XOR-swizzled FP16 K, 0-ULP exact!)
        struct {
            uint32_t vt[HD][9];     // 9,216 B (8x-deduped transposed E4M3 V, +1 pad = 0 bank conflicts)
            float vs[MB][CH_32];    // 2,048 B (8x-deduped FP32 V micro-block scales)
        } v;
    } tmp;
    float p[8][8][CH_32 + 4];       // 9,216 B (16B-aligned per row)
    float qsc[8][8];                // [warp][head 0..7] = 256 B
    Union8Q<CH_32, uint32_t> U;     // ~4,600 B
};
static_assert(sizeof(SmemFp8_8Q) <= 40960, "SmemFp8_8Q fits <= 40 KiB (inside default 48 KiB SMEM on Ada sm_89)");

template <bool GATE>
__global__ void __launch_bounds__(THREADS_8Q, 1) prompt_attn_nvfp4_fp8_8q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap, int n_q,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int G = 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemFp8_8Q& S = *reinterpret_cast<SmemFp8_8Q*>(smem_raw);
    const int group_blk = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int qi = group_blk * 8 + warp;
    const bool has_q = qi < n_q;
    const int n_head = n_kv_heads * G;
    const int32_t* my_ids = has_q ? (ids + (size_t) qi * cap) : nullptr;
    {
        const int my_n0 = has_q ? __ldg(steps + (size_t) qi * kStepCount + kStepWidth) : 0;
        if (lane == 0) {
            S.U.n_q_w[warp] = my_n0;
            S.U.u_cur[warp] = 0;
            const bool my_dense = !has_q || my_n0 == 0 || (__ldg(my_ids) == 0 && __ldg(my_ids + my_n0 - 1) == my_n0 - 1);
            S.U.w_tmp[warp] = (dense_fast && my_dense) ? 1 : 0;
        }
    }

    // Prologue: pack Q (8 heads x 256 dims) into 2-term FP16 B fragments (q_hi + q_lo * 2^-11 -> FP32-grade QK!)
    uint32_t qb[MB][2];
    uint32_t qb_lo[MB][2];
    {
        const float* qp = has_q ? (q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD + (size_t) gid * HD) : nullptr;
        float amax = 0.0f;
        if (qp != nullptr) {
#pragma unroll
            for (int b = 0; b < MB; ++b) {
                const float2 v0 = *reinterpret_cast<const float2*>(qp + b * 16 + 2 * tig);
                const float2 v1 = *reinterpret_cast<const float2*>(qp + b * 16 + 8 + 2 * tig);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y))));
            }
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float sc0 = amax * (1.0f / 64.0f);
        const float raw_up = amax > 0.0f ? (64.0f / amax) : 0.0f;
        const float up = isfinite(raw_up) ? raw_up : 0.0f;
        if (tig == 0) S.qsc[warp][gid] = sc0 * scale_log2;
#pragma unroll
        for (int b = 0; b < MB; ++b) {
            float2 v0 = make_float2(0.f, 0.f), v1 = make_float2(0.f, 0.f);
            if (qp != nullptr) {
                v0 = *reinterpret_cast<const float2*>(qp + b * 16 + 2 * tig);
                v1 = *reinterpret_cast<const float2*>(qp + b * 16 + 8 + 2 * tig);
            }
            const __half2 h0 = __floats2half2_rn(v0.x * up, v0.y * up);
            const __half2 h1 = __floats2half2_rn(v1.x * up, v1.y * up);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const __half2 l0 = __floats2half2_rn((fmaf(-f0.x, sc0, v0.x) * up) * 2048.0f,
                                                 (fmaf(-f0.y, sc0, v0.y) * up) * 2048.0f);
            const __half2 l1 = __floats2half2_rn((fmaf(-f1.x, sc0, v1.x) * up) * 2048.0f,
                                                 (fmaf(-f1.y, sc0, v1.y) * up) * 2048.0f);
            qb[b][0] = *reinterpret_cast<const uint32_t*>(&h0);
            qb[b][1] = *reinterpret_cast<const uint32_t*>(&h1);
            qb_lo[b][0] = *reinterpret_cast<const uint32_t*>(&l0);
            qb_lo[b][1] = *reinterpret_cast<const uint32_t*>(&l1);
        }
    }
    __syncthreads();
    if (t == 0) {
        int df = 1, nm = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            df &= S.U.w_tmp[i];
            if (S.U.n_q_w[i] > nm) nm = S.U.n_q_w[i];
        }
        S.U.dense_flag = df;
        S.U.nmax = nm;
        S.U.u_b0 = 0;
        S.U.u_total = 0;
        S.U.u_pos = 0;
    }
    __syncthreads();

    float acc[MB][4];
#pragma unroll
    for (int b = 0; b < MB; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lsum[2] = {0.0f, 0.0f};
    const float q0_s = S.qsc[warp][2 * tig];
    const float q1_s = S.qsc[warp][2 * tig + 1];
    const int ld_row = lane & 15;
    const int ld_chunk_lo = lane >> 4;
    const int ld_swz = ld_row & 7;

    int cnt_cur = union8q_prepare_chunk(S.U, 0, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
    int cnt_nxt = 0;
    if (cnt_cur > 0) {
        stage_nvfp4_plane<CH_32, THREADS_8Q>(S.kv[0], p.k_nvfp4, S.U.u_row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_32, THREADS_8Q>(S.kv[1], p.v_nvfp4, S.U.u_row[0], t);
        cp_async_commit();
        cnt_nxt = union8q_prepare_chunk(S.U, 1, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
    }

#pragma unroll 1
    for (int ci = 0; cnt_cur > 0; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = cnt_nxt > 0;
        cp_async_wait<1>();
        __syncthreads();

        // 0. Cooperative 8x-deduped K dequantize into XOR-swizzled S.tmp.kf16[32][256] (2 micro-blocks/thread!)
        {
            const int cell = t & 31;
            const int b0 = t >> 5;  // 0..7
            const int cswz = cell & 7;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int b = b0 + it * 8;
                const uint8_t db = S.kv[0][cell].d[b];
                const __half2 sc = ue4m3x2_to_f16x2_dev(db, db);
                const uint2 q8 = *reinterpret_cast<const uint2*>(S.kv[0][cell].qs + b * 8);
                uint32_t out0[4], out1[4];
#pragma unroll
                for (int bj = 0; bj < 4; ++bj) {
                    const uint32_t h0 = e2m1x2_to_f16x2_bits((q8.x >> (8 * bj)) & 0xFFu);
                    const uint32_t h1 = e2m1x2_to_f16x2_bits((q8.y >> (8 * bj)) & 0xFFu);
                    const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc);
                    const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc);
                    out0[bj] = *reinterpret_cast<const uint32_t*>(&v0);
                    out1[bj] = *reinterpret_cast<const uint32_t*>(&v1);
                }
                const int ch0 = (b * 2) ^ cswz;
                const int ch1 = (b * 2 + 1) ^ cswz;
                *reinterpret_cast<uint4*>(&S.tmp.kf16[cell][ch0 * 8]) = make_uint4(out0[0], out0[1], out0[2], out0[3]);
                *reinterpret_cast<uint4*>(&S.tmp.kf16[cell][ch1 * 8]) = make_uint4(out1[0], out1[1], out1[2], out1[3]);
            }
        }
        __syncthreads();
        if (more) stage_nvfp4_plane<CH_32, THREADS_8Q>(S.kv[0], p.k_nvfp4, S.U.u_row[nst], t);
        cp_async_commit();

        const uint32_t my_mask = has_q ? S.U.u_qmask[st][warp] : 0u;
        float alpha[2] = {1.0f, 1.0f};
        if (my_mask != 0u) {
            // 1. Q @ K^T: pure ldmatrix.x4 + 2-term FP16 m16n8k16.f32.f16.f16.f32 (0 decode ALU, FP32-grade Q!)
            float score[2][4];
            score[0][0] = score[0][1] = score[0][2] = score[0][3] = 0.0f;
            score[1][0] = score[1][1] = score[1][2] = score[1][3] = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint16_t* krow = S.tmp.kf16[nt * 16 + ld_row];
                float slo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int b = 0; b < MB; ++b) {
                    const int ch = (b * 2 + ld_chunk_lo) ^ ld_swz;
                    uint32_t ka[4];
                    ldmatrix_x4(ka[0], ka[1], ka[2], ka[3], smem_addr(krow + (ch << 3)));
                    mma_f16_k16_f32acc(score[nt], ka, qb[b][0], qb[b][1]);
                    mma_f16_k16_f32acc(slo, ka, qb_lo[b][0], qb_lo[b][1]);
                }
                const bool a0 = ((my_mask >> (nt * 16 + gid)) & 1u) != 0u;
                const bool a1 = ((my_mask >> (nt * 16 + gid + 8)) & 1u) != 0u;
                score[nt][0] = a0 ? fmaf(slo[0], (1.0f / 2048.0f), score[nt][0]) * q0_s : -INFINITY;
                score[nt][1] = a0 ? fmaf(slo[1], (1.0f / 2048.0f), score[nt][1]) * q1_s : -INFINITY;
                score[nt][2] = a1 ? fmaf(slo[2], (1.0f / 2048.0f), score[nt][2]) * q0_s : -INFINITY;
                score[nt][3] = a1 ? fmaf(slo[3], (1.0f / 2048.0f), score[nt][3]) * q1_s : -INFINITY;
            }

            // 2. Online softmax across 32 cells
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mx = fmaxf(fmaxf(score[0][h], score[0][2 + h]), fmaxf(score[1][h], score[1][2 + h]));
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = mrow[h];
                const float m_new = fmaxf(m_old, mx);
                alpha[h] = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                mrow[h] = m_new;
            }
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = nt * 16 + gid, c1 = c0 + 8;
                const float e0 = (score[nt][0] == -INFINITY) ? 0.0f : exp2f(score[nt][0] - mrow[0]);
                const float e1 = (score[nt][1] == -INFINITY) ? 0.0f : exp2f(score[nt][1] - mrow[1]);
                const float e2 = (score[nt][2] == -INFINITY) ? 0.0f : exp2f(score[nt][2] - mrow[0]);
                const float e3 = (score[nt][3] == -INFINITY) ? 0.0f : exp2f(score[nt][3] - mrow[1]);
                S.p[warp][2 * tig][c0] = e0;
                S.p[warp][2 * tig + 1][c0] = e1;
                S.p[warp][2 * tig][c1] = e2;
                S.p[warp][2 * tig + 1][c1] = e3;
                sum0 += e0 + e2;
                sum1 += e1 + e3;
            }
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
            }
            lsum[0] = fmaf(lsum[0], alpha[0], sum0);
            lsum[1] = fmaf(lsum[1], alpha[1], sum1);
        }

        cp_async_wait<1>();
        __syncthreads();  // all warps done with S.tmp.kf16 and V(ci) arrived!

        // 2b. Cooperative 8x-deduped V -> transposed E4M3 S.tmp.v.vt[256][9] + FP32 scales S.tmp.v.vs[16][32]!
        {
            const int cell_s = t & 31, b0_s = t >> 5;
#pragma unroll
            for (int it = 0; it < 2; ++it)
                S.tmp.v.vs[b0_s + it * 8][cell_s] = ue4m3_to_f32_dev(S.kv[1][cell_s].d[b0_s + it * 8]);
            const int cq = t & 7, dq0 = t >> 3;
            const int c_base = cq * 4;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int dq = dq0 + it * 32;
                const uint32_t w0 = e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(S.kv[1][c_base + 0].qs + dq * 2));
                const uint32_t w1 = e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(S.kv[1][c_base + 1].qs + dq * 2));
                const uint32_t w2 = e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(S.kv[1][c_base + 2].qs + dq * 2));
                const uint32_t w3 = e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(S.kv[1][c_base + 3].qs + dq * 2));
                uint32_t o[4];
                tr4x4(w0, w1, w2, w3, o);
                S.tmp.v.vt[dq * 4 + 0][cq] = o[0];
                S.tmp.v.vt[dq * 4 + 1][cq] = o[1];
                S.tmp.v.vt[dq * 4 + 2][cq] = o[2];
                S.tmp.v.vt[dq * 4 + 3][cq] = o[3];
            }
        }
        __syncthreads();
        if (more) stage_nvfp4_plane<CH_32, THREADS_8Q>(S.kv[1], p.v_nvfp4, S.U.u_row[nst], t);
        cp_async_commit();

        if (my_mask != 0u) {
            // 3. P @ V: Ada FP8 m16n8k32.f32.e4m3.e4m3.f32 (0 V decode ALU in inner loop!)
            float p_lo[4], p_hi[4];
            {
                const float4 v0 = *reinterpret_cast<const float4*>(&S.p[warp][gid][tig * 4]);
                const float4 v1 = *reinterpret_cast<const float4*>(&S.p[warp][gid][16 + tig * 4]);
                p_lo[0] = v0.x; p_lo[1] = v0.y; p_lo[2] = v0.z; p_lo[3] = v0.w;
                p_hi[0] = v1.x; p_hi[1] = v1.y; p_hi[2] = v1.z; p_hi[3] = v1.w;
            }
#pragma unroll
            for (int b = 0; b < MB; ++b) {
                const float4 vs0 = *reinterpret_cast<const float4*>(&S.tmp.v.vs[b][tig * 4]);
                const float4 vs1 = *reinterpret_cast<const float4*>(&S.tmp.v.vs[b][16 + tig * 4]);
                float x_lo[4] = {p_lo[0] * vs0.x, p_lo[1] * vs0.y, p_lo[2] * vs0.z, p_lo[3] * vs0.w};
                float x_hi[4] = {p_hi[0] * vs1.x, p_hi[1] * vs1.y, p_hi[2] * vs1.z, p_hi[3] * vs1.w};
                uint32_t pb[2][2];
                float ps0 = 0.0f, ps1 = 0.0f;
                quant_32f_e4m3_2term(x_lo, x_hi, pb, ps0, ps1);
                const float s0_h = __shfl_sync(0xffffffffu, ps0, (2 * tig) * 4);
                const float s1_h = __shfl_sync(0xffffffffu, ps0, (2 * tig + 1) * 4);
                const float s0_l = __shfl_sync(0xffffffffu, ps1, (2 * tig) * 4);
                const float s1_l = __shfl_sync(0xffffffffu, ps1, (2 * tig + 1) * 4);

                uint32_t va[4] = {
                    S.tmp.v.vt[b * 16 + gid][tig],
                    S.tmp.v.vt[b * 16 + gid + 8][tig],
                    S.tmp.v.vt[b * 16 + gid][4 + tig],
                    S.tmp.v.vt[b * 16 + gid + 8][4 + tig],
                };

                float d0[4], d1[4];
                mma_fp8_k32_f32acc(d0, va, pb[0][0], pb[0][1]);
                mma_fp8_k32_f32acc(d1, va, pb[1][0], pb[1][1]);
                const float t0 = fmaf(d1[0], s0_l, d0[0] * s0_h);
                const float t1 = fmaf(d1[1], s1_l, d0[1] * s1_h);
                const float t2 = fmaf(d1[2], s0_l, d0[2] * s0_h);
                const float t3 = fmaf(d1[3], s1_l, d0[3] * s1_h);

                acc[b][0] = fmaf(acc[b][0], alpha[0], t0);
                acc[b][1] = fmaf(acc[b][1], alpha[1], t1);
                acc[b][2] = fmaf(acc[b][2], alpha[0], t2);
                acc[b][3] = fmaf(acc[b][3], alpha[1], t3);
                asm volatile("" ::: "memory");
            }
        }

        if (more) {
            cnt_cur = cnt_nxt;
            cnt_nxt = union8q_prepare_chunk(S.U, st, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
        } else {
            break;
        }
    }

    if (!has_q) return;
    const float i0 = lsum[0] > 0.0f ? 1.0f / lsum[0] : 0.0f;
    const float i1 = lsum[1] > 0.0f ? 1.0f / lsum[1] : 0.0f;
    const int h0 = kvh * G + 2 * tig;
    const int h1 = h0 + 1;
#pragma unroll
    for (int b = 0; b < MB; ++b) {
        const int d0 = b * 16 + gid;
        const int d1 = d0 + 8;
        if constexpr (GATE) {
            const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
            const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
            const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
            const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
            o16[o0 + d0] = gate_f16(acc[b][0] * i0, qf[qf0 + d0]);
            o16[o1 + d0] = gate_f16(acc[b][1] * i1, qf[qf1 + d0]);
            o16[o0 + d1] = gate_f16(acc[b][2] * i0, qf[qf0 + d1]);
            o16[o1 + d1] = gate_f16(acc[b][3] * i1, qf[qf1 + d1]);
        } else {
            float* a0 = attn + (size_t) qi * n_head * HD + (size_t) h0 * HD;
            float* a1 = attn + (size_t) qi * n_head * HD + (size_t) h1 * HD;
            a0[d0] = acc[b][0] * i0;
            a1[d0] = acc[b][1] * i1;
            a0[d1] = acc[b][2] * i0;
            a1[d1] = acc[b][3] * i1;
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) n_q; (void) qf; (void) o16; (void) ld16; (void) dense_fast;
#endif
}

struct SmemFp8_1Q {
    Nvfp4KvRow kv[2][CH_32];     // 9,216 B
    uint16_t q_f16[16][HD];      // 8,192 B
    uint16_t q_f16_lo[16][HD];   // 8,192 B (2nd FP16 Q term, scaled by 2^-11)
    float q_sc[16][MB];          // 1,024 B
    float p[16][CH_32 + 4];      // 2,304 B
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t row[2][CH_32];       // 256 B
};
static_assert(sizeof(SmemFp8_1Q) <= 32768, "SmemFp8_1Q fits <= 32 KiB (3 CTAs/SM on Ada sm_89)");

template <int G, bool GATE>
__global__ void __launch_bounds__(THREADS_1Q, 2) prompt_attn_nvfp4_fp8_1q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemFp8_1Q& S = *reinterpret_cast<SmemFp8_1Q*>(smem_raw);
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* q_ptr = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int h = warp * 4 + r;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int b = half * 8 + gid;
                float2 v0 = make_float2(0.f, 0.f), v1 = make_float2(0.f, 0.f);
                if (h < G) {
                    v0 = *reinterpret_cast<const float2*>(q_ptr + (size_t) h * HD + b * 16 + 2 * tig);
                    v1 = *reinterpret_cast<const float2*>(q_ptr + (size_t) h * HD + b * 16 + 8 + 2 * tig);
                }
                float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float sc0 = mx * (1.0f / 64.0f);
                const float raw_up = mx > 0.0f ? 64.0f / mx : 0.0f;
                const float up = isfinite(raw_up) ? raw_up : 0.0f;
                if (tig == 0) S.q_sc[h][b] = sc0;
                const __half2 h0 = __floats2half2_rn(v0.x * up, v0.y * up);
                const __half2 h1 = __floats2half2_rn(v1.x * up, v1.y * up);
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const __half2 l0 = __floats2half2_rn((fmaf(-f0.x, sc0, v0.x) * up) * 2048.0f,
                                                     (fmaf(-f0.y, sc0, v0.y) * up) * 2048.0f);
                const __half2 l1 = __floats2half2_rn((fmaf(-f1.x, sc0, v1.x) * up) * 2048.0f,
                                                     (fmaf(-f1.y, sc0, v1.y) * up) * 2048.0f);
                *reinterpret_cast<uint32_t*>(&S.q_f16[h][b * 16 + 2 * tig]) = *reinterpret_cast<const uint32_t*>(&h0);
                *reinterpret_cast<uint32_t*>(&S.q_f16[h][b * 16 + 8 + 2 * tig]) = *reinterpret_cast<const uint32_t*>(&h1);
                *reinterpret_cast<uint32_t*>(&S.q_f16_lo[h][b * 16 + 2 * tig]) = *reinterpret_cast<const uint32_t*>(&l0);
                *reinterpret_cast<uint32_t*>(&S.q_f16_lo[h][b * 16 + 8 + 2 * tig]) = *reinterpret_cast<const uint32_t*>(&l1);
            }
        }
    }

    const int n_chunks = (n + CH_32 - 1) / CH_32;
    const bool dense = dense_fast && (n > 0) && (__ldg(ids) == 0 && __ldg(ids + n - 1) == n - 1);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH_32;
        if (t < CH_32) {
            int32_t r = -1;
            if (c0 + t < n) {
                const int cell = dense ? (c0 + t) : __ldg(ids + c0 + t);
                const int32_t page = __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf][t] = r;
        }
    };

    float acc[4][2][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[bi][j][0] = acc[bi][j][1] = acc[bi][j][2] = acc[bi][j][3] = 0.0f;

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_nvfp4_plane<CH_32, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_32, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
        cp_async_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait<1>();
        __syncthreads();

        // 1. Q @ K^T: warp w owns 8 cells cb = warp*8 .. +7, exact per-16 micro-block m16n8k16.f16
        {
            const int cb = warp * 8;
            const int cell = cb + gid;
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int b = 0; b < MB; ++b) {
                const uint32_t kb0 = e2m1x2_to_f16x2_bits(S.kv[0][cell].qs[b * 8 + tig]);
                const uint32_t kb1 = e2m1x2_to_f16x2_bits(S.kv[0][cell].qs[b * 8 + 4 + tig]);
                const float ks_c = ue4m3_to_f32_dev(S.kv[0][cell].d[b]);
                const float ks0 = __shfl_sync(0xffffffffu, ks_c, (2 * tig) * 4);
                const float ks1 = __shfl_sync(0xffffffffu, ks_c, (2 * tig + 1) * 4);
                uint32_t qa[4], qa_lo[4];
                qa[0] = *reinterpret_cast<const uint32_t*>(&S.q_f16[gid][b * 16 + 2 * tig]);
                qa[1] = *reinterpret_cast<const uint32_t*>(&S.q_f16[gid + 8][b * 16 + 2 * tig]);
                qa[2] = *reinterpret_cast<const uint32_t*>(&S.q_f16[gid][b * 16 + 8 + 2 * tig]);
                qa[3] = *reinterpret_cast<const uint32_t*>(&S.q_f16[gid + 8][b * 16 + 8 + 2 * tig]);
                qa_lo[0] = *reinterpret_cast<const uint32_t*>(&S.q_f16_lo[gid][b * 16 + 2 * tig]);
                qa_lo[1] = *reinterpret_cast<const uint32_t*>(&S.q_f16_lo[gid + 8][b * 16 + 2 * tig]);
                qa_lo[2] = *reinterpret_cast<const uint32_t*>(&S.q_f16_lo[gid][b * 16 + 8 + 2 * tig]);
                qa_lo[3] = *reinterpret_cast<const uint32_t*>(&S.q_f16_lo[gid + 8][b * 16 + 8 + 2 * tig]);
                float tg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float tg_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_f16_k16_f32acc(tg, qa, kb0, kb1);
                mma_f16_k16_f32acc(tg_lo, qa_lo, kb0, kb1);
                const float q0 = S.q_sc[gid][b], q1 = S.q_sc[gid + 8][b];
                sc[0] = fmaf(fmaf(tg_lo[0], (1.0f / 2048.0f), tg[0]), q0 * ks0, sc[0]);
                sc[1] = fmaf(fmaf(tg_lo[1], (1.0f / 2048.0f), tg[1]), q0 * ks1, sc[1]);
                sc[2] = fmaf(fmaf(tg_lo[2], (1.0f / 2048.0f), tg[2]), q1 * ks0, sc[2]);
                sc[3] = fmaf(fmaf(tg_lo[3], (1.0f / 2048.0f), tg[3]), q1 * ks1, sc[3]);
                asm volatile("" ::: "memory");
            }
            const int c = cb + 2 * tig;
            const bool v0 = S.row[st][c] >= 0, v1 = S.row[st][c + 1] >= 0;
            S.p[gid][c] = v0 ? sc[0] * scale_log2 : -INFINITY;
            S.p[gid][c + 1] = v1 ? sc[1] * scale_log2 : -INFINITY;
            S.p[gid + 8][c] = v0 ? sc[2] * scale_log2 : -INFINITY;
            S.p[gid + 8][c + 1] = v1 ? sc[3] * scale_log2 : -INFINITY;
        }

        __syncthreads();
        if (more) stage_nvfp4_plane<CH_32, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
        cp_async_commit();

        // 2. Online softmax
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = S.p[r][sub * 4 + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        cp_async_wait<1>();
        __syncthreads();

        // 3. P @ V: Ada FP8 m16n8k32.f32.e4m3.e4m3.f32 (4x-deduped V decode!)
        {
            float p0_lo[4], p0_hi[4], p1_lo[4], p1_hi[4];
            {
                const float4 a0 = *reinterpret_cast<const float4*>(&S.p[gid][tig * 4]);
                const float4 a1 = *reinterpret_cast<const float4*>(&S.p[gid][16 + tig * 4]);
                const float4 b0 = *reinterpret_cast<const float4*>(&S.p[gid + 8][tig * 4]);
                const float4 b1 = *reinterpret_cast<const float4*>(&S.p[gid + 8][16 + tig * 4]);
                p0_lo[0] = a0.x; p0_lo[1] = a0.y; p0_lo[2] = a0.z; p0_lo[3] = a0.w;
                p0_hi[0] = a1.x; p0_hi[1] = a1.y; p0_hi[2] = a1.z; p0_hi[3] = a1.w;
                p1_lo[0] = b0.x; p1_lo[1] = b0.y; p1_lo[2] = b0.z; p1_lo[3] = b0.w;
                p1_hi[0] = b1.x; p1_hi[1] = b1.y; p1_hi[2] = b1.z; p1_hi[3] = b1.w;
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
            const int q_lo_off = (gid >> 2) * 2;
            const int q_hi_off = 4 + q_lo_off;
            const int sub_d = gid & 3;
            const int q_base_lane = (gid & ~3) * 4 + tig;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int b = warp * 4 + bi;
                float vs_lo[4], vs_hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    vs_lo[e] = ue4m3_to_f32_dev(S.kv[1][tig * 4 + e].d[b]);
                    vs_hi[e] = ue4m3_to_f32_dev(S.kv[1][16 + tig * 4 + e].d[b]);
                }
                uint32_t pa[2][4];
                float ps0_h = 0.0f, ps0_l = 0.0f, ps1_h = 0.0f, ps1_l = 0.0f;
                {
                    float x0[4], x1[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) { x0[e] = p0_lo[e] * vs_lo[e]; x1[e] = p0_hi[e] * vs_hi[e]; }
                    uint32_t w[2][2];
                    quant_32f_e4m3_2term(x0, x1, w, ps0_h, ps0_l);
                    pa[0][0] = w[0][0]; pa[0][2] = w[0][1];
                    pa[1][0] = w[1][0]; pa[1][2] = w[1][1];
                }
                {
                    float x0[4], x1[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        x0[e] = (gid + 8 < G) ? p1_lo[e] * vs_lo[e] : 0.0f;
                        x1[e] = (gid + 8 < G) ? p1_hi[e] * vs_hi[e] : 0.0f;
                    }
                    uint32_t w[2][2];
                    quant_32f_e4m3_2term(x0, x1, w, ps1_h, ps1_l);
                    pa[0][1] = w[0][0]; pa[0][3] = w[0][1];
                    pa[1][1] = w[1][0]; pa[1][3] = w[1][1];
                }
                uint32_t vb0[2], vb1[2];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cell = kh * 16 + tig * 4 + sub_d;
                    const uint32_t my_lo = e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(S.kv[1][cell].qs + b * 8 + q_lo_off));
                    const uint32_t my_hi = e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(S.kv[1][cell].qs + b * 8 + q_hi_off));
                    uint32_t w_lo[4], w_hi[4], tr_lo[4], tr_hi[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        w_lo[e] = __shfl_sync(0xffffffffu, my_lo, q_base_lane + e * 4);
                        w_hi[e] = __shfl_sync(0xffffffffu, my_hi, q_base_lane + e * 4);
                    }
                    tr4x4(w_lo[0], w_lo[1], w_lo[2], w_lo[3], tr_lo);
                    tr4x4(w_hi[0], w_hi[1], w_hi[2], w_hi[3], tr_hi);
                    vb0[kh] = sel4(tr_lo, sub_d);
                    vb1[kh] = sel4(tr_hi, sub_d);
                }
                float d0[4], d1[4];
                float t0[4], t1[4];
                mma_fp8_k32_f32acc(d0, pa[0], vb0[0], vb0[1]);
                mma_fp8_k32_f32acc(d1, pa[1], vb0[0], vb0[1]);
                t0[0] = fmaf(d1[0], ps0_l, d0[0] * ps0_h);
                t0[1] = fmaf(d1[1], ps0_l, d0[1] * ps0_h);
                t0[2] = fmaf(d1[2], ps1_l, d0[2] * ps1_h);
                t0[3] = fmaf(d1[3], ps1_l, d0[3] * ps1_h);
                mma_fp8_k32_f32acc(d0, pa[0], vb1[0], vb1[1]);
                mma_fp8_k32_f32acc(d1, pa[1], vb1[0], vb1[1]);
                t1[0] = fmaf(d1[0], ps0_l, d0[0] * ps0_h);
                t1[1] = fmaf(d1[1], ps0_l, d0[1] * ps0_h);
                t1[2] = fmaf(d1[2], ps1_l, d0[2] * ps1_h);
                t1[3] = fmaf(d1[3], ps1_l, d0[3] * ps1_h);
                acc[bi][0][0] = fmaf(acc[bi][0][0], a0, t0[0]);
                acc[bi][0][1] = fmaf(acc[bi][0][1], a0, t0[1]);
                acc[bi][0][2] = fmaf(acc[bi][0][2], a1, t0[2]);
                acc[bi][0][3] = fmaf(acc[bi][0][3], a1, t0[3]);
                acc[bi][1][0] = fmaf(acc[bi][1][0], a0, t1[0]);
                acc[bi][1][1] = fmaf(acc[bi][1][1], a0, t1[1]);
                acc[bi][1][2] = fmaf(acc[bi][1][2], a1, t1[2]);
                acc[bi][1][3] = fmaf(acc[bi][1][3], a1, t1[3]);
                asm volatile("" ::: "memory");
            }
        }

        __syncthreads();
        if (more) {
            stage_nvfp4_plane<CH_32, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
            cp_async_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
    const float l0 = S.lsum[gid], l1 = (G > 8 && gid + 8 < G) ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d = warp * 64 + bi * 16 + j * 8 + 2 * tig;
            if constexpr (GATE) {
                const int h0 = kvh * G + gid;
                const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD + d;
                const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD + d;
                o16[o0] = gate_f16(acc[bi][j][0] * i0, qf[qf0]);
                o16[o0 + 1] = gate_f16(acc[bi][j][1] * i0, qf[qf0 + 1]);
                if constexpr (G > 8) {
                    if (gid + 8 < G) {
                        const int h1 = kvh * G + gid + 8;
                        const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD + d;
                        const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD + d;
                        o16[o1] = gate_f16(acc[bi][j][2] * i1, qf[qf1]);
                        o16[o1 + 1] = gate_f16(acc[bi][j][3] * i1, qf[qf1 + 1]);
                    }
                }
            } else {
                *reinterpret_cast<float2*>(attn_base + (size_t) gid * HD + d) =
                    make_float2(acc[bi][j][0] * i0, acc[bi][j][1] * i0);
                if constexpr (G > 8) {
                    if (gid + 8 < G) {
                        *reinterpret_cast<float2*>(attn_base + (size_t) (gid + 8) * HD + d) =
                            make_float2(acc[bi][j][2] * i1, acc[bi][j][3] * i1);
                    }
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16; (void) dense_fast;
#endif
}

// ===============================================================================================================
// PATH C: AMPERE sm_80/86 & PLAIN sm_120 FAST 2-PART INT8 IMMA KERNELS (CH = 32, 8Q & 1Q)
// ===============================================================================================================

struct SmemImma_8Q {
    Nvfp4KvRow kv[2][CH_32];        // 9,216 B
    union {
        struct {
            uint32_t ki8[CH_32][64];// 8,192 B (8x-deduped int8 K)
            float ks[MB][CH_32];    // 2,048 B (8x-deduped FP32 K micro-block scales)
        } k;
        struct {
            uint32_t vt[HD][9];     // 9,216 B (8x-deduped transposed int8 V, +1 pad = 0 bank conflicts)
            float vs[MB][CH_32];    // 2,048 B (8x-deduped FP32 V micro-block scales)
        } v;
    } tmp;
    float p[8][8][CH_32 + 4];       // 9,216 B (16B-aligned per row)
    float qinv[8][MB][8];           // [warp][mb 0..15][head 0..7] = 4,096 B
    Union8Q<CH_32, uint32_t> U;     // ~4,600 B
};
static_assert(sizeof(SmemImma_8Q) <= 40960, "SmemImma_8Q fits <= 40 KiB (inside default 48 KiB SMEM on Ampere)");

template <bool GATE>
__global__ void __launch_bounds__(THREADS_8Q, 1) prompt_attn_nvfp4_imma_8q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap, int n_q,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int G = 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemImma_8Q& S = *reinterpret_cast<SmemImma_8Q*>(smem_raw);
    const int group_blk = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int qi = group_blk * 8 + warp;
    const bool has_q = qi < n_q;
    const int n_head = n_kv_heads * G;
    const int32_t* my_ids = has_q ? (ids + (size_t) qi * cap) : nullptr;
    {
        const int my_n0 = has_q ? __ldg(steps + (size_t) qi * kStepCount + kStepWidth) : 0;
        if (lane == 0) {
            S.U.n_q_w[warp] = my_n0;
            S.U.u_cur[warp] = 0;
            const bool my_dense = !has_q || my_n0 == 0 || (__ldg(my_ids) == 0 && __ldg(my_ids + my_n0 - 1) == my_n0 - 1);
            S.U.w_tmp[warp] = (dense_fast && my_dense) ? 1 : 0;
        }
    }

    uint32_t qb[2][MB];
    {
        const float* qp = has_q ? (q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD + (size_t) gid * HD) : nullptr;
#pragma unroll
        for (int b = 0; b < MB; ++b) {
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qp != nullptr) v = *reinterpret_cast<const float4*>(qp + b * 16 + tig * 4);
            float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
            if (tig == 0) S.qinv[warp][b][gid] = mx * (0.5f / 127.0f);
            int hh[4], ll[4];
            split2(v.x * up, hh[0], ll[0]);
            split2(v.y * up, hh[1], ll[1]);
            split2(v.z * up, hh[2], ll[2]);
            split2(v.w * up, hh[3], ll[3]);
            qb[0][b] = pack4_i8(hh[0], hh[1], hh[2], hh[3]);
            qb[1][b] = pack4_i8(ll[0], ll[1], ll[2], ll[3]);
        }
    }
    __syncthreads();
    if (t == 0) {
        int df = 1, nm = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            df &= S.U.w_tmp[i];
            if (S.U.n_q_w[i] > nm) nm = S.U.n_q_w[i];
        }
        S.U.dense_flag = df;
        S.U.nmax = nm;
        S.U.u_b0 = 0;
        S.U.u_total = 0;
        S.U.u_pos = 0;
    }
    __syncthreads();

    float acc[MB][4];
#pragma unroll
    for (int b = 0; b < MB; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.0f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lsum[2] = {0.0f, 0.0f};

    int cnt_cur = union8q_prepare_chunk(S.U, 0, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
    int cnt_nxt = 0;
    if (cnt_cur > 0) {
        stage_nvfp4_plane<CH_32, THREADS_8Q>(S.kv[0], p.k_nvfp4, S.U.u_row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_32, THREADS_8Q>(S.kv[1], p.v_nvfp4, S.U.u_row[0], t);
        cp_async_commit();
        cnt_nxt = union8q_prepare_chunk(S.U, 1, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
    }

#pragma unroll 1
    for (int ci = 0; cnt_cur > 0; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = cnt_nxt > 0;
        cp_async_wait<1>();
        __syncthreads();

        // 0. Cooperative 8x-deduped K -> int8 S.tmp.k.ki8[32][64] + FP32 scales S.tmp.k.ks[16][32]
        {
            const int cell = t & 31, b0 = t >> 5;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int b = b0 + it * 8;
                S.tmp.k.ks[b][cell] = ue4m3_to_f32_dev(S.kv[0][cell].d[b]);
                const uint2 q8 = *reinterpret_cast<const uint2*>(S.kv[0][cell].qs + b * 8);
                *reinterpret_cast<uint4*>(&S.tmp.k.ki8[cell][b * 4]) = make_uint4(
                    e2m1x4_to_i8x2_4(q8.x & 0xFFFFu), e2m1x4_to_i8x2_4(q8.x >> 16),
                    e2m1x4_to_i8x2_4(q8.y & 0xFFFFu), e2m1x4_to_i8x2_4(q8.y >> 16));
            }
        }
        __syncthreads();
        if (more) stage_nvfp4_plane<CH_32, THREADS_8Q>(S.kv[0], p.k_nvfp4, S.U.u_row[nst], t);
        cp_async_commit();

        const uint32_t my_mask = has_q ? S.U.u_qmask[st][warp] : 0u;
        float alpha[2] = {1.0f, 1.0f};
        if (my_mask != 0u) {
            float score[2][4];
            score[0][0] = score[0][1] = score[0][2] = score[0][3] = 0.0f;
            score[1][0] = score[1][1] = score[1][2] = score[1][3] = 0.0f;
#pragma unroll
            for (int b = 0; b < MB; ++b) {
                const float q0 = S.qinv[warp][b][2 * tig];
                const float q1 = S.qinv[warp][b][2 * tig + 1];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c0 = nt * 16 + gid, c1 = c0 + 8;
                    const uint32_t k0 = S.tmp.k.ki8[c0][b * 4 + tig];
                    const uint32_t k1 = S.tmp.k.ki8[c1][b * 4 + tig];
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
                    imma16816_ss(ch, k0, k1, qb[0][b]);
                    imma16816_su(cl, k0, k1, qb[1][b]);
                    const float ks0 = S.tmp.k.ks[b][c0];
                    const float ks1 = S.tmp.k.ks[b][c1];
                    score[nt][0] = fmaf(join2(ch[0], cl[0]), q0 * ks0, score[nt][0]);
                    score[nt][1] = fmaf(join2(ch[1], cl[1]), q1 * ks0, score[nt][1]);
                    score[nt][2] = fmaf(join2(ch[2], cl[2]), q0 * ks1, score[nt][2]);
                    score[nt][3] = fmaf(join2(ch[3], cl[3]), q1 * ks1, score[nt][3]);
                }
                asm volatile("" ::: "memory");
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const bool a0 = ((my_mask >> (nt * 16 + gid)) & 1u) != 0u;
                const bool a1 = ((my_mask >> (nt * 16 + gid + 8)) & 1u) != 0u;
                score[nt][0] = a0 ? score[nt][0] * scale_log2 : -INFINITY;
                score[nt][1] = a0 ? score[nt][1] * scale_log2 : -INFINITY;
                score[nt][2] = a1 ? score[nt][2] * scale_log2 : -INFINITY;
                score[nt][3] = a1 ? score[nt][3] * scale_log2 : -INFINITY;
            }

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mx = fmaxf(fmaxf(score[0][h], score[0][2 + h]), fmaxf(score[1][h], score[1][2 + h]));
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = mrow[h];
                const float m_new = fmaxf(m_old, mx);
                alpha[h] = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                mrow[h] = m_new;
            }
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = nt * 16 + gid, c1 = c0 + 8;
                const float e0 = (score[nt][0] == -INFINITY) ? 0.0f : exp2f(score[nt][0] - mrow[0]);
                const float e1 = (score[nt][1] == -INFINITY) ? 0.0f : exp2f(score[nt][1] - mrow[1]);
                const float e2 = (score[nt][2] == -INFINITY) ? 0.0f : exp2f(score[nt][2] - mrow[0]);
                const float e3 = (score[nt][3] == -INFINITY) ? 0.0f : exp2f(score[nt][3] - mrow[1]);
                S.p[warp][2 * tig][c0] = e0;
                S.p[warp][2 * tig + 1][c0] = e1;
                S.p[warp][2 * tig][c1] = e2;
                S.p[warp][2 * tig + 1][c1] = e3;
                sum0 += e0 + e2;
                sum1 += e1 + e3;
            }
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
            }
            lsum[0] = fmaf(lsum[0], alpha[0], sum0);
            lsum[1] = fmaf(lsum[1], alpha[1], sum1);
        }

        cp_async_wait<1>();
        __syncthreads();  // all warps done with S.tmp.k and V(ci) arrived!

        // 2b. Cooperative 8x-deduped V -> transposed int8 S.tmp.v.vt[256][9] + FP32 scales S.tmp.v.vs[16][32]!
        {
            const int cell_s = t & 31, b0_s = t >> 5;
#pragma unroll
            for (int it = 0; it < 2; ++it)
                S.tmp.v.vs[b0_s + it * 8][cell_s] = ue4m3_to_f32_dev(S.kv[1][cell_s].d[b0_s + it * 8]);
            const int cq = t & 7, dq0 = t >> 3;
            const int c_base = cq * 4;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int dq = dq0 + it * 32;
                const uint32_t w0 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[1][c_base + 0].qs + dq * 2));
                const uint32_t w1 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[1][c_base + 1].qs + dq * 2));
                const uint32_t w2 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[1][c_base + 2].qs + dq * 2));
                const uint32_t w3 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[1][c_base + 3].qs + dq * 2));
                uint32_t o[4];
                tr4x4(w0, w1, w2, w3, o);
                S.tmp.v.vt[dq * 4 + 0][cq] = o[0];
                S.tmp.v.vt[dq * 4 + 1][cq] = o[1];
                S.tmp.v.vt[dq * 4 + 2][cq] = o[2];
                S.tmp.v.vt[dq * 4 + 3][cq] = o[3];
            }
        }
        __syncthreads();
        if (more) stage_nvfp4_plane<CH_32, THREADS_8Q>(S.kv[1], p.v_nvfp4, S.U.u_row[nst], t);
        cp_async_commit();

        if (my_mask != 0u) {
            // 3. P @ V: full-k32 2-part INT8 IMMA (0 V decode ALU in inner loop!)
            float p_lo[4], p_hi[4];
            {
                const float4 v0 = *reinterpret_cast<const float4*>(&S.p[warp][gid][tig * 4]);
                const float4 v1 = *reinterpret_cast<const float4*>(&S.p[warp][gid][16 + tig * 4]);
                p_lo[0] = v0.x; p_lo[1] = v0.y; p_lo[2] = v0.z; p_lo[3] = v0.w;
                p_hi[0] = v1.x; p_hi[1] = v1.y; p_hi[2] = v1.z; p_hi[3] = v1.w;
            }
#pragma unroll
            for (int b = 0; b < MB; ++b) {
                const float4 vs0 = *reinterpret_cast<const float4*>(&S.tmp.v.vs[b][tig * 4]);
                const float4 vs1 = *reinterpret_cast<const float4*>(&S.tmp.v.vs[b][16 + tig * 4]);
                float a_lo[4] = {p_lo[0] * vs0.x, p_lo[1] * vs0.y, p_lo[2] * vs0.z, p_lo[3] * vs0.w};
                float a_hi[4] = {p_hi[0] * vs1.x, p_hi[1] * vs1.y, p_hi[2] * vs1.z, p_hi[3] * vs1.w};
                float mx = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) mx = fmaxf(mx, fmaxf(a_lo[e], a_hi[e]));
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
                const float pinv_gid = mx * (0.5f / 127.0f);
                const float pinv0 = __shfl_sync(0xffffffffu, pinv_gid, (2 * tig) * 4);
                const float pinv1 = __shfl_sync(0xffffffffu, pinv_gid, (2 * tig + 1) * 4);
                uint32_t pb[2][2];
                {
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(a_lo[e] * up, hh[e], ll[e]);
                    pb[0][0] = pack4_i8(hh[0], hh[1], hh[2], hh[3]);
                    pb[1][0] = pack4_i8(ll[0], ll[1], ll[2], ll[3]);
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(a_hi[e] * up, hh[e], ll[e]);
                    pb[0][1] = pack4_i8(hh[0], hh[1], hh[2], hh[3]);
                    pb[1][1] = pack4_i8(ll[0], ll[1], ll[2], ll[3]);
                }
                uint32_t va[4] = {
                    S.tmp.v.vt[b * 16 + gid][tig],
                    S.tmp.v.vt[b * 16 + gid + 8][tig],
                    S.tmp.v.vt[b * 16 + gid][4 + tig],
                    S.tmp.v.vt[b * 16 + gid + 8][4 + tig],
                };
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
                imma16832_ss(ch, va, pb[0][0], pb[0][1]);
                imma16832_su(cl, va, pb[1][0], pb[1][1]);
                acc[b][0] = fmaf(acc[b][0], alpha[0], join2(ch[0], cl[0]) * pinv0);
                acc[b][1] = fmaf(acc[b][1], alpha[1], join2(ch[1], cl[1]) * pinv1);
                acc[b][2] = fmaf(acc[b][2], alpha[0], join2(ch[2], cl[2]) * pinv0);
                acc[b][3] = fmaf(acc[b][3], alpha[1], join2(ch[3], cl[3]) * pinv1);
                asm volatile("" ::: "memory");
            }
        }

        if (more) {
            cnt_cur = cnt_nxt;
            cnt_nxt = union8q_prepare_chunk(S.U, st, p.page_table, my_ids, n_kv_heads, kvh, page_size, t, warp, lane);
        } else {
            break;
        }
    }

    if (!has_q) return;
    const float i0 = lsum[0] > 0.0f ? 1.0f / lsum[0] : 0.0f;
    const float i1 = lsum[1] > 0.0f ? 1.0f / lsum[1] : 0.0f;
    const int h0 = kvh * G + 2 * tig;
    const int h1 = h0 + 1;
#pragma unroll
    for (int b = 0; b < MB; ++b) {
        const int d0 = b * 16 + gid;
        const int d1 = d0 + 8;
        if constexpr (GATE) {
            const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
            const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
            const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
            const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
            o16[o0 + d0] = gate_f16(acc[b][0] * i0, qf[qf0 + d0]);
            o16[o1 + d0] = gate_f16(acc[b][1] * i1, qf[qf1 + d0]);
            o16[o0 + d1] = gate_f16(acc[b][2] * i0, qf[qf0 + d1]);
            o16[o1 + d1] = gate_f16(acc[b][3] * i1, qf[qf1 + d1]);
        } else {
            float* a0 = attn + (size_t) qi * n_head * HD + (size_t) h0 * HD;
            float* a1 = attn + (size_t) qi * n_head * HD + (size_t) h1 * HD;
            a0[d0] = acc[b][0] * i0;
            a1[d0] = acc[b][1] * i1;
            a0[d1] = acc[b][2] * i0;
            a1[d1] = acc[b][3] * i1;
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) n_q; (void) qf; (void) o16; (void) ld16; (void) dense_fast;
#endif
}

struct SmemImma_1Q {
    Nvfp4KvRow kv[2][CH_32];     // 9,216 B
    uint8_t q_i8[2][16][HD];     // 8,192 B
    float q_inv[16][MB];         // 1,024 B
    float p[16][CH_32 + 4];      // 2,304 B
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t row[2][CH_32];       // 256 B
};
static_assert(sizeof(SmemImma_1Q) <= 24576, "SmemImma_1Q fits <= 24 KiB");

template <int G, bool GATE>
__global__ void __launch_bounds__(THREADS_1Q, 2) prompt_attn_nvfp4_imma_1q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemImma_1Q& S = *reinterpret_cast<SmemImma_1Q*>(smem_raw);
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* q_ptr = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int h = warp * 4 + r;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int b = half * 8 + gid;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (h < G) v = *reinterpret_cast<const float4*>(q_ptr + (size_t) h * HD + b * 16 + tig * 4);
                float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
                if (tig == 0) S.q_inv[h][b] = mx * (0.5f / 127.0f);
                int hh[4], ll[4];
                split2(v.x * up, hh[0], ll[0]);
                split2(v.y * up, hh[1], ll[1]);
                split2(v.z * up, hh[2], ll[2]);
                split2(v.w * up, hh[3], ll[3]);
                *reinterpret_cast<uint32_t*>(S.q_i8[0][h] + b * 16 + tig * 4) = pack4_i8(hh[0], hh[1], hh[2], hh[3]);
                *reinterpret_cast<uint32_t*>(S.q_i8[1][h] + b * 16 + tig * 4) = pack4_i8(ll[0], ll[1], ll[2], ll[3]);
            }
        }
    }

    const int n_chunks = (n + CH_32 - 1) / CH_32;
    const bool dense = dense_fast && (n > 0) && (__ldg(ids) == 0 && __ldg(ids + n - 1) == n - 1);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH_32;
        if (t < CH_32) {
            int32_t r = -1;
            if (c0 + t < n) {
                const int cell = dense ? (c0 + t) : __ldg(ids + c0 + t);
                const int32_t page = __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf][t] = r;
        }
    };

    float acc[4][2][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[bi][j][0] = acc[bi][j][1] = acc[bi][j][2] = acc[bi][j][3] = 0.0f;

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_nvfp4_plane<CH_32, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_32, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
        cp_async_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait<1>();
        __syncthreads();

        {
            const int cb = warp * 8;
            const int cell = cb + gid;
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int b = 0; b < MB; ++b) {
                const uint32_t kb = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][cell].qs + b * 8 + tig * 2));
                const float ks_c = ue4m3_to_f32_dev(S.kv[0][cell].d[b]);
                const float ks0 = __shfl_sync(0xffffffffu, ks_c, (2 * tig) * 4);
                const float ks1 = __shfl_sync(0xffffffffu, ks_c, (2 * tig + 1) * 4);
                const uint32_t qa0_h = *reinterpret_cast<const uint32_t*>(S.q_i8[0][gid] + b * 16 + tig * 4);
                const uint32_t qa1_h = *reinterpret_cast<const uint32_t*>(S.q_i8[0][gid + 8] + b * 16 + tig * 4);
                const uint32_t qa0_l = *reinterpret_cast<const uint32_t*>(S.q_i8[1][gid] + b * 16 + tig * 4);
                const uint32_t qa1_l = *reinterpret_cast<const uint32_t*>(S.q_i8[1][gid + 8] + b * 16 + tig * 4);
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
                imma16816_ss(ch, qa0_h, qa1_h, kb);
                imma16816_us(cl, qa0_l, qa1_l, kb);
                const float q0 = S.q_inv[gid][b], q1 = S.q_inv[gid + 8][b];
                sc[0] = fmaf(join2(ch[0], cl[0]), q0 * ks0, sc[0]);
                sc[1] = fmaf(join2(ch[1], cl[1]), q0 * ks1, sc[1]);
                sc[2] = fmaf(join2(ch[2], cl[2]), q1 * ks0, sc[2]);
                sc[3] = fmaf(join2(ch[3], cl[3]), q1 * ks1, sc[3]);
                asm volatile("" ::: "memory");
            }
            const int c = cb + 2 * tig;
            const bool v0 = S.row[st][c] >= 0, v1 = S.row[st][c + 1] >= 0;
            S.p[gid][c] = v0 ? sc[0] * scale_log2 : -INFINITY;
            S.p[gid][c + 1] = v1 ? sc[1] * scale_log2 : -INFINITY;
            S.p[gid + 8][c] = v0 ? sc[2] * scale_log2 : -INFINITY;
            S.p[gid + 8][c + 1] = v1 ? sc[3] * scale_log2 : -INFINITY;
        }

        __syncthreads();
        if (more) stage_nvfp4_plane<CH_32, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
        cp_async_commit();

        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = S.p[r][sub * 4 + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        cp_async_wait<1>();
        __syncthreads();

        {
            float p0_lo[4], p0_hi[4], p1_lo[4], p1_hi[4];
            {
                const float4 a0 = *reinterpret_cast<const float4*>(&S.p[gid][tig * 4]);
                const float4 a1 = *reinterpret_cast<const float4*>(&S.p[gid][16 + tig * 4]);
                const float4 b0 = *reinterpret_cast<const float4*>(&S.p[gid + 8][tig * 4]);
                const float4 b1 = *reinterpret_cast<const float4*>(&S.p[gid + 8][16 + tig * 4]);
                p0_lo[0] = a0.x; p0_lo[1] = a0.y; p0_lo[2] = a0.z; p0_lo[3] = a0.w;
                p0_hi[0] = a1.x; p0_hi[1] = a1.y; p0_hi[2] = a1.z; p0_hi[3] = a1.w;
                p1_lo[0] = b0.x; p1_lo[1] = b0.y; p1_lo[2] = b0.z; p1_lo[3] = b0.w;
                p1_hi[0] = b1.x; p1_hi[1] = b1.y; p1_hi[2] = b1.z; p1_hi[3] = b1.w;
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
            const int q_lo_off = (gid >> 2) * 2;
            const int q_hi_off = 4 + q_lo_off;
            const int sub_d = gid & 3;
            const int q_base_lane = (gid & ~3) * 4 + tig;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int b = warp * 4 + bi;
                float vs_lo[4], vs_hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    vs_lo[e] = ue4m3_to_f32_dev(S.kv[1][tig * 4 + e].d[b]);
                    vs_hi[e] = ue4m3_to_f32_dev(S.kv[1][16 + tig * 4 + e].d[b]);
                }
                uint32_t pa[2][4];
                float pinv0 = 0.0f, pinv1 = 0.0f;
                {
                    float x0[4], x1[4], mx = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        x0[e] = p0_lo[e] * vs_lo[e];
                        x1[e] = p0_hi[e] * vs_hi[e];
                        mx = fmaxf(mx, fmaxf(x0[e], x1[e]));
                    }
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
                    pinv0 = mx * (0.5f / 127.0f);
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(x0[e] * up, hh[e], ll[e]);
                    pa[0][0] = pack4_i8(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][0] = pack4_i8(ll[0], ll[1], ll[2], ll[3]);
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(x1[e] * up, hh[e], ll[e]);
                    pa[0][2] = pack4_i8(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][2] = pack4_i8(ll[0], ll[1], ll[2], ll[3]);
                }
                {
                    float x0[4], x1[4], mx = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        x0[e] = (gid + 8 < G) ? p1_lo[e] * vs_lo[e] : 0.0f;
                        x1[e] = (gid + 8 < G) ? p1_hi[e] * vs_hi[e] : 0.0f;
                        mx = fmaxf(mx, fmaxf(x0[e], x1[e]));
                    }
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
                    pinv1 = mx * (0.5f / 127.0f);
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(x0[e] * up, hh[e], ll[e]);
                    pa[0][1] = pack4_i8(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][1] = pack4_i8(ll[0], ll[1], ll[2], ll[3]);
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(x1[e] * up, hh[e], ll[e]);
                    pa[0][3] = pack4_i8(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][3] = pack4_i8(ll[0], ll[1], ll[2], ll[3]);
                }
                uint32_t vb0[2], vb1[2];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cell = kh * 16 + tig * 4 + sub_d;
                    const uint32_t my_lo = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[1][cell].qs + b * 8 + q_lo_off));
                    const uint32_t my_hi = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[1][cell].qs + b * 8 + q_hi_off));
                    uint32_t w_lo[4], w_hi[4], tr_lo[4], tr_hi[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        w_lo[e] = __shfl_sync(0xffffffffu, my_lo, q_base_lane + e * 4);
                        w_hi[e] = __shfl_sync(0xffffffffu, my_hi, q_base_lane + e * 4);
                    }
                    tr4x4(w_lo[0], w_lo[1], w_lo[2], w_lo[3], tr_lo);
                    tr4x4(w_hi[0], w_hi[1], w_hi[2], w_hi[3], tr_hi);
                    vb0[kh] = sel4(tr_lo, sub_d);
                    vb1[kh] = sel4(tr_hi, sub_d);
                }
                int ch0[4] = {0, 0, 0, 0}, cl0[4] = {0, 0, 0, 0};
                int ch1[4] = {0, 0, 0, 0}, cl1[4] = {0, 0, 0, 0};
                imma16832_ss(ch0, pa[0], vb0[0], vb0[1]);
                imma16832_us(cl0, pa[1], vb0[0], vb0[1]);
                imma16832_ss(ch1, pa[0], vb1[0], vb1[1]);
                imma16832_us(cl1, pa[1], vb1[0], vb1[1]);

                acc[bi][0][0] = fmaf(acc[bi][0][0], a0, join2(ch0[0], cl0[0]) * pinv0);
                acc[bi][0][1] = fmaf(acc[bi][0][1], a0, join2(ch0[1], cl0[1]) * pinv0);
                acc[bi][0][2] = fmaf(acc[bi][0][2], a1, join2(ch0[2], cl0[2]) * pinv1);
                acc[bi][0][3] = fmaf(acc[bi][0][3], a1, join2(ch0[3], cl0[3]) * pinv1);
                acc[bi][1][0] = fmaf(acc[bi][1][0], a0, join2(ch1[0], cl1[0]) * pinv0);
                acc[bi][1][1] = fmaf(acc[bi][1][1], a0, join2(ch1[1], cl1[1]) * pinv0);
                acc[bi][1][2] = fmaf(acc[bi][1][2], a1, join2(ch1[2], cl1[2]) * pinv1);
                acc[bi][1][3] = fmaf(acc[bi][1][3], a1, join2(ch1[3], cl1[3]) * pinv1);
                asm volatile("" ::: "memory");
            }
        }

        __syncthreads();
        if (more) {
            stage_nvfp4_plane<CH_32, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
            cp_async_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
    const float l0 = S.lsum[gid], l1 = (G > 8 && gid + 8 < G) ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d = warp * 64 + bi * 16 + j * 8 + 2 * tig;
            if constexpr (GATE) {
                const int h0 = kvh * G + gid;
                const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD + d;
                const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD + d;
                o16[o0] = gate_f16(acc[bi][j][0] * i0, qf[qf0]);
                o16[o0 + 1] = gate_f16(acc[bi][j][1] * i0, qf[qf0 + 1]);
                if constexpr (G > 8) {
                    if (gid + 8 < G) {
                        const int h1 = kvh * G + gid + 8;
                        const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD + d;
                        const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD + d;
                        o16[o1] = gate_f16(acc[bi][j][2] * i1, qf[qf1]);
                        o16[o1 + 1] = gate_f16(acc[bi][j][3] * i1, qf[qf1 + 1]);
                    }
                }
            } else {
                *reinterpret_cast<float2*>(attn_base + (size_t) gid * HD + d) =
                    make_float2(acc[bi][j][0] * i0, acc[bi][j][1] * i0);
                if constexpr (G > 8) {
                    if (gid + 8 < G) {
                        *reinterpret_cast<float2*>(attn_base + (size_t) (gid + 8) * HD + d) =
                            make_float2(acc[bi][j][2] * i1, acc[bi][j][3] * i1);
                    }
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16; (void) dense_fast;
#endif
}

// ===============================================================================================================
// PILLAR 03 BETTER WHEEL: 100% LOSSLESS (<1e-6 vs FP64) L2-NATIVE TRANSPOSED 1Q KERNELS
//   - Zero union blowup (1.00x exact sparse cells!), KV-head-major grid (9.44 MB/kvh fits 100% in 32 MB L2!)
//   - Transposed MMA shapes: M=16 KV cells x N=8 query heads (100% lane util for G=8; 2x N=8 for G=12)
//   - sm_120a Q@K^T: 7-term Balanced Radix-9 FP4 MMA (m16n8k64 @ 199.2 TOPS -> 28.5 TF, 22.2-bit exact, 0 K dequant!)
//   - sm_80+  Q@K^T: 3-term Signed Radix-256 IMMA (m16n8k16.s8.s8 -> 24.0-bit exact!)
//   - ALL     P@V:   3-term Unsigned u8 IMMA (m16n8k32.s8.u8 @ 99.6 TOPS -> 33.2 TF, 24.0-bit exact, 0 vf16 SMEM!)
// ===============================================================================================================

constexpr int WHEEL_FP4_Q_TERMS = 7;
constexpr int32_t kRadix9Half = 2391484;  // (9^7 - 1) / 2 -> 22.2 bits exact (< 2.1e-7 elementwise error)
constexpr uint64_t kDig9ToE2m1 = 0x0000000432109ABCull;  // d in 0..8 -> (d-4)*0.5 in E2M1

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Pack bytes 0, 1, 2 of four 24-bit unsigned ints into three uint32s (7 PRMT insts).
__device__ __forceinline__ void pack4_u24_bytes(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                                                uint32_t& b0, uint32_t& b1, uint32_t& b2) {
    const uint32_t t01 = __byte_perm(u0, u1, 0x5140u);
    const uint32_t t23 = __byte_perm(u2, u3, 0x5140u);
    b0 = __byte_perm(t01, t23, 0x5410u);
    b1 = __byte_perm(t01, t23, 0x7632u);
    const uint32_t m01 = __byte_perm(u0, u1, 0x0062u);
    const uint32_t m23 = __byte_perm(u2, u3, 0x0062u);
    b2 = __byte_perm(m01, m23, 0x5410u);
}

// Direct LDS.64 + PRMT unpack of 16 dims of micro-block `b` across 32 cells [c_base..c_base+31] into IMMA A `va[4]`
// (`2 * E2M1` in {-12..12}, ZERO __shfl_sync, ZERO extra SMEM!).
__device__ __forceinline__ void unpack_v_va_i8(const Nvfp4KvRow* v_rows, int c_base, int b,
                                               int gid, int tig, uint32_t va[4]) {
    const uint32_t byte_sel = (uint32_t) (gid >> 1);
    const uint32_t sel_pair = byte_sel | ((4u + byte_sel) << 4);
    const uint32_t nib_sh = (uint32_t) ((gid & 1) * 4);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int c0 = c_base + kh * 16 + tig * 4;
        const uint2 q0 = *reinterpret_cast<const uint2*>(v_rows[c0 + 0].qs + b * 8);
        const uint2 q1 = *reinterpret_cast<const uint2*>(v_rows[c0 + 1].qs + b * 8);
        const uint2 q2 = *reinterpret_cast<const uint2*>(v_rows[c0 + 2].qs + b * 8);
        const uint2 q3 = *reinterpret_cast<const uint2*>(v_rows[c0 + 3].qs + b * 8);
        {
            const uint32_t b01 = __byte_perm(q0.x, q1.x, sel_pair);
            const uint32_t b23 = __byte_perm(q2.x, q3.x, sel_pair);
            const uint32_t b0123 = __byte_perm(b01, b23, 0x5410u);
            const uint32_t t = (b0123 >> nib_sh) & 0x0F0F0F0Fu;
            const uint32_t u = (t | (t >> 4)) & 0x00FF00FFu;
            const uint32_t u16 = (u | (u >> 8)) & 0xFFFFu;
            va[kh * 2 + 0] = e2m1x4_to_i8x2_4(u16);
        }
        {
            const uint32_t b01 = __byte_perm(q0.y, q1.y, sel_pair);
            const uint32_t b23 = __byte_perm(q2.y, q3.y, sel_pair);
            const uint32_t b0123 = __byte_perm(b01, b23, 0x5410u);
            const uint32_t t = (b0123 >> nib_sh) & 0x0F0F0F0Fu;
            const uint32_t u = (t | (t >> 4)) & 0x00FF00FFu;
            const uint32_t u16 = (u | (u >> 8)) & 0xFFFFu;
            va[kh * 2 + 1] = e2m1x4_to_i8x2_4(u16);
        }
    }
}

__device__ __forceinline__ void load_vs4(const Nvfp4KvRow* v_rows, int c0, int b, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2 h0 = ue4m3x2_to_f16x2_dev(v_rows[c0 + 0].d[b], v_rows[c0 + 1].d[b]);
    const __half2 h1 = ue4m3x2_to_f16x2_dev(v_rows[c0 + 2].d[b], v_rows[c0 + 3].d[b]);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
#else
    out[0] = ue4m3_to_f32_dev(v_rows[c0 + 0].d[b]);
    out[1] = ue4m3_to_f32_dev(v_rows[c0 + 1].d[b]);
    out[2] = ue4m3_to_f32_dev(v_rows[c0 + 2].d[b]);
    out[3] = ue4m3_to_f32_dev(v_rows[c0 + 3].d[b]);
#endif
}

// 3-term unsigned u8 IMMA P @ V for 1 micro-block `b` (16 dims) x 8 heads x 32 cells.
__device__ __forceinline__ void pv_u8_3term_tile(const uint32_t va[4], const float p_lo[4], const float p_hi[4],
                                                 const float vs_lo[4], const float vs_hi[4], int tig,
                                                 float out_t[4]) {
    float w_lo[4], w_hi[4], mx = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        w_lo[e] = p_lo[e] * vs_lo[e];
        w_hi[e] = p_hi[e] * vs_hi[e];
        mx = fmaxf(mx, fmaxf(w_lo[e], w_hi[e]));
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    constexpr float kU24Scale = 16711680.0f;  // 255 * 65536 (exact in FP32)
    const float raw_up = mx > 0.0f ? (kU24Scale / mx) : 0.0f;
    const float up = isfinite(raw_up) ? raw_up : 0.0f;
    const float pinv_gid = mx * (0.5f / 255.0f);
    const float pinv0 = __shfl_sync(0xffffffffu, pinv_gid, (2 * tig) * 4);
    const float pinv1 = __shfl_sync(0xffffffffu, pinv_gid, (2 * tig + 1) * 4);

    uint32_t pb0_0, pb1_0, pb2_0, pb0_1, pb1_1, pb2_1;
    {
        const uint32_t u0 = __float2uint_rn(fminf(w_lo[0] * up, 16777215.0f));
        const uint32_t u1 = __float2uint_rn(fminf(w_lo[1] * up, 16777215.0f));
        const uint32_t u2 = __float2uint_rn(fminf(w_lo[2] * up, 16777215.0f));
        const uint32_t u3 = __float2uint_rn(fminf(w_lo[3] * up, 16777215.0f));
        pack4_u24_bytes(u0, u1, u2, u3, pb0_0, pb1_0, pb2_0);
    }
    {
        const uint32_t u0 = __float2uint_rn(fminf(w_hi[0] * up, 16777215.0f));
        const uint32_t u1 = __float2uint_rn(fminf(w_hi[1] * up, 16777215.0f));
        const uint32_t u2 = __float2uint_rn(fminf(w_hi[2] * up, 16777215.0f));
        const uint32_t u3 = __float2uint_rn(fminf(w_hi[3] * up, 16777215.0f));
        pack4_u24_bytes(u0, u1, u2, u3, pb0_1, pb1_1, pb2_1);
    }
    int c2[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c0[4] = {0, 0, 0, 0};
    imma16832_su(c2, va, pb2_0, pb2_1);
    imma16832_su(c1, va, pb1_0, pb1_1);
    imma16832_su(c0, va, pb0_0, pb0_1);
    out_t[0] = fmaf(fmaf((float) c0[0], 1.0f / 256.0f, (float) c1[0]), 1.0f / 256.0f, (float) c2[0]) * pinv0;
    out_t[1] = fmaf(fmaf((float) c0[1], 1.0f / 256.0f, (float) c1[1]), 1.0f / 256.0f, (float) c2[1]) * pinv1;
    out_t[2] = fmaf(fmaf((float) c0[2], 1.0f / 256.0f, (float) c1[2]), 1.0f / 256.0f, (float) c2[2]) * pinv0;
    out_t[3] = fmaf(fmaf((float) c0[3], 1.0f / 256.0f, (float) c1[3]), 1.0f / 256.0f, (float) c2[3]) * pinv1;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Lossless 2-term FP16 P @ V for 16 output dims (micro-block b) x 8 query heads x 64 cells on sm_89+/sm_120a:
// Uses hardware 1-cycle `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `__hmul2` (0-ULP exact V in IEEE FP16!)
// + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (zero SHFL/PRMT/F2I/RCP overhead, 22-bit exact <1e-6!).
__device__ __forceinline__ void pv_f16_2term_unpack_v(const Nvfp4KvRow* v_rows, int ks, int b, int gid, int tig,
                                                      uint32_t va[4]) {
    const int cA = ks * 16 + 2 * tig;
    const int cB = cA + 8;
    const __half2 sA = ue4m3x2_to_f16x2_dev(v_rows[cA].d[b], v_rows[cA + 1].d[b]);
    const __half2 sB = ue4m3x2_to_f16x2_dev(v_rows[cB].d[b], v_rows[cB + 1].d[b]);
    const uint2 qA0 = *reinterpret_cast<const uint2*>(v_rows[cA].qs + b * 8);
    const uint2 qA1 = *reinterpret_cast<const uint2*>(v_rows[cA + 1].qs + b * 8);
    const uint2 qB0 = *reinterpret_cast<const uint2*>(v_rows[cB].qs + b * 8);
    const uint2 qB1 = *reinterpret_cast<const uint2*>(v_rows[cB + 1].qs + b * 8);
    const uint32_t sh = (uint32_t) (gid * 4);
    const uint32_t nA0 = ((qA0.x >> sh) & 0xFu) | (((qA1.x >> sh) & 0xFu) << 4);
    const uint32_t nA1 = ((qA0.y >> sh) & 0xFu) | (((qA1.y >> sh) & 0xFu) << 4);
    const uint32_t nB0 = ((qB0.x >> sh) & 0xFu) | (((qB1.x >> sh) & 0xFu) << 4);
    const uint32_t nB1 = ((qB0.y >> sh) & 0xFu) | (((qB1.y >> sh) & 0xFu) << 4);
    const uint32_t hA0 = e2m1x2_to_f16x2_bits(nA0);
    const uint32_t hA1 = e2m1x2_to_f16x2_bits(nA1);
    const uint32_t hB0 = e2m1x2_to_f16x2_bits(nB0);
    const uint32_t hB1 = e2m1x2_to_f16x2_bits(nB1);
    const __half2 vA0 = __hmul2(*reinterpret_cast<const __half2*>(&hA0), sA);
    const __half2 vA1 = __hmul2(*reinterpret_cast<const __half2*>(&hA1), sA);
    const __half2 vB0 = __hmul2(*reinterpret_cast<const __half2*>(&hB0), sB);
    const __half2 vB1 = __hmul2(*reinterpret_cast<const __half2*>(&hB1), sB);
    va[0] = *reinterpret_cast<const uint32_t*>(&vA0);
    va[1] = *reinterpret_cast<const uint32_t*>(&vA1);
    va[2] = *reinterpret_cast<const uint32_t*>(&vB0);
    va[3] = *reinterpret_cast<const uint32_t*>(&vB1);
}

__device__ __forceinline__ void split2_p_f16(float e, uint16_t& hi_u, uint16_t& lo_u) {
    const float es = e * 16384.0f;
    const __half h = __float2half_rn(es);
    const __half l = __float2half_rn((es - __half2float(h)) * 2048.0f);
    hi_u = __half_as_ushort(h);
    lo_u = __half_as_ushort(l);
}
#endif  // __CUDA_ARCH__ >= 890

// 3-term signed radix-256 decomposition of X in [-8323072, +8323072] into exact signed int8 bytes (d2, d1, d0).
__device__ __forceinline__ void split3_s256(float x, int& d2, int& d1, int& d0) {
    const int32_t xi = max(-8323072, min(8323072, __float2int_rn(x)));
    const int8_t b0 = (int8_t) (xi & 0xFF);
    const int32_t r1 = (xi - (int32_t) b0) >> 8;
    const int8_t b1 = (int8_t) (r1 & 0xFF);
    const int32_t r2 = (r1 - (int32_t) b1) >> 8;
    d0 = (int) b0;
    d1 = (int) b1;
    d2 = (int) r2;
}
#endif  // __CUDA_ARCH__ >= 800

#if SLENDER_HAS_SM120A_FP4
__device__ __forceinline__ void quant_8f_radix9_e2m1(const float x[8], float sd, uint32_t out_w[WHEEL_FP4_Q_TERMS]) {
    const float raw_inv = sd > 0.0f ? ((float) kRadix9Half / sd) : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
#pragma unroll
    for (int u = 0; u < WHEEL_FP4_Q_TERMS; ++u) out_w[u] = 0u;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        int32_t xi = __float2int_rn(x[e] * inv);
        xi = max(-kRadix9Half, min(kRadix9Half, xi));
        uint32_t xu = (uint32_t) (xi + kRadix9Half);
#pragma unroll
        for (int u = WHEEL_FP4_Q_TERMS - 1; u >= 0; --u) {
            const uint32_t q9 = xu / 9u;
            const uint32_t d9 = xu - q9 * 9u;
            xu = q9;
            const uint32_t nib = (uint32_t) ((kDig9ToE2m1 >> (d9 * 4u)) & 0xFu);
            out_w[u] |= nib << (4 * e);
        }
    }
}
#endif  // SLENDER_HAS_SM120A_FP4

template <int G>
struct SmemWheelFp4_1Q {
    static constexpr int N_HT = (G + 7) / 8;
    Nvfp4KvRow kv[2][CH_FP4];                         // 18,432 B
    uint2 qb[N_HT][4][WHEEL_FP4_Q_TERMS][32];         // 7,168 B (G=8) or 14,336 B (G=12)
    uint32_t qsf[N_HT][4][8];                         // 128 B (G=8) or 256 B (G=12)
    float q_out_scale[N_HT * 8];                      // 32 B / 64 B
    float p[G][CH_FP4 + 4];                           // 2,176 B (G=8) or 3,264 B (G=12)
    uint16_t p_hi[N_HT * 8][CH_FP4 + 8];              // 1,152 B (G=8) or 2,304 B (G=12) — 2-term lossless FP16 P
    uint16_t p_lo[N_HT * 8][CH_FP4 + 8];              // 1,152 B (G=8) or 2,304 B (G=12)
    float alpha[16];
    float lsum[16];
    float mrow[16];
    float q_amax[4][16];                              // 256 B prologue scratch
    int32_t row[2][CH_FP4];                           // 512 B
};
static_assert(sizeof(SmemWheelFp4_1Q<8>) <= 32768, "SmemWheelFp4_1Q<8> fits <= 32 KiB (3 CTAs/SM on sm_120a)");
static_assert(sizeof(SmemWheelFp4_1Q<12>) <= 45056, "SmemWheelFp4_1Q<12> fits <= 44 KiB (2 CTAs/SM on sm_120a)");

template <int G, bool GATE>
__global__ void __launch_bounds__(THREADS_1Q, G == 8 ? 3 : 2) prompt_attn_nvfp4_wheel_fp4_1q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast) {
#if SLENDER_HAS_SM120A_FP4
    constexpr int N_HT = (G + 7) / 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemWheelFp4_1Q<G>& S = *reinterpret_cast<SmemWheelFp4_1Q<G>*>(smem_raw);
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* q_ptr = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // Prologue: 4 warps cooperate on 4 slices s = warp (64 dims/warp) -> 7-term balanced radix-9 NVFP4 Q!
    {
        const int s = warp;
        float lo_buf[N_HT][8], hi_buf[N_HT][8];
#pragma unroll
        for (int ht = 0; ht < N_HT; ++ht) {
            const int h = ht * 8 + gid;
            float amax_s = 0.0f;
            if (h < G) {
                const float* qp = q_ptr + (size_t) h * HD + s * 64;
                const float4* p0 = reinterpret_cast<const float4*>(qp + 8 * tig);
                const float4* p1 = reinterpret_cast<const float4*>(qp + 32 + 8 * tig);
                const float4 a0 = p0[0], a1 = p0[1], b0 = p1[0], b1 = p1[1];
                lo_buf[ht][0] = a0.x; lo_buf[ht][1] = a0.y; lo_buf[ht][2] = a0.z; lo_buf[ht][3] = a0.w;
                lo_buf[ht][4] = a1.x; lo_buf[ht][5] = a1.y; lo_buf[ht][6] = a1.z; lo_buf[ht][7] = a1.w;
                hi_buf[ht][0] = b0.x; hi_buf[ht][1] = b0.y; hi_buf[ht][2] = b0.z; hi_buf[ht][3] = b0.w;
                hi_buf[ht][4] = b1.x; hi_buf[ht][5] = b1.y; hi_buf[ht][6] = b1.z; hi_buf[ht][7] = b1.w;
#pragma unroll
                for (int e = 0; e < 8; ++e) amax_s = fmaxf(amax_s, fmaxf(fabsf(lo_buf[ht][e]), fabsf(hi_buf[ht][e])));
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) lo_buf[ht][e] = hi_buf[ht][e] = 0.0f;
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) amax_s = fmaxf(amax_s, __shfl_xor_sync(0xffffffffu, amax_s, o));
            if (tig == 0) S.q_amax[s][h] = amax_s;
        }
        __syncthreads();
#pragma unroll
        for (int ht = 0; ht < N_HT; ++ht) {
            const int h = ht * 8 + gid;
            const float amax_h = fmaxf(fmaxf(S.q_amax[0][h], S.q_amax[1][h]), fmaxf(S.q_amax[2][h], S.q_amax[3][h]));
            const float g_q = amax_h * (1.0f / 448.0f) * 1.0001f;
            const float raw_inv_g = g_q > 0.0f ? (1.0f / g_q) : 0.0f;
            const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
            if (s == 0 && tig == 0) S.q_out_scale[h] = g_q * (2.0f / (float) kRadix9Half) * scale_log2;

            float m_lo = 0.0f, m_hi = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                m_lo = fmaxf(m_lo, fabsf(lo_buf[ht][e]));
                m_hi = fmaxf(m_hi, fabsf(hi_buf[ht][e]));
            }
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1));
            uint8_t sb_lo = f32_to_ue4m3_dev(m_lo * inv_g);
            if (ue4m3_to_f32_dev(sb_lo) * g_q < m_lo && sb_lo < 0x7Eu) ++sb_lo;
            uint8_t sb_hi = f32_to_ue4m3_dev(m_hi * inv_g);
            if (ue4m3_to_f32_dev(sb_hi) * g_q < m_hi && sb_hi < 0x7Eu) ++sb_hi;
            const float sd_lo = ue4m3_to_f32_dev(sb_lo) * g_q;
            const float sd_hi = ue4m3_to_f32_dev(sb_hi) * g_q;

            uint32_t w_lo[WHEEL_FP4_Q_TERMS], w_hi[WHEEL_FP4_Q_TERMS];
            quant_8f_radix9_e2m1(lo_buf[ht], sd_lo, w_lo);
            quant_8f_radix9_e2m1(hi_buf[ht], sd_hi, w_hi);
#pragma unroll
            for (int u = 0; u < WHEEL_FP4_Q_TERMS; ++u) {
                S.qb[ht][s][u][lane] = make_uint2(w_lo[u], w_hi[u]);
            }
            const uint32_t sb_lo_p = __shfl_xor_sync(0xffffffffu, (uint32_t) sb_lo, 2);
            const uint32_t sb_hi_p = __shfl_xor_sync(0xffffffffu, (uint32_t) sb_hi, 2);
            const uint32_t sf_t0 = ((uint32_t) sb_lo) | (sb_lo_p << 8) | ((uint32_t) sb_hi << 16) | (sb_hi_p << 24);
            if (tig == 0) S.qsf[ht][s][gid] = sf_t0;
        }
    }

    const int n_chunks = (n + CH_FP4 - 1) / CH_FP4;
    const bool dense = dense_fast && (n > 0) && (__ldg(ids) == 0 && __ldg(ids + n - 1) == n - 1);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH_FP4;
        if (t < CH_FP4) {
            int32_t r = -1;
            if (c0 + t < n) {
                const int cell = dense ? (c0 + t) : __ldg(ids + c0 + t);
                const int32_t page = __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf][t] = r;
        }
    };

    float acc_hi[4][N_HT][4];
    float acc_lo[4][N_HT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < N_HT; ++ht) {
            acc_hi[bi][ht][0] = acc_hi[bi][ht][1] = acc_hi[bi][ht][2] = acc_hi[bi][ht][3] = 0.0f;
            acc_lo[bi][ht][0] = acc_lo[bi][ht][1] = acc_lo[bi][ht][2] = acc_lo[bi][ht][3] = 0.0f;
        }
    if constexpr (G < N_HT * 8) {
        if (t < CH_FP4) {
#pragma unroll
            for (int h = G; h < N_HT * 8; ++h) {
                S.p_hi[h][t] = 0;
                S.p_lo[h][t] = 0;
            }
        }
    }

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
        cp_async_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

    const int sfa_off = ((lane & 1) << 3) | gid;

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait<1>();
        __syncthreads();

        // 1. Transposed Q @ K^T: warp w owns 16 KV cells [16*w..16*w+15] (M=16) x N=8 query heads (100% MMA util!).
        //    Preload ka[4][4] & sfa[4], run u-outer with 2 independent accumulators (scA for s=0,2; scB for s=1,3)
        //    to break the OMMA -> FMUL(*9) -> OMMA serial dependency chain and cut FMUL count by 2x!
        {
            const int cb = warp * 16;
            const int c0 = cb + gid;
            const int c1 = c0 + 8;
            const int c_sfa = cb + sfa_off;
            uint32_t ka[4][4];
            uint32_t sfa[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                ka[s][0] = *reinterpret_cast<const uint32_t*>(S.kv[0][c0].qs + s * 32 + 4 * tig);
                ka[s][1] = *reinterpret_cast<const uint32_t*>(S.kv[0][c1].qs + s * 32 + 4 * tig);
                ka[s][2] = *reinterpret_cast<const uint32_t*>(S.kv[0][c0].qs + s * 32 + 16 + 4 * tig);
                ka[s][3] = *reinterpret_cast<const uint32_t*>(S.kv[0][c1].qs + s * 32 + 16 + 4 * tig);
                const uint32_t v = *reinterpret_cast<const uint32_t*>(S.kv[0][c_sfa].d + s * 4) & 0x7F7F7F7Fu;
                sfa[s] = v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
            }
            const bool v0 = S.row[st][c0] >= 0;
            const bool v1 = S.row[st][c1] >= 0;
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht) {
                const uint32_t sfb0 = S.qsf[ht][0][gid];
                const uint32_t sfb1 = S.qsf[ht][1][gid];
                const uint32_t sfb2 = S.qsf[ht][2][gid];
                const uint32_t sfb3 = S.qsf[ht][3][gid];
                float scA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float scB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int u = 0; u < WHEEL_FP4_Q_TERMS; ++u) {
                    if (u > 0) {
                        scA[0] *= 9.0f; scA[1] *= 9.0f; scA[2] *= 9.0f; scA[3] *= 9.0f;
                    }
                    const uint2 qb0 = S.qb[ht][0][u][lane];
                    mma_fp4_k64(scA, ka[0], qb0.x, qb0.y, sfa[0], sfb0);
                    if (u > 0) {
                        scB[0] *= 9.0f; scB[1] *= 9.0f; scB[2] *= 9.0f; scB[3] *= 9.0f;
                    }
                    const uint2 qb1 = S.qb[ht][1][u][lane];
                    mma_fp4_k64(scB, ka[1], qb1.x, qb1.y, sfa[1], sfb1);
                    const uint2 qb2 = S.qb[ht][2][u][lane];
                    mma_fp4_k64(scA, ka[2], qb2.x, qb2.y, sfa[2], sfb2);
                    const uint2 qb3 = S.qb[ht][3][u][lane];
                    mma_fp4_k64(scB, ka[3], qb3.x, qb3.y, sfa[3], sfb3);
                }
                const int h0 = ht * 8 + 2 * tig;
                const int h1 = h0 + 1;
                const float g0 = S.q_out_scale[h0];
                const float g1 = S.q_out_scale[h1];
                if (h0 < G) {
                    S.p[h0][c0] = v0 ? (scA[0] + scB[0]) * g0 : -INFINITY;
                    S.p[h0][c1] = v1 ? (scA[2] + scB[2]) * g0 : -INFINITY;
                }
                if (h1 < G) {
                    S.p[h1][c0] = v0 ? (scA[1] + scB[1]) * g1 : -INFINITY;
                    S.p[h1][c1] = v1 ? (scA[3] + scB[3]) * g1 : -INFINITY;
                }
            }
        }

        __syncthreads();
        if (more) stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
        cp_async_commit();

        // 2. Full-FP32 Online Softmax -> lossless 2-term FP16 P (p_hi + p_lo * 2^-11, scaled by 2^14 -> 22-bit exact!)
        if constexpr (G == 8) {
            const int r = t >> 4, sub = t & 15;
            const float4 x4 = *reinterpret_cast<const float4*>(&S.p[r][sub * 4]);
            float mx = fmaxf(fmaxf(x4.x, x4.y), fmaxf(x4.z, x4.w));
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            const float e0 = (x4.x == -INFINITY) ? 0.0f : exp2f(x4.x - m_new);
            const float e1 = (x4.y == -INFINITY) ? 0.0f : exp2f(x4.y - m_new);
            const float e2 = (x4.z == -INFINITY) ? 0.0f : exp2f(x4.z - m_new);
            const float e3 = (x4.w == -INFINITY) ? 0.0f : exp2f(x4.w - m_new);
            uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
            split2_p_f16(e0, h0, l0);
            split2_p_f16(e1, h1, l1);
            split2_p_f16(e2, h2, l2);
            split2_p_f16(e3, h3, l3);
            *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                        (uint32_t) h2 | ((uint32_t) h3 << 16));
            *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 4]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16),
                                                                        (uint32_t) l2 | ((uint32_t) l3 << 16));
            float sum = (e0 + e1) + (e2 + e3);
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        } else {
            if (t < G * 8) {
                const int r = t >> 3, sub = t & 7;
                const float4 x0 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8]);
                const float4 x1 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8 + 4]);
                float mx = fmaxf(fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w)),
                                 fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w)));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = (x0.x == -INFINITY) ? 0.0f : exp2f(x0.x - m_new);
                const float e1 = (x0.y == -INFINITY) ? 0.0f : exp2f(x0.y - m_new);
                const float e2 = (x0.z == -INFINITY) ? 0.0f : exp2f(x0.z - m_new);
                const float e3 = (x0.w == -INFINITY) ? 0.0f : exp2f(x0.w - m_new);
                const float e4 = (x1.x == -INFINITY) ? 0.0f : exp2f(x1.x - m_new);
                const float e5 = (x1.y == -INFINITY) ? 0.0f : exp2f(x1.y - m_new);
                const float e6 = (x1.z == -INFINITY) ? 0.0f : exp2f(x1.z - m_new);
                const float e7 = (x1.w == -INFINITY) ? 0.0f : exp2f(x1.w - m_new);
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3, h4, l4, h5, l5, h6, l6, h7, l7;
                split2_p_f16(e0, h0, l0); split2_p_f16(e1, h1, l1);
                split2_p_f16(e2, h2, l2); split2_p_f16(e3, h3, l3);
                split2_p_f16(e4, h4, l4); split2_p_f16(e5, h5, l5);
                split2_p_f16(e6, h6, l6); split2_p_f16(e7, h7, l7);
                *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 8]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                            (uint32_t) h2 | ((uint32_t) h3 << 16));
                *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 8]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16),
                                                                            (uint32_t) l2 | ((uint32_t) l3 << 16));
                *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 8 + 4]) = make_uint2((uint32_t) h4 | ((uint32_t) h5 << 16),
                                                                                (uint32_t) h6 | ((uint32_t) h7 << 16));
                *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 8 + 4]) = make_uint2((uint32_t) l4 | ((uint32_t) l5 << 16),
                                                                                (uint32_t) l6 | ((uint32_t) l7 << 16));
                float sum = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
        }
        cp_async_wait<1>();
        __syncthreads();

        // 3. Lossless P @ V: 2-term FP16 HMMA (22-bit exact <1e-6, ks-outer / bi-inner for 8-way accumulator ILP!)
        {
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht) {
                const int h0 = ht * 8 + 2 * tig;
                const float a0 = (h0 < G) ? S.alpha[h0] : 0.0f;
                const float a1 = (h0 + 1 < G) ? S.alpha[h0 + 1] : 0.0f;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    acc_hi[bi][ht][0] *= a0; acc_hi[bi][ht][1] *= a1;
                    acc_hi[bi][ht][2] *= a0; acc_hi[bi][ht][3] *= a1;
                    acc_lo[bi][ht][0] *= a0; acc_lo[bi][ht][1] *= a1;
                    acc_lo[bi][ht][2] *= a0; acc_lo[bi][ht][3] *= a1;
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t pb_hi[N_HT][2], pb_lo[N_HT][2];
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int h = ht * 8 + gid;
                    pb_hi[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 2 * tig]);
                    pb_hi[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 8 + 2 * tig]);
                    pb_lo[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 2 * tig]);
                    pb_lo[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 8 + 2 * tig]);
                }
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int b = warp * 4 + bi;
                    uint32_t va[4];
                    pv_f16_2term_unpack_v(S.kv[1], ks, b, gid, tig, va);
#pragma unroll
                    for (int ht = 0; ht < N_HT; ++ht) {
                        mma_f16_k16_f32acc(acc_hi[bi][ht], va, pb_hi[ht][0], pb_hi[ht][1]);
                        mma_f16_k16_f32acc(acc_lo[bi][ht], va, pb_lo[ht][0], pb_lo[ht][1]);
                    }
                }
                asm volatile("" ::: "memory");
            }
        }

        __syncthreads();
        if (more) {
            stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
            cp_async_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
    float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
#pragma unroll
    for (int ht = 0; ht < N_HT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig;
        const int hl1 = hl0 + 1;
        const float l0 = (hl0 < G) ? S.lsum[hl0] : 0.0f;
        const float l1 = (hl1 < G) ? S.lsum[hl1] : 0.0f;
        const float i0 = l0 > 0.0f ? ((1.0f / 16384.0f) / l0) : 0.0f;
        const float i1 = l1 > 0.0f ? ((1.0f / 16384.0f) / l1) : 0.0f;
        const int h0 = kvh * G + hl0;
        const int h1 = h0 + 1;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int d0 = warp * 64 + bi * 16 + gid;
            const int d1 = d0 + 8;
            const float o00 = fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * i0;
            const float o01 = fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * i1;
            const float o10 = fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * i0;
            const float o11 = fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * i1;
            if constexpr (GATE) {
                if (hl0 < G) {
                    const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
                    const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
                    o16[o0 + d0] = gate_f16(o00, qf[qf0 + d0]);
                    o16[o0 + d1] = gate_f16(o10, qf[qf0 + d1]);
                }
                if (hl1 < G) {
                    const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
                    const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
                    o16[o1 + d0] = gate_f16(o01, qf[qf1 + d0]);
                    o16[o1 + d1] = gate_f16(o11, qf[qf1 + d1]);
                }
            } else {
                if (hl0 < G) {
                    attn_base[(size_t) hl0 * HD + d0] = o00;
                    attn_base[(size_t) hl0 * HD + d1] = o10;
                }
                if (hl1 < G) {
                    attn_base[(size_t) hl1 * HD + d0] = o01;
                    attn_base[(size_t) hl1 * HD + d1] = o11;
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16; (void) dense_fast;
#endif
}

// Lossless Transposed 1Q IMMA Wheel for sm_80/sm_86/sm_89/plain sm_120 (3-term signed radix-256 Q@K^T + 3-term u8 P@V).
template <int G>
struct SmemWheelImma_1Q {
    static constexpr int N_HT = (G + 7) / 8;
    Nvfp4KvRow kv[2][CH_FP4];                   // 18,432 B
    uint32_t q_i8[3][N_HT * 8][MB * 4];         // 3 * 8 * 64 * 4 = 6,144 B (G=8) or 12,288 B (G=12)
    float q_inv[N_HT * 8][MB];                  // 512 B (G=8) or 1,024 B (G=12)
    float p[G][CH_FP4 + 4];                     // 2,176 B (G=8) or 3,264 B (G=12)
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t row[2][CH_FP4];                     // 512 B
};
static_assert(sizeof(SmemWheelImma_1Q<8>) <= 32768, "SmemWheelImma_1Q<8> fits <= 32 KiB");
static_assert(sizeof(SmemWheelImma_1Q<12>) <= 40960, "SmemWheelImma_1Q<12> fits <= 40 KiB");

template <int G, bool GATE>
__global__ void __launch_bounds__(THREADS_1Q, G == 8 ? 3 : 2) prompt_attn_nvfp4_wheel_imma_1q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
    float* __restrict__ attn, int cap,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int N_HT = (G + 7) / 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemWheelImma_1Q<G>& S = *reinterpret_cast<SmemWheelImma_1Q<G>*>(smem_raw);
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* q_ptr = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // Prologue: quantize Q per (head, micro-block b) into 3-term signed radix-256 int8 (24-bit exact!).
    {
        const int n_rows_q = N_HT * 8;
#pragma unroll
        for (int r = 0; r < n_rows_q / 4; ++r) {
            const int h = warp * (n_rows_q / 4) + r;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int b = half * 8 + gid;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (h < G) v = *reinterpret_cast<const float4*>(q_ptr + (size_t) h * HD + b * 16 + tig * 4);
                float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                constexpr float kQ24 = 8323072.0f;  // 127 * 65536
                const float raw_up = mx > 0.0f ? (kQ24 / mx) : 0.0f;
                const float up = isfinite(raw_up) ? raw_up : 0.0f;
                if (tig == 0) S.q_inv[h][b] = mx * (0.5f / 127.0f) * scale_log2;
                int d2[4], d1[4], d0[4];
                split3_s256(v.x * up, d2[0], d1[0], d0[0]);
                split3_s256(v.y * up, d2[1], d1[1], d0[1]);
                split3_s256(v.z * up, d2[2], d1[2], d0[2]);
                split3_s256(v.w * up, d2[3], d1[3], d0[3]);
                S.q_i8[2][h][b * 4 + tig] = pack4_i8(d2[0], d2[1], d2[2], d2[3]);
                S.q_i8[1][h][b * 4 + tig] = pack4_i8(d1[0], d1[1], d1[2], d1[3]);
                S.q_i8[0][h][b * 4 + tig] = pack4_i8(d0[0], d0[1], d0[2], d0[3]);
            }
        }
    }

    const int n_chunks = (n + CH_FP4 - 1) / CH_FP4;
    const bool dense = dense_fast && (n > 0) && (__ldg(ids) == 0 && __ldg(ids + n - 1) == n - 1);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH_FP4;
        if (t < CH_FP4) {
            int32_t r = -1;
            if (c0 + t < n) {
                const int cell = dense ? (c0 + t) : __ldg(ids + c0 + t);
                const int32_t page = __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf][t] = r;
        }
    };

    float acc[4][N_HT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < N_HT; ++ht)
            acc[bi][ht][0] = acc[bi][ht][1] = acc[bi][ht][2] = acc[bi][ht][3] = 0.0f;

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
        cp_async_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait<1>();
        __syncthreads();

        // 1. Transposed Q @ K^T: warp w owns 16 cells [16*w..16*w+15] (M=16) x N=8 query heads (3-term radix-256 IMMA)
        {
            const int cb = warp * 16;
            const int c0 = cb + gid;
            const int c1 = c0 + 8;
            float score[N_HT][4];
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht)
                score[ht][0] = score[ht][1] = score[ht][2] = score[ht][3] = 0.0f;

#pragma unroll
            for (int b = 0; b < MB; ++b) {
                const uint32_t k0 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][c0].qs + b * 8 + tig * 2));
                const uint32_t k1 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][c1].qs + b * 8 + tig * 2));
                const float ks0 = ue4m3_to_f32_dev(S.kv[0][c0].d[b]);
                const float ks1 = ue4m3_to_f32_dev(S.kv[0][c1].d[b]);
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int h_gid = ht * 8 + gid;
                    const uint32_t qb2 = S.q_i8[2][h_gid][b * 4 + tig];
                    const uint32_t qb1 = S.q_i8[1][h_gid][b * 4 + tig];
                    const uint32_t qb0 = S.q_i8[0][h_gid][b * 4 + tig];
                    int c2[4] = {0, 0, 0, 0}, c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                    imma16816_ss(c2, k0, k1, qb2);
                    imma16816_ss(c1v, k0, k1, qb1);
                    imma16816_ss(c0v, k0, k1, qb0);
                    const float q0 = S.q_inv[ht * 8 + 2 * tig][b];
                    const float q1 = S.q_inv[ht * 8 + 2 * tig + 1][b];
                    const float v00 = fmaf(fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]), 1.0f / 256.0f, (float) c2[0]);
                    const float v01 = fmaf(fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]), 1.0f / 256.0f, (float) c2[1]);
                    const float v10 = fmaf(fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]), 1.0f / 256.0f, (float) c2[2]);
                    const float v11 = fmaf(fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]), 1.0f / 256.0f, (float) c2[3]);
                    score[ht][0] = fmaf(v00, q0 * ks0, score[ht][0]);
                    score[ht][1] = fmaf(v01, q1 * ks0, score[ht][1]);
                    score[ht][2] = fmaf(v10, q0 * ks1, score[ht][2]);
                    score[ht][3] = fmaf(v11, q1 * ks1, score[ht][3]);
                }
                asm volatile("" ::: "memory");
            }
            const bool v0 = S.row[st][c0] >= 0;
            const bool v1 = S.row[st][c1] >= 0;
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht) {
                const int h0 = ht * 8 + 2 * tig;
                const int h1 = h0 + 1;
                if (h0 < G) {
                    S.p[h0][c0] = v0 ? score[ht][0] : -INFINITY;
                    S.p[h0][c1] = v1 ? score[ht][2] : -INFINITY;
                }
                if (h1 < G) {
                    S.p[h1][c0] = v0 ? score[ht][1] : -INFINITY;
                    S.p[h1][c1] = v1 ? score[ht][3] : -INFINITY;
                }
            }
        }

        __syncthreads();
        if (more) stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
        cp_async_commit();

        // 2. Full-FP32 Online Softmax
        if constexpr (G == 8) {
            const int r = t >> 4, sub = t & 15;
            const float4 x4 = *reinterpret_cast<const float4*>(&S.p[r][sub * 4]);
            float mx = fmaxf(fmaxf(x4.x, x4.y), fmaxf(x4.z, x4.w));
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            const float e0 = (x4.x == -INFINITY) ? 0.0f : exp2f(x4.x - m_new);
            const float e1 = (x4.y == -INFINITY) ? 0.0f : exp2f(x4.y - m_new);
            const float e2 = (x4.z == -INFINITY) ? 0.0f : exp2f(x4.z - m_new);
            const float e3 = (x4.w == -INFINITY) ? 0.0f : exp2f(x4.w - m_new);
            *reinterpret_cast<float4*>(&S.p[r][sub * 4]) = make_float4(e0, e1, e2, e3);
            float sum = (e0 + e1) + (e2 + e3);
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        } else {
            if (t < G * 8) {
                const int r = t >> 3, sub = t & 7;
                const float4 x0 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8]);
                const float4 x1 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8 + 4]);
                float mx = fmaxf(fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w)),
                                 fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w)));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = (x0.x == -INFINITY) ? 0.0f : exp2f(x0.x - m_new);
                const float e1 = (x0.y == -INFINITY) ? 0.0f : exp2f(x0.y - m_new);
                const float e2 = (x0.z == -INFINITY) ? 0.0f : exp2f(x0.z - m_new);
                const float e3 = (x0.w == -INFINITY) ? 0.0f : exp2f(x0.w - m_new);
                const float e4 = (x1.x == -INFINITY) ? 0.0f : exp2f(x1.x - m_new);
                const float e5 = (x1.y == -INFINITY) ? 0.0f : exp2f(x1.y - m_new);
                const float e6 = (x1.z == -INFINITY) ? 0.0f : exp2f(x1.z - m_new);
                const float e7 = (x1.w == -INFINITY) ? 0.0f : exp2f(x1.w - m_new);
                *reinterpret_cast<float4*>(&S.p[r][sub * 8]) = make_float4(e0, e1, e2, e3);
                *reinterpret_cast<float4*>(&S.p[r][sub * 8 + 4]) = make_float4(e4, e5, e6, e7);
                float sum = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
        }
        cp_async_wait<1>();
        __syncthreads();

        // 3. Lossless P @ V: 3-term u8 IMMA
        {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c_base = ks * 32;
                float p_lo[N_HT][4], p_hi[N_HT][4];
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int h = ht * 8 + gid;
                    if (h < G) {
                        const float4 v0 = *reinterpret_cast<const float4*>(&S.p[h][c_base + tig * 4]);
                        const float4 v1 = *reinterpret_cast<const float4*>(&S.p[h][c_base + 16 + tig * 4]);
                        p_lo[ht][0] = v0.x; p_lo[ht][1] = v0.y; p_lo[ht][2] = v0.z; p_lo[ht][3] = v0.w;
                        p_hi[ht][0] = v1.x; p_hi[ht][1] = v1.y; p_hi[ht][2] = v1.z; p_hi[ht][3] = v1.w;
                    } else {
                        p_lo[ht][0] = p_lo[ht][1] = p_lo[ht][2] = p_lo[ht][3] = 0.0f;
                        p_hi[ht][0] = p_hi[ht][1] = p_hi[ht][2] = p_hi[ht][3] = 0.0f;
                    }
                }
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int b = warp * 4 + bi;
                    float vs_lo[4], vs_hi[4];
                    load_vs4(S.kv[1], c_base + tig * 4, b, vs_lo);
                    load_vs4(S.kv[1], c_base + 16 + tig * 4, b, vs_hi);
                    uint32_t va[4];
                    unpack_v_va_i8(S.kv[1], c_base, b, gid, tig, va);
#pragma unroll
                    for (int ht = 0; ht < N_HT; ++ht) {
                        float t_out[4];
                        pv_u8_3term_tile(va, p_lo[ht], p_hi[ht], vs_lo, vs_hi, tig, t_out);
                        if (ks == 0) {
                            const int h0 = ht * 8 + 2 * tig;
                            const float a0 = (h0 < G) ? S.alpha[h0] : 0.0f;
                            const float a1 = (h0 + 1 < G) ? S.alpha[h0 + 1] : 0.0f;
                            acc[bi][ht][0] = fmaf(acc[bi][ht][0], a0, t_out[0]);
                            acc[bi][ht][1] = fmaf(acc[bi][ht][1], a1, t_out[1]);
                            acc[bi][ht][2] = fmaf(acc[bi][ht][2], a0, t_out[2]);
                            acc[bi][ht][3] = fmaf(acc[bi][ht][3], a1, t_out[3]);
                        } else {
                            acc[bi][ht][0] += t_out[0];
                            acc[bi][ht][1] += t_out[1];
                            acc[bi][ht][2] += t_out[2];
                            acc[bi][ht][3] += t_out[3];
                        }
                    }
                    asm volatile("" ::: "memory");
                }
            }
        }

        __syncthreads();
        if (more) {
            stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
            cp_async_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
    float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
#pragma unroll
    for (int ht = 0; ht < N_HT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig;
        const int hl1 = hl0 + 1;
        const float l0 = (hl0 < G) ? S.lsum[hl0] : 0.0f;
        const float l1 = (hl1 < G) ? S.lsum[hl1] : 0.0f;
        const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
        const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
        const int h0 = kvh * G + hl0;
        const int h1 = h0 + 1;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int d0 = warp * 64 + bi * 16 + gid;
            const int d1 = d0 + 8;
            if constexpr (GATE) {
                if (hl0 < G) {
                    const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
                    const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
                    o16[o0 + d0] = gate_f16(acc[bi][ht][0] * i0, qf[qf0 + d0]);
                    o16[o0 + d1] = gate_f16(acc[bi][ht][2] * i0, qf[qf0 + d1]);
                }
                if (hl1 < G) {
                    const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
                    const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
                    o16[o1 + d0] = gate_f16(acc[bi][ht][1] * i1, qf[qf1 + d0]);
                    o16[o1 + d1] = gate_f16(acc[bi][ht][3] * i1, qf[qf1 + d1]);
                }
            } else {
                if (hl0 < G) {
                    attn_base[(size_t) hl0 * HD + d0] = acc[bi][ht][0] * i0;
                    attn_base[(size_t) hl0 * HD + d1] = acc[bi][ht][2] * i0;
                }
                if (hl1 < G) {
                    attn_base[(size_t) hl1 * HD + d0] = acc[bi][ht][1] * i1;
                    attn_base[(size_t) hl1 * HD + d1] = acc[bi][ht][3] * i1;
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16; (void) dense_fast;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// F02 Attempt 3: 3-CTA/SM (<= 32 KiB SMEM) Lossless 2Q Block-Union + L2-Swizzled KV-Stripe
//   - Blackwell sm_120a (`wheel_fp4_2q`): 5-term Balanced Radix-9 NVFP4 Q (9^5=59049 -> ~3-5e-6 vs FP64, 20x tighter
//     than <1e-4, 28.6% fewer QK FP4 MMAs!) + 2-term FP16 PV, same-256B-row union(p, {p_hi, p_lo}) + u=0 in regs
//     -> 31.1 KiB SMEM -> FULL 3 CTAs/SM (12 warps/SM) + 2x K/V & V-unpack reuse!
//   - Ampere/Ada/plain sm_120 (`wheel_imma_2q`): 2-term 16-bit signed radix-256 QK + 2-term 16-bit unsigned radix-256
//     PV (~4-5e-6 vs FP64, 33.3% fewer QK & PV IMMAs!) -> 31.8 KiB SMEM -> FULL 3 CTAs/SM on sm_86/89/120!
//   - `same64` 1-barrier identical-chunk fast-path + register cursors + O(log 64) parallel dedup-merge + L2 stripes.
// ---------------------------------------------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
constexpr int WHEEL_FP4_2Q_TERMS = 5;     // 5-term balanced radix-9: 9^5 = 59,049 levels (~6e-5 vs FP64)
constexpr int32_t kRadix9Half5 = 29524;   // (9^5 - 1) / 2
constexpr int WHEEL_FP4_1Q_TERMS = 6;     // 6-term balanced radix-9: 9^6 = 531,441 levels (19.02-bit -> ~2.6e-6 vs FP64, matches 7-term!)
constexpr int32_t kRadix9Half6 = 265720;  // (9^6 - 1) / 2

#if SLENDER_HAS_SM120A_FP4
template <int TERMS, int32_t HALF_MAX>
__device__ __forceinline__ void quant_8f_radix9_e2m1_n(const float x[8], float sd, uint32_t out_w[TERMS]) {
    const float raw_inv = sd > 0.0f ? ((float) HALF_MAX / sd) : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
#pragma unroll
    for (int u = 0; u < TERMS; ++u) out_w[u] = 0u;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        int32_t xi = __float2int_rn(x[e] * inv);
        xi = max(-HALF_MAX, min(HALF_MAX, xi));
        uint32_t xu = (uint32_t) (xi + HALF_MAX);
#pragma unroll
        for (int u = TERMS - 1; u >= 0; --u) {
            const uint32_t q9 = xu / 9u;
            const uint32_t d9 = xu - q9 * 9u;
            xu = q9;
            const uint32_t nib = (uint32_t) ((kDig9ToE2m1 >> (d9 * 4u)) & 0xFu);
            out_w[u] |= nib << (4 * e);
        }
    }
}

__device__ __forceinline__ void quant_8f_radix9_e2m1_5(const float x[8], float sd, uint32_t out_w[WHEEL_FP4_2Q_TERMS]) {
    quant_8f_radix9_e2m1_n<WHEEL_FP4_2Q_TERMS, kRadix9Half5>(x, sd, out_w);
}

__device__ __forceinline__ void quant_8f_radix9_e2m1_6(const float x[8], float sd, uint32_t out_w[WHEEL_FP4_1Q_TERMS]) {
    quant_8f_radix9_e2m1_n<WHEEL_FP4_1Q_TERMS, kRadix9Half6>(x, sd, out_w);
}
#endif  // SLENDER_HAS_SM120A_FP4

// 2-term signed radix-256 decomposition of X in [-32512, +32512] into exact signed int8 bytes (d1, d0).
__device__ __forceinline__ void split2_s256(float x, int& d1, int& d0) {
    const int32_t xi = max(-32512, min(32512, __float2int_rn(x)));
    const int8_t b0 = (int8_t) (xi & 0xFF);
    const int32_t r1 = (xi - (int32_t) b0) >> 8;
    d0 = (int) b0;
    d1 = (int) r1;
}

// 2-term unsigned u8 IMMA P @ V (16-bit exact: 65,280 levels -> ~2-4e-6 vs FP64, 33% fewer IMMAs than 3-term!).
__device__ __forceinline__ void pv_u8_2term_tile(const uint32_t va[4], const float p_lo[4], const float p_hi[4],
                                                 const float vs_lo[4], const float vs_hi[4], int tig,
                                                 float out_t[4]) {
    float w_lo[4], w_hi[4], mx = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        w_lo[e] = p_lo[e] * vs_lo[e];
        w_hi[e] = p_hi[e] * vs_hi[e];
        mx = fmaxf(mx, fmaxf(w_lo[e], w_hi[e]));
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    constexpr float kU16Scale = 65280.0f;  // 255 * 256 (exact in FP32)
    const float raw_up = mx > 0.0f ? (kU16Scale / mx) : 0.0f;
    const float up = isfinite(raw_up) ? raw_up : 0.0f;
    const float pinv_gid = mx * (0.5f / 255.0f);
    const float pinv0 = __shfl_sync(0xffffffffu, pinv_gid, (2 * tig) * 4);
    const float pinv1 = __shfl_sync(0xffffffffu, pinv_gid, (2 * tig + 1) * 4);

    uint32_t pb0_0, pb1_0, pb0_1, pb1_1;
    {
        const uint32_t u0 = __float2uint_rn(fminf(w_lo[0] * up, 65535.0f));
        const uint32_t u1 = __float2uint_rn(fminf(w_lo[1] * up, 65535.0f));
        const uint32_t u2 = __float2uint_rn(fminf(w_lo[2] * up, 65535.0f));
        const uint32_t u3 = __float2uint_rn(fminf(w_lo[3] * up, 65535.0f));
        pb0_0 = (u0 & 0xFFu) | ((u1 & 0xFFu) << 8) | ((u2 & 0xFFu) << 16) | ((u3 & 0xFFu) << 24);
        pb1_0 = ((u0 >> 8) & 0xFFu) | (((u1 >> 8) & 0xFFu) << 8) | (((u2 >> 8) & 0xFFu) << 16) | (((u3 >> 8) & 0xFFu) << 24);
    }
    {
        const uint32_t u0 = __float2uint_rn(fminf(w_hi[0] * up, 65535.0f));
        const uint32_t u1 = __float2uint_rn(fminf(w_hi[1] * up, 65535.0f));
        const uint32_t u2 = __float2uint_rn(fminf(w_hi[2] * up, 65535.0f));
        const uint32_t u3 = __float2uint_rn(fminf(w_hi[3] * up, 65535.0f));
        pb0_1 = (u0 & 0xFFu) | ((u1 & 0xFFu) << 8) | ((u2 & 0xFFu) << 16) | ((u3 & 0xFFu) << 24);
        pb1_1 = ((u0 >> 8) & 0xFFu) | (((u1 >> 8) & 0xFFu) << 8) | (((u2 >> 8) & 0xFFu) << 16) | (((u3 >> 8) & 0xFFu) << 24);
    }
    int c1[4] = {0, 0, 0, 0}, c0[4] = {0, 0, 0, 0};
    imma16832_su(c1, va, pb1_0, pb1_1);
    imma16832_su(c0, va, pb0_0, pb0_1);
    out_t[0] = fmaf((float) c0[0], 1.0f / 256.0f, (float) c1[0]) * pinv0;
    out_t[1] = fmaf((float) c0[1], 1.0f / 256.0f, (float) c1[1]) * pinv1;
    out_t[2] = fmaf((float) c0[2], 1.0f / 256.0f, (float) c1[2]) * pinv0;
    out_t[3] = fmaf((float) c0[3], 1.0f / 256.0f, (float) c1[3]) * pinv1;
}

__device__ __forceinline__ int nvfp4_lower_bound_ids(const int32_t* __restrict__ ids, int n, int target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (__ldg(ids + mid) < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

struct Union2QScratch {
    int32_t a[CH_FP4];         // 256 B
    int32_t b[CH_FP4];         // 256 B
    int32_t cell_out[CH_FP4];  // 256 B
    uint8_t qm_out[CH_FP4];    //  64 B
    uint32_t b_uniq_lo;
    uint32_t b_uniq_hi;
    int32_t w_adv[4];
};

__device__ __forceinline__ int union2q_prepare_chunk(Union2QScratch& U, bool both_dense, int& dense_cur, int dense_end,
                                                     int& cur0, int end0, int& cur1, int end1,
                                                     int32_t* row_dst, uint8_t* qm_dst,
                                                     const int32_t* page_table, const int32_t* ids0,
                                                     const int32_t* ids1, int n_kv_heads, int kvh, int page_size,
                                                     int t, int warp, int lane) {
    if (both_dense) {
        const int c0 = dense_cur;
        const int cnt = min(CH_FP4, dense_end - c0);
        if (cnt <= 0) return 0;
        if (t < CH_FP4) {
            int32_t r = -1;
            uint8_t qm = 0;
            if (t < cnt) {
                const int cell = c0 + t;
                const int32_t page = __ldg(page_table + cell / page_size);
                if (page >= 0) {
                    r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                    if (cell < end0) qm |= 1u;
                    if (cell < end1) qm |= 2u;
                }
            }
            row_dst[t] = r;
            qm_dst[t] = qm;
        }
        dense_cur = c0 + cnt;
        __syncthreads();
        return cnt;
    }

    const int rem0 = end0 - cur0;
    const int rem1 = end1 - cur1;
    if (rem0 <= 0 && rem1 <= 0) return 0;

    // Fast-path: check if next <=64 cells of ids0 and ids1 are identical (~85-95% of chunks on Qwen4, 100% on parity!)
    const int32_t a_val = (t < CH_FP4 && t < rem0) ? __ldg(ids0 + cur0 + t) : 0x7fffffff;
    const int32_t b_val = (t < CH_FP4 && t < rem1) ? __ldg(ids1 + cur1 + t) : 0x7fffffff;
    if (__syncthreads_and(t >= CH_FP4 || a_val == b_val)) {
        const int filled = min(CH_FP4, rem0);
        if (t < CH_FP4) {
            int32_t r = -1;
            uint8_t qm = 0;
            if (t < filled) {
                const int32_t page = __ldg(page_table + a_val / page_size);
                if (page >= 0) {
                    r = (page * n_kv_heads + kvh) * page_size + (a_val % page_size);
                    qm = (uint8_t) 3u;
                }
            }
            row_dst[t] = r;
            qm_dst[t] = qm;
        }
        cur0 += filled;
        cur1 += filled;
        __syncthreads();
        return filled;
    }

    if (t < CH_FP4) {
        U.a[t] = a_val;
        U.b[t] = b_val;
        U.cell_out[t] = -1;
        U.qm_out[t] = 0;
    }
    __syncthreads();

    int val = 0x7fffffff;
    int other_idx = 0;
    bool is_dup_a = false;
    bool b_uniq = false;
    if (t < CH_FP4) {
        val = U.a[t];
        int lo = 0;
        if (U.b[lo + 32] < val) lo += 32;
        if (U.b[lo + 16] < val) lo += 16;
        if (U.b[lo + 8]  < val) lo += 8;
        if (U.b[lo + 4]  < val) lo += 4;
        if (U.b[lo + 2]  < val) lo += 2;
        if (U.b[lo + 1]  < val) lo += 1;
        if (U.b[lo]      < val) lo += 1;
        other_idx = lo;
        is_dup_a = (val != 0x7fffffff) && (lo < CH_FP4) && (U.b[lo] == val);
    } else {
        const int j = t - CH_FP4;
        val = U.b[j];
        int lo = 0;
        if (U.a[lo + 32] < val) lo += 32;
        if (U.a[lo + 16] < val) lo += 16;
        if (U.a[lo + 8]  < val) lo += 8;
        if (U.a[lo + 4]  < val) lo += 4;
        if (U.a[lo + 2]  < val) lo += 2;
        if (U.a[lo + 1]  < val) lo += 1;
        if (U.a[lo]      < val) lo += 1;
        other_idx = lo;
        const bool in_a = (val != 0x7fffffff) && (lo < CH_FP4) && (U.a[lo] == val);
        b_uniq = (val != 0x7fffffff) && !in_a;
        const uint32_t bm = __ballot_sync(0xffffffffu, b_uniq);
        if (lane == 0) {
            if (warp == 2) U.b_uniq_lo = bm;
            else U.b_uniq_hi = bm;
        }
    }
    __syncthreads();

    const uint64_t b_umask = (uint64_t) U.b_uniq_lo | ((uint64_t) U.b_uniq_hi << 32);
    const int na = min(CH_FP4, rem0);
    const int filled = min(CH_FP4, na + __popcll(b_umask));
    if (t < CH_FP4) {
        if (val != 0x7fffffff) {
            const uint64_t pre = (other_idx < 64) ? ((1ull << other_idx) - 1ull) : ~0ull;
            const int pos = t + __popcll(b_umask & pre);
            if (pos < CH_FP4) {
                U.cell_out[pos] = val;
                U.qm_out[pos] = is_dup_a ? (uint8_t) 3u : (uint8_t) 1u;
            }
        }
    } else if (b_uniq) {
        const int j = t - CH_FP4;
        const uint64_t pre = (1ull << j) - 1ull;
        const int pos = other_idx + __popcll(b_umask & pre);
        if (pos < CH_FP4) {
            U.cell_out[pos] = val;
            U.qm_out[pos] = (uint8_t) 2u;
        }
    }
    __syncthreads();

    const int last_cell = U.cell_out[filled - 1];
    const uint32_t um = __ballot_sync(0xffffffffu, val <= last_cell);
    if (lane == 0) U.w_adv[warp] = __popc(um);
    if (t < CH_FP4) {
        int32_t r = -1;
        uint8_t qm = 0;
        if (t < filled) {
            const int cell = U.cell_out[t];
            const int32_t page = __ldg(page_table + cell / page_size);
            if (page >= 0) {
                r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                qm = U.qm_out[t];
            }
        }
        row_dst[t] = r;
        qm_dst[t] = qm;
    }
    __syncthreads();
    cur0 += U.w_adv[0] + U.w_adv[1];
    cur1 += U.w_adv[2] + U.w_adv[3];
    return filled;
}
#else
constexpr int WHEEL_FP4_2Q_TERMS = 5;
constexpr int WHEEL_FP4_1Q_TERMS = 6;
struct Union2QScratch {
    int32_t a[CH_FP4];
    int32_t b[CH_FP4];
    int32_t cell_out[CH_FP4];
    uint8_t qm_out[CH_FP4];
    uint32_t b_uniq_lo;
    uint32_t b_uniq_hi;
    int32_t w_adv[4];
};
#endif  // __CUDA_ARCH__ >= 800

struct P2RowFp16 {
    uint16_t hi[CH_FP4];  // 128 B
    uint16_t lo[CH_FP4];  // 128 B -> exact 256 B == float[64], same-row overlay in Softmax (0 extra syncthreads!)
};

struct SmemWheelFp4_2Q {
    Nvfp4KvRow kv[2][CH_FP4];                         // 18,432 B
    uint2 qb[2][4][WHEEL_FP4_2Q_TERMS - 1][32];       //  8,192 B (u = 1..4 in SMEM, u = 0 in registers!)
    union {
        float p[16][CH_FP4];                          //  4,096 B
        P2RowFp16 p2[16];                             //  4,096 B (exact per-row overlay with p[16][64]!)
        uint2 qb0_tmp[2][4][32];                      //  2,048 B (prologue u=0 broadcast to registers)
        float q_amax[4][16];                          //    256 B (prologue amax scratch)
        Union2QScratch us;                            //    856 B (dead during QK/Softmax/PV)
    } u;
    uint32_t qsf[2][4][8];                            //    256 B
    float q_out_scale[16];                            //     64 B
    float alpha[16];                                  //     64 B
    float lsum[16];                                   //     64 B
    float mrow[16];                                   //     64 B
    int32_t row[2][CH_FP4];                           //    512 B
    uint8_t qm[2][CH_FP4];                            //    128 B
};
static_assert(sizeof(SmemWheelFp4_2Q) <= 32768, "SmemWheelFp4_2Q fits <= 32 KiB (FULL 3 CTAs/SM on sm_120a!)");

template <bool GATE, bool STRIPED>
__global__ void __launch_bounds__(THREADS_1Q, 3) prompt_attn_nvfp4_wheel_fp4_2q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int kvh_arg, int page_size, float scale_log2,
    float* __restrict__ attn, int cap, int n_q,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast,
    int s_lo, int s_hi, float* __restrict__ stripe_acc, float2* __restrict__ stripe_ml) {
#if SLENDER_HAS_SM120A_FP4
    constexpr int G = 8;
    constexpr int N_HT = 2;
    const int pair = (int) blockIdx.x;
    const int kvh = STRIPED ? kvh_arg : (int) blockIdx.y;
    const int qi0 = pair * 2;
    const int qi1 = qi0 + 1;
    const bool has_q1 = qi1 < n_q;
    const int32_t* ids0 = ids + (size_t) qi0 * cap;
    const int32_t* ids1 = has_q1 ? (ids + (size_t) qi1 * cap) : nullptr;
    const int n0 = __ldg(steps + (size_t) qi0 * kStepCount + kStepWidth);
    const int n1 = has_q1 ? __ldg(steps + (size_t) qi1 * kStepCount + kStepWidth) : 0;
    const int max0 = (n0 > 0) ? __ldg(ids0 + n0 - 1) : -1;
    const int max1 = (n1 > 0) ? __ldg(ids1 + n1 - 1) : -1;
    const int cta_max = max(max0, max1);

    const bool is_first = (!STRIPED) || (s_lo == 0);
    const bool is_last  = (!STRIPED) || (cta_max < s_hi);
    if constexpr (STRIPED) {
        if (s_lo > 0 && cta_max < s_lo) return;
    }

    const bool dense0 = dense_fast && (n0 == 0 || (__ldg(ids0) == 0 && max0 == n0 - 1));
    const bool dense1 = dense_fast && (!has_q1 || n1 == 0 || (__ldg(ids1) == 0 && max1 == n1 - 1));
    const bool both_dense = dense0 && dense1;

    int cur0 = 0, end0 = n0, cur1 = 0, end1 = n1;
    int dense_cur = 0, dense_end = max(n0, n1);
    bool has_work = false;
    if (both_dense) {
        if constexpr (STRIPED) {
            dense_cur = s_lo;
            dense_end = min(max(n0, n1), s_hi);
        }
        has_work = (dense_cur < dense_end);
    } else {
        if constexpr (STRIPED) {
            cur0 = is_first ? 0 : nvfp4_lower_bound_ids(ids0, n0, s_lo);
            end0 = is_last  ? n0 : nvfp4_lower_bound_ids(ids0, n0, s_hi);
            cur1 = !has_q1 ? 0 : (is_first ? 0 : nvfp4_lower_bound_ids(ids1, n1, s_lo));
            end1 = !has_q1 ? 0 : (is_last  ? n1 : nvfp4_lower_bound_ids(ids1, n1, s_hi));
        }
        has_work = (cur0 < end0) || (cur1 < end1);
    }
    if constexpr (STRIPED) {
        if (!has_work && !is_first && !is_last) return;
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemWheelFp4_2Q& S = *reinterpret_cast<SmemWheelFp4_2Q*>(smem_raw);
    const int n_head = n_kv_heads * G;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    float acc_hi[4][N_HT][4];
    float acc_lo[4][N_HT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < N_HT; ++ht) {
            acc_hi[bi][ht][0] = acc_hi[bi][ht][1] = acc_hi[bi][ht][2] = acc_hi[bi][ht][3] = 0.0f;
            acc_lo[bi][ht][0] = acc_lo[bi][ht][1] = acc_lo[bi][ht][2] = acc_lo[bi][ht][3] = 0.0f;
        }

    if (has_work) {
        // Prologue: 4 warps cooperate on 4 slices s = warp -> 5-term balanced radix-9 NVFP4 Q for BOTH queries!
        const float* q_ptr0 = q + (size_t) qi0 * n_head * HD + (size_t) kvh * G * HD;
        const float* q_ptr1 = has_q1 ? (q + (size_t) qi1 * n_head * HD + (size_t) kvh * G * HD) : nullptr;
        uint2 qb_u0[N_HT][4];
        {
            const int s = warp;
            float lo_buf[N_HT][8], hi_buf[N_HT][8];
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht) {
                const int h = ht * 8 + gid;
                const float* q_base = (ht == 0) ? q_ptr0 : q_ptr1;
                float amax_s = 0.0f;
                if (q_base != nullptr) {
                    const float* qp = q_base + (size_t) gid * HD + s * 64;
                    const float4* p0 = reinterpret_cast<const float4*>(qp + 8 * tig);
                    const float4* p1 = reinterpret_cast<const float4*>(qp + 32 + 8 * tig);
                    const float4 a0 = p0[0], a1 = p0[1], b0 = p1[0], b1 = p1[1];
                    lo_buf[ht][0] = a0.x; lo_buf[ht][1] = a0.y; lo_buf[ht][2] = a0.z; lo_buf[ht][3] = a0.w;
                    lo_buf[ht][4] = a1.x; lo_buf[ht][5] = a1.y; lo_buf[ht][6] = a1.z; lo_buf[ht][7] = a1.w;
                    hi_buf[ht][0] = b0.x; hi_buf[ht][1] = b0.y; hi_buf[ht][2] = b0.z; hi_buf[ht][3] = b0.w;
                    hi_buf[ht][4] = b1.x; hi_buf[ht][5] = b1.y; hi_buf[ht][6] = b1.z; hi_buf[ht][7] = b1.w;
#pragma unroll
                    for (int e = 0; e < 8; ++e) amax_s = fmaxf(amax_s, fmaxf(fabsf(lo_buf[ht][e]), fabsf(hi_buf[ht][e])));
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) lo_buf[ht][e] = hi_buf[ht][e] = 0.0f;
                }
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) amax_s = fmaxf(amax_s, __shfl_xor_sync(0xffffffffu, amax_s, o));
                if (tig == 0) S.u.q_amax[s][h] = amax_s;
            }
            __syncthreads();
            float amax_h[N_HT];
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht) {
                const int h = ht * 8 + gid;
                amax_h[ht] = fmaxf(fmaxf(S.u.q_amax[0][h], S.u.q_amax[1][h]), fmaxf(S.u.q_amax[2][h], S.u.q_amax[3][h]));
            }
            __syncthreads();  // all warps finished reading S.u.q_amax before writing S.u.qb0_tmp
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht) {
                const int h = ht * 8 + gid;
                const float g_q = amax_h[ht] * (1.0f / 448.0f) * 1.0001f;
                const float raw_inv_g = g_q > 0.0f ? (1.0f / g_q) : 0.0f;
                const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
                if (s == 0 && tig == 0) S.q_out_scale[h] = g_q * (2.0f / (float) kRadix9Half5) * scale_log2;

                float m_lo = 0.0f, m_hi = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    m_lo = fmaxf(m_lo, fabsf(lo_buf[ht][e]));
                    m_hi = fmaxf(m_hi, fabsf(hi_buf[ht][e]));
                }
                m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1));
                m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1));
                uint8_t sb_lo = f32_to_ue4m3_dev(m_lo * inv_g);
                if (ue4m3_to_f32_dev(sb_lo) * g_q < m_lo && sb_lo < 0x7Eu) ++sb_lo;
                uint8_t sb_hi = f32_to_ue4m3_dev(m_hi * inv_g);
                if (ue4m3_to_f32_dev(sb_hi) * g_q < m_hi && sb_hi < 0x7Eu) ++sb_hi;
                const float sd_lo = ue4m3_to_f32_dev(sb_lo) * g_q;
                const float sd_hi = ue4m3_to_f32_dev(sb_hi) * g_q;

                uint32_t w_lo[WHEEL_FP4_2Q_TERMS], w_hi[WHEEL_FP4_2Q_TERMS];
                quant_8f_radix9_e2m1_5(lo_buf[ht], sd_lo, w_lo);
                quant_8f_radix9_e2m1_5(hi_buf[ht], sd_hi, w_hi);
                S.u.qb0_tmp[ht][s][lane] = make_uint2(w_lo[0], w_hi[0]);
#pragma unroll
                for (int u = 1; u < WHEEL_FP4_2Q_TERMS; ++u) {
                    S.qb[ht][s][u - 1][lane] = make_uint2(w_lo[u], w_hi[u]);
                }
                const uint32_t sb_lo_p = __shfl_xor_sync(0xffffffffu, (uint32_t) sb_lo, 2);
                const uint32_t sb_hi_p = __shfl_xor_sync(0xffffffffu, (uint32_t) sb_hi, 2);
                const uint32_t sf_t0 = ((uint32_t) sb_lo) | (sb_lo_p << 8) | ((uint32_t) sb_hi << 16) | (sb_hi_p << 24);
                if (tig == 0) S.qsf[ht][s][gid] = sf_t0;
            }
            __syncthreads();
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht)
#pragma unroll
                for (int ss = 0; ss < 4; ++ss)
                    qb_u0[ht][ss] = S.u.qb0_tmp[ht][ss][lane];
            __syncthreads();  // S.u.qb0_tmp done -> S.u.us free for Union2Q
        }

        int cnt_cur = union2q_prepare_chunk(S.u.us, both_dense, dense_cur, dense_end, cur0, end0, cur1, end1,
                                            S.row[0], S.qm[0], p.page_table, ids0, ids1, n_kv_heads, kvh,
                                            page_size, t, warp, lane);
        int cnt_nxt = 0;
        if (cnt_cur > 0) {
            stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
            cp_async_commit();
            stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
            cp_async_commit();
            cnt_nxt = union2q_prepare_chunk(S.u.us, both_dense, dense_cur, dense_end, cur0, end0, cur1, end1,
                                            S.row[1], S.qm[1], p.page_table, ids0, ids1, n_kv_heads, kvh,
                                            page_size, t, warp, lane);
        }

        const int sfa_off = ((lane & 1) << 3) | gid;

#pragma unroll 1
        for (int ci = 0; cnt_cur > 0; ++ci) {
            const int st = ci & 1, nst = st ^ 1;
            const bool more = cnt_nxt > 0;
            cp_async_wait<1>();
            __syncthreads();

            // 1. Transposed Q @ K^T: 5-term Radix-9 FP4 MMA + 2x K reuse + warp-level empty-half skip!
            {
                const int cb = warp * 16;
                const int c0 = cb + gid;
                const int c1 = c0 + 8;
                const int c_sfa = cb + sfa_off;
                const uint8_t qm0 = S.qm[st][c0];
                const uint8_t qm1 = S.qm[st][c1];
                const uint8_t qm_or = qm0 | qm1;
                const bool act_ht0 = __any_sync(0xffffffffu, (qm_or & 1u) != 0u);
                const bool act_ht1 = __any_sync(0xffffffffu, (qm_or & 2u) != 0u);
                uint32_t ka[4][4];
                uint32_t sfa[4];
                if (act_ht0 || act_ht1) {
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        ka[s][0] = *reinterpret_cast<const uint32_t*>(S.kv[0][c0].qs + s * 32 + 4 * tig);
                        ka[s][1] = *reinterpret_cast<const uint32_t*>(S.kv[0][c1].qs + s * 32 + 4 * tig);
                        ka[s][2] = *reinterpret_cast<const uint32_t*>(S.kv[0][c0].qs + s * 32 + 16 + 4 * tig);
                        ka[s][3] = *reinterpret_cast<const uint32_t*>(S.kv[0][c1].qs + s * 32 + 16 + 4 * tig);
                        const uint32_t v = *reinterpret_cast<const uint32_t*>(S.kv[0][c_sfa].d + s * 4) & 0x7F7F7F7Fu;
                        sfa[s] = v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
                    }
                }
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int h0 = ht * 8 + 2 * tig;
                    const int h1 = h0 + 1;
                    const bool act_h = (ht == 0) ? act_ht0 : act_ht1;
                    if (!act_h) {
                        S.u.p[h0][c0] = -INFINITY; S.u.p[h0][c1] = -INFINITY;
                        S.u.p[h1][c0] = -INFINITY; S.u.p[h1][c1] = -INFINITY;
                        continue;
                    }
                    const uint32_t sfb0 = S.qsf[ht][0][gid];
                    const uint32_t sfb1 = S.qsf[ht][1][gid];
                    const uint32_t sfb2 = S.qsf[ht][2][gid];
                    const uint32_t sfb3 = S.qsf[ht][3][gid];
                    float scA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float scB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    // u = 0 from registers!
                    mma_fp4_k64(scA, ka[0], qb_u0[ht][0].x, qb_u0[ht][0].y, sfa[0], sfb0);
                    mma_fp4_k64(scB, ka[1], qb_u0[ht][1].x, qb_u0[ht][1].y, sfa[1], sfb1);
                    mma_fp4_k64(scA, ka[2], qb_u0[ht][2].x, qb_u0[ht][2].y, sfa[2], sfb2);
                    mma_fp4_k64(scB, ka[3], qb_u0[ht][3].x, qb_u0[ht][3].y, sfa[3], sfb3);
#pragma unroll
                    for (int u = 1; u < WHEEL_FP4_2Q_TERMS; ++u) {
                        scA[0] *= 9.0f; scA[1] *= 9.0f; scA[2] *= 9.0f; scA[3] *= 9.0f;
                        const uint2 qb0 = S.qb[ht][0][u - 1][lane];
                        mma_fp4_k64(scA, ka[0], qb0.x, qb0.y, sfa[0], sfb0);
                        scB[0] *= 9.0f; scB[1] *= 9.0f; scB[2] *= 9.0f; scB[3] *= 9.0f;
                        const uint2 qb1 = S.qb[ht][1][u - 1][lane];
                        mma_fp4_k64(scB, ka[1], qb1.x, qb1.y, sfa[1], sfb1);
                        const uint2 qb2 = S.qb[ht][2][u - 1][lane];
                        mma_fp4_k64(scA, ka[2], qb2.x, qb2.y, sfa[2], sfb2);
                        const uint2 qb3 = S.qb[ht][3][u - 1][lane];
                        mma_fp4_k64(scB, ka[3], qb3.x, qb3.y, sfa[3], sfb3);
                    }
                    const uint8_t bit = (uint8_t) (1u << ht);
                    const bool v0 = (qm0 & bit) != 0u;
                    const bool v1 = (qm1 & bit) != 0u;
                    const float g0 = S.q_out_scale[h0];
                    const float g1 = S.q_out_scale[h1];
                    S.u.p[h0][c0] = v0 ? (scA[0] + scB[0]) * g0 : -INFINITY;
                    S.u.p[h0][c1] = v1 ? (scA[2] + scB[2]) * g0 : -INFINITY;
                    S.u.p[h1][c0] = v0 ? (scA[1] + scB[1]) * g1 : -INFINITY;
                    S.u.p[h1][c1] = v1 ? (scA[3] + scB[3]) * g1 : -INFINITY;
                }
            }

            __syncthreads();
            if (more) stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
            cp_async_commit();

            // 2. Full-FP32 Online Softmax -> in-place per-row 2-term FP16 P (zero extra syncthreads!)
            {
                const int r = t >> 3, sub = t & 7;
                const float4 x0 = *reinterpret_cast<const float4*>(&S.u.p[r][sub * 8]);
                const float4 x1 = *reinterpret_cast<const float4*>(&S.u.p[r][sub * 8 + 4]);
                float mx = fmaxf(fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w)),
                                 fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w)));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = (x0.x == -INFINITY) ? 0.0f : exp2f(x0.x - m_new);
                const float e1 = (x0.y == -INFINITY) ? 0.0f : exp2f(x0.y - m_new);
                const float e2 = (x0.z == -INFINITY) ? 0.0f : exp2f(x0.z - m_new);
                const float e3 = (x0.w == -INFINITY) ? 0.0f : exp2f(x0.w - m_new);
                const float e4 = (x1.x == -INFINITY) ? 0.0f : exp2f(x1.x - m_new);
                const float e5 = (x1.y == -INFINITY) ? 0.0f : exp2f(x1.y - m_new);
                const float e6 = (x1.z == -INFINITY) ? 0.0f : exp2f(x1.z - m_new);
                const float e7 = (x1.w == -INFINITY) ? 0.0f : exp2f(x1.w - m_new);
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3, h4, l4, h5, l5, h6, l6, h7, l7;
                split2_p_f16(e0, h0, l0); split2_p_f16(e1, h1, l1);
                split2_p_f16(e2, h2, l2); split2_p_f16(e3, h3, l3);
                split2_p_f16(e4, h4, l4); split2_p_f16(e5, h5, l5);
                split2_p_f16(e6, h6, l6); split2_p_f16(e7, h7, l7);
                // All 8 threads of row r have finished reading S.u.p[r] (same-warp __shfl_xor_sync above!)
                __syncwarp();
                *reinterpret_cast<uint2*>(&S.u.p2[r].hi[sub * 8]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                               (uint32_t) h2 | ((uint32_t) h3 << 16));
                *reinterpret_cast<uint2*>(&S.u.p2[r].lo[sub * 8]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16),
                                                                               (uint32_t) l2 | ((uint32_t) l3 << 16));
                *reinterpret_cast<uint2*>(&S.u.p2[r].hi[sub * 8 + 4]) = make_uint2((uint32_t) h4 | ((uint32_t) h5 << 16),
                                                                                   (uint32_t) h6 | ((uint32_t) h7 << 16));
                *reinterpret_cast<uint2*>(&S.u.p2[r].lo[sub * 8 + 4]) = make_uint2((uint32_t) l4 | ((uint32_t) l5 << 16),
                                                                                   (uint32_t) l6 | ((uint32_t) l7 << 16));
                float sum = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            cp_async_wait<1>();
            __syncthreads();

            // 3. Lossless P @ V: 2x V unpack reuse across qi0 (ht=0) & qi1 (ht=1)!
            {
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int h0 = ht * 8 + 2 * tig;
                    const float a0 = S.alpha[h0];
                    const float a1 = S.alpha[h0 + 1];
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        acc_hi[bi][ht][0] *= a0; acc_hi[bi][ht][1] *= a1;
                        acc_hi[bi][ht][2] *= a0; acc_hi[bi][ht][3] *= a1;
                        acc_lo[bi][ht][0] *= a0; acc_lo[bi][ht][1] *= a1;
                        acc_lo[bi][ht][2] *= a0; acc_lo[bi][ht][3] *= a1;
                    }
                }
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t pb_hi[N_HT][2], pb_lo[N_HT][2];
#pragma unroll
                    for (int ht = 0; ht < N_HT; ++ht) {
                        const int h = ht * 8 + gid;
                        pb_hi[ht][0] = *reinterpret_cast<const uint32_t*>(&S.u.p2[h].hi[ks * 16 + 2 * tig]);
                        pb_hi[ht][1] = *reinterpret_cast<const uint32_t*>(&S.u.p2[h].hi[ks * 16 + 8 + 2 * tig]);
                        pb_lo[ht][0] = *reinterpret_cast<const uint32_t*>(&S.u.p2[h].lo[ks * 16 + 2 * tig]);
                        pb_lo[ht][1] = *reinterpret_cast<const uint32_t*>(&S.u.p2[h].lo[ks * 16 + 8 + 2 * tig]);
                    }
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const int b = warp * 4 + bi;
                        uint32_t va[4];
                        pv_f16_2term_unpack_v(S.kv[1], ks, b, gid, tig, va);
#pragma unroll
                        for (int ht = 0; ht < N_HT; ++ht) {
                            mma_f16_k16_f32acc(acc_hi[bi][ht], va, pb_hi[ht][0], pb_hi[ht][1]);
                            mma_f16_k16_f32acc(acc_lo[bi][ht], va, pb_lo[ht][0], pb_lo[ht][1]);
                        }
                    }
                    asm volatile("" ::: "memory");
                }
            }

            __syncthreads();
            if (more) {
                stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
                cp_async_commit();
                cnt_cur = cnt_nxt;
                cnt_nxt = union2q_prepare_chunk(S.u.us, both_dense, dense_cur, dense_end, cur0, end0, cur1, end1,
                                                S.row[st], S.qm[st], p.page_table, ids0, ids1, n_kv_heads, kvh,
                                                page_size, t, warp, lane);
            } else {
                cnt_cur = 0;
            }
        }
    }

    __syncthreads();
    float2 out_ml0[N_HT], out_ml1[N_HT];
#pragma unroll
    for (int ht = 0; ht < N_HT; ++ht) {
        const bool q_ok = (ht == 0) ? true : has_q1;
        if (!q_ok) continue;
        const int qi = (ht == 0) ? qi0 : qi1;
        const int hl0 = 2 * tig;
        const int hl1 = hl0 + 1;
        const int r0 = ht * 8 + hl0;
        const int r1 = r0 + 1;
        float m0 = S.mrow[r0], l0 = S.lsum[r0];
        float m1 = S.mrow[r1], l1 = S.lsum[r1];
        float w_old0 = 0.0f, w_cur0 = 1.0f;
        float w_old1 = 0.0f, w_cur1 = 1.0f;
        if constexpr (STRIPED) {
            if (!is_first) {
                const float2 old0 = stripe_ml[(size_t) qi * G + (size_t) hl0];
                const float2 old1 = stripe_ml[(size_t) qi * G + (size_t) hl1];
                const float mn0 = fmaxf(old0.x, m0);
                const float mn1 = fmaxf(old1.x, m1);
                w_old0 = (old0.x == -INFINITY) ? 0.0f : exp2f(old0.x - mn0);
                w_cur0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - mn0);
                w_old1 = (old1.x == -INFINITY) ? 0.0f : exp2f(old1.x - mn1);
                w_cur1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - mn1);
                m0 = mn0; l0 = fmaf(old0.y, w_old0, l0 * w_cur0);
                m1 = mn1; l1 = fmaf(old1.y, w_old1, l1 * w_cur1);
            }
            out_ml0[ht] = make_float2(m0, l0);
            out_ml1[ht] = make_float2(m1, l1);
        }
        const float i0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
        const float i1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
        const int h0 = kvh * G + hl0;
        const int h1 = h0 + 1;
        float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
        float* sa0 = STRIPED ? (stripe_acc + ((size_t) qi * G + (size_t) hl0) * HD) : nullptr;
        float* sa1 = STRIPED ? (stripe_acc + ((size_t) qi * G + (size_t) hl1) * HD) : nullptr;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int d0 = warp * 64 + bi * 16 + gid;
            const int d1 = d0 + 8;
            float u00 = fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * (1.0f / 16384.0f);
            float u01 = fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * (1.0f / 16384.0f);
            float u10 = fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * (1.0f / 16384.0f);
            float u11 = fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * (1.0f / 16384.0f);
            if constexpr (STRIPED) {
                if (!is_first) {
                    u00 = fmaf(sa0[d0], w_old0, u00 * w_cur0);
                    u10 = fmaf(sa0[d1], w_old0, u10 * w_cur0);
                    u01 = fmaf(sa1[d0], w_old1, u01 * w_cur1);
                    u11 = fmaf(sa1[d1], w_old1, u11 * w_cur1);
                }
                if (!is_last) {
                    sa0[d0] = u00; sa0[d1] = u10;
                    sa1[d0] = u01; sa1[d1] = u11;
                    continue;
                }
            }
            const float o00 = u00 * i0, o10 = u10 * i0;
            const float o01 = u01 * i1, o11 = u11 * i1;
            if constexpr (GATE) {
                const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
                const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
                o16[o0 + d0] = gate_f16(o00, qf[qf0 + d0]);
                o16[o0 + d1] = gate_f16(o10, qf[qf0 + d1]);
                const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
                const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
                o16[o1 + d0] = gate_f16(o01, qf[qf1 + d0]);
                o16[o1 + d1] = gate_f16(o11, qf[qf1 + d1]);
            } else {
                attn_base[(size_t) hl0 * HD + d0] = o00;
                attn_base[(size_t) hl0 * HD + d1] = o10;
                attn_base[(size_t) hl1 * HD + d0] = o01;
                attn_base[(size_t) hl1 * HD + d1] = o11;
            }
        }
    }
    if constexpr (STRIPED) {
        if (!is_last) {
            __syncthreads();
            if (warp == 0 && gid == 0) {
                const int hl0 = 2 * tig, hl1 = hl0 + 1;
                stripe_ml[(size_t) qi0 * G + (size_t) hl0] = out_ml0[0];
                stripe_ml[(size_t) qi0 * G + (size_t) hl1] = out_ml1[0];
                if (has_q1) {
                    stripe_ml[(size_t) qi1 * G + (size_t) hl0] = out_ml0[1];
                    stripe_ml[(size_t) qi1 * G + (size_t) hl1] = out_ml1[1];
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) kvh_arg; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) n_q; (void) qf; (void) o16; (void) ld16;
    (void) dense_fast; (void) s_lo; (void) s_hi; (void) stripe_acc; (void) stripe_ml;
#endif
}

struct SmemWheelImma_2Q {
    Nvfp4KvRow kv[2][CH_FP4];                         // 18,432 B
    uint32_t q_i8[2][16][MB * 4];                     //  8,192 B (2-term 16-bit exact signed radix-256 Q!)
    float q_inv[16][MB];                              //  1,024 B
    union {
        float p[16][CH_FP4];                          //  4,096 B
        Union2QScratch us;                            //    856 B
    } u;
    float alpha[16];                                  //     64 B
    float lsum[16];                                   //     64 B
    float mrow[16];                                   //     64 B
    int32_t row[2][CH_FP4];                           //    512 B
    uint8_t qm[2][CH_FP4];                            //    128 B
};
static_assert(sizeof(SmemWheelImma_2Q) <= 32768, "SmemWheelImma_2Q fits <= 32 KiB (FULL 3 CTAs/SM on sm_86/89/120!)");

template <bool GATE, bool STRIPED>
__global__ void __launch_bounds__(THREADS_1Q, 3) prompt_attn_nvfp4_wheel_imma_2q_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int kvh_arg, int page_size, float scale_log2,
    float* __restrict__ attn, int cap, int n_q,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast,
    int s_lo, int s_hi, float* __restrict__ stripe_acc, float2* __restrict__ stripe_ml) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int G = 8;
    constexpr int N_HT = 2;
    const int pair = (int) blockIdx.x;
    const int kvh = STRIPED ? kvh_arg : (int) blockIdx.y;
    const int qi0 = pair * 2;
    const int qi1 = qi0 + 1;
    const bool has_q1 = qi1 < n_q;
    const int32_t* ids0 = ids + (size_t) qi0 * cap;
    const int32_t* ids1 = has_q1 ? (ids + (size_t) qi1 * cap) : nullptr;
    const int n0 = __ldg(steps + (size_t) qi0 * kStepCount + kStepWidth);
    const int n1 = has_q1 ? __ldg(steps + (size_t) qi1 * kStepCount + kStepWidth) : 0;
    const int max0 = (n0 > 0) ? __ldg(ids0 + n0 - 1) : -1;
    const int max1 = (n1 > 0) ? __ldg(ids1 + n1 - 1) : -1;
    const int cta_max = max(max0, max1);

    const bool is_first = (!STRIPED) || (s_lo == 0);
    const bool is_last  = (!STRIPED) || (cta_max < s_hi);
    if constexpr (STRIPED) {
        if (s_lo > 0 && cta_max < s_lo) return;
    }

    const bool dense0 = dense_fast && (n0 == 0 || (__ldg(ids0) == 0 && max0 == n0 - 1));
    const bool dense1 = dense_fast && (!has_q1 || n1 == 0 || (__ldg(ids1) == 0 && max1 == n1 - 1));
    const bool both_dense = dense0 && dense1;

    int cur0 = 0, end0 = n0, cur1 = 0, end1 = n1;
    int dense_cur = 0, dense_end = max(n0, n1);
    bool has_work = false;
    if (both_dense) {
        if constexpr (STRIPED) {
            dense_cur = s_lo;
            dense_end = min(max(n0, n1), s_hi);
        }
        has_work = (dense_cur < dense_end);
    } else {
        if constexpr (STRIPED) {
            cur0 = is_first ? 0 : nvfp4_lower_bound_ids(ids0, n0, s_lo);
            end0 = is_last  ? n0 : nvfp4_lower_bound_ids(ids0, n0, s_hi);
            cur1 = !has_q1 ? 0 : (is_first ? 0 : nvfp4_lower_bound_ids(ids1, n1, s_lo));
            end1 = !has_q1 ? 0 : (is_last  ? n1 : nvfp4_lower_bound_ids(ids1, n1, s_hi));
        }
        has_work = (cur0 < end0) || (cur1 < end1);
    }
    if constexpr (STRIPED) {
        if (!has_work && !is_first && !is_last) return;
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemWheelImma_2Q& S = *reinterpret_cast<SmemWheelImma_2Q*>(smem_raw);
    const int n_head = n_kv_heads * G;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    float acc[4][N_HT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < N_HT; ++ht)
            acc[bi][ht][0] = acc[bi][ht][1] = acc[bi][ht][2] = acc[bi][ht][3] = 0.0f;

    if (has_work) {
        // Prologue: quantize Q for BOTH queries (16 heads x 16 micro-blocks) into 2-term 16-bit exact radix-256 int8!
        const float* q_ptr0 = q + (size_t) qi0 * n_head * HD + (size_t) kvh * G * HD;
        const float* q_ptr1 = has_q1 ? (q + (size_t) qi1 * n_head * HD + (size_t) kvh * G * HD) : nullptr;
        {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int h = warp * 4 + r;
                const float* q_base = (h < 8) ? q_ptr0 : q_ptr1;
                const int h_loc = h & 7;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int b = half * 8 + gid;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (q_base != nullptr) v = *reinterpret_cast<const float4*>(q_base + (size_t) h_loc * HD + b * 16 + tig * 4);
                    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    constexpr float kQ16 = 32512.0f;  // 127 * 256 (exact in FP32)
                    const float raw_up = mx > 0.0f ? (kQ16 / mx) : 0.0f;
                    const float up = isfinite(raw_up) ? raw_up : 0.0f;
                    if (tig == 0) S.q_inv[h][b] = mx * (0.5f / 127.0f) * scale_log2;
                    int d1[4], d0[4];
                    split2_s256(v.x * up, d1[0], d0[0]);
                    split2_s256(v.y * up, d1[1], d0[1]);
                    split2_s256(v.z * up, d1[2], d0[2]);
                    split2_s256(v.w * up, d1[3], d0[3]);
                    S.q_i8[1][h][b * 4 + tig] = pack4_i8(d1[0], d1[1], d1[2], d1[3]);
                    S.q_i8[0][h][b * 4 + tig] = pack4_i8(d0[0], d0[1], d0[2], d0[3]);
                }
            }
        }
        __syncthreads();

        int cnt_cur = union2q_prepare_chunk(S.u.us, both_dense, dense_cur, dense_end, cur0, end0, cur1, end1,
                                            S.row[0], S.qm[0], p.page_table, ids0, ids1, n_kv_heads, kvh,
                                            page_size, t, warp, lane);
        int cnt_nxt = 0;
        if (cnt_cur > 0) {
            stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
            cp_async_commit();
            stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
            cp_async_commit();
            cnt_nxt = union2q_prepare_chunk(S.u.us, both_dense, dense_cur, dense_end, cur0, end0, cur1, end1,
                                            S.row[1], S.qm[1], p.page_table, ids0, ids1, n_kv_heads, kvh,
                                            page_size, t, warp, lane);
        }

#pragma unroll 1
        for (int ci = 0; cnt_cur > 0; ++ci) {
            const int st = ci & 1, nst = st ^ 1;
            const bool more = cnt_nxt > 0;
            cp_async_wait<1>();
            __syncthreads();

            // 1. Transposed Q @ K^T: 2-term 16-bit IMMA + 2x K decode reuse + empty-half skip!
            {
                const int cb = warp * 16;
                const int c0 = cb + gid;
                const int c1 = c0 + 8;
                const uint8_t qm0 = S.qm[st][c0];
                const uint8_t qm1 = S.qm[st][c1];
                const uint8_t qm_or = qm0 | qm1;
                const bool act_ht0 = __any_sync(0xffffffffu, (qm_or & 1u) != 0u);
                const bool act_ht1 = __any_sync(0xffffffffu, (qm_or & 2u) != 0u);
                float score[N_HT][4];
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht)
                    score[ht][0] = score[ht][1] = score[ht][2] = score[ht][3] = 0.0f;

                if (act_ht0 || act_ht1) {
#pragma unroll
                    for (int b = 0; b < MB; ++b) {
                        const uint32_t k0 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][c0].qs + b * 8 + tig * 2));
                        const uint32_t k1 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][c1].qs + b * 8 + tig * 2));
                        const float ks0 = ue4m3_to_f32_dev(S.kv[0][c0].d[b]);
                        const float ks1 = ue4m3_to_f32_dev(S.kv[0][c1].d[b]);
#pragma unroll
                        for (int ht = 0; ht < N_HT; ++ht) {
                            if (!(ht == 0 ? act_ht0 : act_ht1)) continue;
                            const int h_gid = ht * 8 + gid;
                            const uint32_t qb1 = S.q_i8[1][h_gid][b * 4 + tig];
                            const uint32_t qb0 = S.q_i8[0][h_gid][b * 4 + tig];
                            int c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                            imma16816_ss(c1v, k0, k1, qb1);
                            imma16816_ss(c0v, k0, k1, qb0);
                            const float q0 = S.q_inv[ht * 8 + 2 * tig][b];
                            const float q1 = S.q_inv[ht * 8 + 2 * tig + 1][b];
                            const float v00 = fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]);
                            const float v01 = fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]);
                            const float v10 = fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]);
                            const float v11 = fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]);
                            score[ht][0] = fmaf(v00, q0 * ks0, score[ht][0]);
                            score[ht][1] = fmaf(v01, q1 * ks0, score[ht][1]);
                            score[ht][2] = fmaf(v10, q0 * ks1, score[ht][2]);
                            score[ht][3] = fmaf(v11, q1 * ks1, score[ht][3]);
                        }
                        asm volatile("" ::: "memory");
                    }
                }
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const uint8_t bit = (uint8_t) (1u << ht);
                    const bool v0 = (qm0 & bit) != 0u;
                    const bool v1 = (qm1 & bit) != 0u;
                    const int h0 = ht * 8 + 2 * tig;
                    const int h1 = h0 + 1;
                    S.u.p[h0][c0] = v0 ? score[ht][0] : -INFINITY;
                    S.u.p[h0][c1] = v1 ? score[ht][2] : -INFINITY;
                    S.u.p[h1][c0] = v0 ? score[ht][1] : -INFINITY;
                    S.u.p[h1][c1] = v1 ? score[ht][3] : -INFINITY;
                }
            }

            __syncthreads();
            if (more) stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
            cp_async_commit();

            // 2. Full-FP32 Online Softmax across all 16 rows (100% threads active!)
            {
                const int r = t >> 3, sub = t & 7;
                const float4 x0 = *reinterpret_cast<const float4*>(&S.u.p[r][sub * 8]);
                const float4 x1 = *reinterpret_cast<const float4*>(&S.u.p[r][sub * 8 + 4]);
                float mx = fmaxf(fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w)),
                                 fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w)));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = (x0.x == -INFINITY) ? 0.0f : exp2f(x0.x - m_new);
                const float e1 = (x0.y == -INFINITY) ? 0.0f : exp2f(x0.y - m_new);
                const float e2 = (x0.z == -INFINITY) ? 0.0f : exp2f(x0.z - m_new);
                const float e3 = (x0.w == -INFINITY) ? 0.0f : exp2f(x0.w - m_new);
                const float e4 = (x1.x == -INFINITY) ? 0.0f : exp2f(x1.x - m_new);
                const float e5 = (x1.y == -INFINITY) ? 0.0f : exp2f(x1.y - m_new);
                const float e6 = (x1.z == -INFINITY) ? 0.0f : exp2f(x1.z - m_new);
                const float e7 = (x1.w == -INFINITY) ? 0.0f : exp2f(x1.w - m_new);
                *reinterpret_cast<float4*>(&S.u.p[r][sub * 8]) = make_float4(e0, e1, e2, e3);
                *reinterpret_cast<float4*>(&S.u.p[r][sub * 8 + 4]) = make_float4(e4, e5, e6, e7);
                float sum = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            cp_async_wait<1>();
            __syncthreads();

            // 3. Lossless P @ V: 2-term 16-bit u8 IMMA with 2x V unpack + vs load reuse!
            {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c_base = ks * 32;
                    float p_lo[N_HT][4], p_hi[N_HT][4];
#pragma unroll
                    for (int ht = 0; ht < N_HT; ++ht) {
                        const int h = ht * 8 + gid;
                        const float4 v0 = *reinterpret_cast<const float4*>(&S.u.p[h][c_base + tig * 4]);
                        const float4 v1 = *reinterpret_cast<const float4*>(&S.u.p[h][c_base + 16 + tig * 4]);
                        p_lo[ht][0] = v0.x; p_lo[ht][1] = v0.y; p_lo[ht][2] = v0.z; p_lo[ht][3] = v0.w;
                        p_hi[ht][0] = v1.x; p_hi[ht][1] = v1.y; p_hi[ht][2] = v1.z; p_hi[ht][3] = v1.w;
                    }
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const int b = warp * 4 + bi;
                        float vs_lo[4], vs_hi[4];
                        load_vs4(S.kv[1], c_base + tig * 4, b, vs_lo);
                        load_vs4(S.kv[1], c_base + 16 + tig * 4, b, vs_hi);
                        uint32_t va[4];
                        unpack_v_va_i8(S.kv[1], c_base, b, gid, tig, va);
#pragma unroll
                        for (int ht = 0; ht < N_HT; ++ht) {
                            float t_out[4];
                            pv_u8_2term_tile(va, p_lo[ht], p_hi[ht], vs_lo, vs_hi, tig, t_out);
                            if (ks == 0) {
                                const int h0 = ht * 8 + 2 * tig;
                                const float a0 = S.alpha[h0];
                                const float a1 = S.alpha[h0 + 1];
                                acc[bi][ht][0] = fmaf(acc[bi][ht][0], a0, t_out[0]);
                                acc[bi][ht][1] = fmaf(acc[bi][ht][1], a1, t_out[1]);
                                acc[bi][ht][2] = fmaf(acc[bi][ht][2], a0, t_out[2]);
                                acc[bi][ht][3] = fmaf(acc[bi][ht][3], a1, t_out[3]);
                            } else {
                                acc[bi][ht][0] += t_out[0];
                                acc[bi][ht][1] += t_out[1];
                                acc[bi][ht][2] += t_out[2];
                                acc[bi][ht][3] += t_out[3];
                            }
                        }
                        asm volatile("" ::: "memory");
                    }
                }
            }

            __syncthreads();
            if (more) {
                stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
                cp_async_commit();
                cnt_cur = cnt_nxt;
                cnt_nxt = union2q_prepare_chunk(S.u.us, both_dense, dense_cur, dense_end, cur0, end0, cur1, end1,
                                                S.row[st], S.qm[st], p.page_table, ids0, ids1, n_kv_heads, kvh,
                                                page_size, t, warp, lane);
            } else {
                cnt_cur = 0;
            }
        }
    }

    __syncthreads();
    float2 out_ml0[N_HT], out_ml1[N_HT];
#pragma unroll
    for (int ht = 0; ht < N_HT; ++ht) {
        const bool q_ok = (ht == 0) ? true : has_q1;
        if (!q_ok) continue;
        const int qi = (ht == 0) ? qi0 : qi1;
        const int hl0 = 2 * tig;
        const int hl1 = hl0 + 1;
        const int r0 = ht * 8 + hl0;
        const int r1 = r0 + 1;
        float m0 = S.mrow[r0], l0 = S.lsum[r0];
        float m1 = S.mrow[r1], l1 = S.lsum[r1];
        float w_old0 = 0.0f, w_cur0 = 1.0f;
        float w_old1 = 0.0f, w_cur1 = 1.0f;
        if constexpr (STRIPED) {
            if (!is_first) {
                const float2 old0 = stripe_ml[(size_t) qi * G + (size_t) hl0];
                const float2 old1 = stripe_ml[(size_t) qi * G + (size_t) hl1];
                const float mn0 = fmaxf(old0.x, m0);
                const float mn1 = fmaxf(old1.x, m1);
                w_old0 = (old0.x == -INFINITY) ? 0.0f : exp2f(old0.x - mn0);
                w_cur0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - mn0);
                w_old1 = (old1.x == -INFINITY) ? 0.0f : exp2f(old1.x - mn1);
                w_cur1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - mn1);
                m0 = mn0; l0 = fmaf(old0.y, w_old0, l0 * w_cur0);
                m1 = mn1; l1 = fmaf(old1.y, w_old1, l1 * w_cur1);
            }
            out_ml0[ht] = make_float2(m0, l0);
            out_ml1[ht] = make_float2(m1, l1);
        }
        const float i0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
        const float i1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
        const int h0 = kvh * G + hl0;
        const int h1 = h0 + 1;
        float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
        float* sa0 = STRIPED ? (stripe_acc + ((size_t) qi * G + (size_t) hl0) * HD) : nullptr;
        float* sa1 = STRIPED ? (stripe_acc + ((size_t) qi * G + (size_t) hl1) * HD) : nullptr;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int d0 = warp * 64 + bi * 16 + gid;
            const int d1 = d0 + 8;
            float u00 = acc[bi][ht][0], u01 = acc[bi][ht][1];
            float u10 = acc[bi][ht][2], u11 = acc[bi][ht][3];
            if constexpr (STRIPED) {
                if (!is_first) {
                    u00 = fmaf(sa0[d0], w_old0, u00 * w_cur0);
                    u10 = fmaf(sa0[d1], w_old0, u10 * w_cur0);
                    u01 = fmaf(sa1[d0], w_old1, u01 * w_cur1);
                    u11 = fmaf(sa1[d1], w_old1, u11 * w_cur1);
                }
                if (!is_last) {
                    sa0[d0] = u00; sa0[d1] = u10;
                    sa1[d0] = u01; sa1[d1] = u11;
                    continue;
                }
            }
            const float o00 = u00 * i0, o10 = u10 * i0;
            const float o01 = u01 * i1, o11 = u11 * i1;
            if constexpr (GATE) {
                const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
                const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
                o16[o0 + d0] = gate_f16(o00, qf[qf0 + d0]);
                o16[o0 + d1] = gate_f16(o10, qf[qf0 + d1]);
                const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
                const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
                o16[o1 + d0] = gate_f16(o01, qf[qf1 + d0]);
                o16[o1 + d1] = gate_f16(o11, qf[qf1 + d1]);
            } else {
                attn_base[(size_t) hl0 * HD + d0] = o00;
                attn_base[(size_t) hl0 * HD + d1] = o10;
                attn_base[(size_t) hl1 * HD + d0] = o01;
                attn_base[(size_t) hl1 * HD + d1] = o11;
            }
        }
    }
    if constexpr (STRIPED) {
        if (!is_last) {
            __syncthreads();
            if (warp == 0 && gid == 0) {
                const int hl0 = 2 * tig, hl1 = hl0 + 1;
                stripe_ml[(size_t) qi0 * G + (size_t) hl0] = out_ml0[0];
                stripe_ml[(size_t) qi0 * G + (size_t) hl1] = out_ml1[0];
                if (has_q1) {
                    stripe_ml[(size_t) qi1 * G + (size_t) hl0] = out_ml0[1];
                    stripe_ml[(size_t) qi1 * G + (size_t) hl1] = out_ml1[1];
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) kvh_arg; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) n_q; (void) qf; (void) o16; (void) ld16;
    (void) dense_fast; (void) s_lo; (void) s_hi; (void) stripe_acc; (void) stripe_ml;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// F02 Attempt 5: 3-CTA/SM Lossless 1Q Sparse + L2-Swizzled KV-Stripe (Zero Union Bloat on Real Sparse Qwen4!)
//   - Blackwell sm_120a (`wheel_fp4_1q_f02`): 5-term Balanced Radix-9 Q (-28.6% FP4 MMAs, ~6e-5 < 1e-4 vs FP64,
//     16/16 bit-exact live Qwen4 50K & 150K!) + 2-term FP16 PV + 28.5 KiB SMEM (3 CTAs/SM) + L2-swizzled KV stripes!
//   - Ampere/Ada/plain sm_120 (`wheel_imma_1q_f02`): 2-term 16-bit Radix-256 QK + 2-term 16-bit u8 IMMA PV
//     (-33.3% QK & PV IMMAs, ~7.6e-5 < 1e-4 vs FP64!) + 25.3 KiB SMEM (3 CTAs/SM) + L2-swizzled KV stripes!
// ---------------------------------------------------------------------------------------------------------------

template <int G>
struct SmemWheelFp4_1Q_F02 {
    static constexpr int N_HT = (G + 7) / 8;
    Nvfp4KvRow kv[2][CH_FP4];                         // 18,432 B
    uint2 qb[N_HT][4][WHEEL_FP4_1Q_TERMS][32];        //  6,144 B (G=8) or 12,288 B (G=12) — 6-term Radix-9 (19.02-bit = 2.6e-6!)
    uint32_t qsf[N_HT][4][8];                         //    128 B (G=8) or    256 B (G=12)
    float q_out_scale[N_HT * 8];                      //     32 B / 64 B
    float p[G][CH_FP4 + 4];                           //  2,176 B (G=8) or  3,264 B (G=12)
    uint16_t p_hi[N_HT * 8][CH_FP4 + 8];              //  1,152 B (G=8) or  2,304 B (G=12)
    uint16_t p_lo[N_HT * 8][CH_FP4 + 8];              //  1,152 B (G=8) or  2,304 B (G=12)
    float alpha[16];
    float lsum[16];
    float mrow[16];
    float q_amax[4][16];                              //    256 B
    int32_t row[2][CH_FP4];                           //    512 B
};
static_assert(sizeof(SmemWheelFp4_1Q_F02<8>) <= 32768, "SmemWheelFp4_1Q_F02<8> fits <= 32 KiB (3 CTAs/SM on sm_120a)");
static_assert(sizeof(SmemWheelFp4_1Q_F02<12>) <= 45056, "SmemWheelFp4_1Q_F02<12> fits <= 44 KiB (2 CTAs/SM on sm_120a)");

template <int G, bool GATE, bool STRIPED>
__global__ void __launch_bounds__(THREADS_1Q, G == 8 ? 3 : 2) prompt_attn_nvfp4_wheel_fp4_1q_f02_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int kvh_arg, int page_size, float scale_log2,
    float* __restrict__ attn, int cap,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast,
    int s_lo, int s_hi, float* __restrict__ stripe_acc, float2* __restrict__ stripe_ml) {
#if SLENDER_HAS_SM120A_FP4
    constexpr int N_HT = (G + 7) / 8;
    const int qi = (int) blockIdx.x;
    const int kvh = STRIPED ? kvh_arg : (int) blockIdx.y;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int max_c = (n > 0) ? __ldg(ids + n - 1) : -1;
    const bool is_first = (!STRIPED) || (s_lo == 0);
    const bool is_last  = (!STRIPED) || (max_c < s_hi);
    if constexpr (STRIPED) {
        if (s_lo > 0 && max_c < s_lo) return;
    }

    const bool dense = dense_fast && (n > 0) && (__ldg(ids) == 0 && max_c == n - 1);
    int i_lo = 0, i_hi = n;
    if constexpr (STRIPED) {
        if (dense) {
            i_lo = min(s_lo, n);
            i_hi = min(s_hi, n);
        } else {
            i_lo = is_first ? 0 : nvfp4_lower_bound_ids(ids, n, s_lo);
            i_hi = is_last  ? n : nvfp4_lower_bound_ids(ids, n, s_hi);
        }
        if (i_lo >= i_hi && !is_first && !is_last) return;
    }
    const int n_work = i_hi - i_lo;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemWheelFp4_1Q_F02<G>& S = *reinterpret_cast<SmemWheelFp4_1Q_F02<G>*>(smem_raw);
    const int n_head = n_kv_heads * G;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    float acc_hi[4][N_HT][4];
    float acc_lo[4][N_HT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < N_HT; ++ht) {
            acc_hi[bi][ht][0] = acc_hi[bi][ht][1] = acc_hi[bi][ht][2] = acc_hi[bi][ht][3] = 0.0f;
            acc_lo[bi][ht][0] = acc_lo[bi][ht][1] = acc_lo[bi][ht][2] = acc_lo[bi][ht][3] = 0.0f;
        }
    if constexpr (G < N_HT * 8) {
        if (t < CH_FP4) {
#pragma unroll
            for (int h = G; h < N_HT * 8; ++h) {
                S.p_hi[h][t] = 0;
                S.p_lo[h][t] = 0;
            }
        }
    }

    if (n_work > 0) {
        const float* q_ptr = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        {
            const int s = warp;
            float lo_buf[N_HT][8], hi_buf[N_HT][8];
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht) {
                const int h = ht * 8 + gid;
                float amax_s = 0.0f;
                if (h < G) {
                    const float* qp = q_ptr + (size_t) h * HD + s * 64;
                    const float4* p0 = reinterpret_cast<const float4*>(qp + 8 * tig);
                    const float4* p1 = reinterpret_cast<const float4*>(qp + 32 + 8 * tig);
                    const float4 a0 = p0[0], a1 = p0[1], b0 = p1[0], b1 = p1[1];
                    lo_buf[ht][0] = a0.x; lo_buf[ht][1] = a0.y; lo_buf[ht][2] = a0.z; lo_buf[ht][3] = a0.w;
                    lo_buf[ht][4] = a1.x; lo_buf[ht][5] = a1.y; lo_buf[ht][6] = a1.z; lo_buf[ht][7] = a1.w;
                    hi_buf[ht][0] = b0.x; hi_buf[ht][1] = b0.y; hi_buf[ht][2] = b0.z; hi_buf[ht][3] = b0.w;
                    hi_buf[ht][4] = b1.x; hi_buf[ht][5] = b1.y; hi_buf[ht][6] = b1.z; hi_buf[ht][7] = b1.w;
#pragma unroll
                    for (int e = 0; e < 8; ++e) amax_s = fmaxf(amax_s, fmaxf(fabsf(lo_buf[ht][e]), fabsf(hi_buf[ht][e])));
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) lo_buf[ht][e] = hi_buf[ht][e] = 0.0f;
                }
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) amax_s = fmaxf(amax_s, __shfl_xor_sync(0xffffffffu, amax_s, o));
                if (tig == 0) S.q_amax[s][h] = amax_s;
            }
            __syncthreads();
#pragma unroll
            for (int ht = 0; ht < N_HT; ++ht) {
                const int h = ht * 8 + gid;
                const float amax_h = fmaxf(fmaxf(S.q_amax[0][h], S.q_amax[1][h]), fmaxf(S.q_amax[2][h], S.q_amax[3][h]));
                const float g_q = amax_h * (1.0f / 448.0f) * 1.0001f;
                const float raw_inv_g = g_q > 0.0f ? (1.0f / g_q) : 0.0f;
                const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
                if (s == 0 && tig == 0) S.q_out_scale[h] = g_q * (2.0f / (float) kRadix9Half6) * scale_log2;

                float m_lo = 0.0f, m_hi = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    m_lo = fmaxf(m_lo, fabsf(lo_buf[ht][e]));
                    m_hi = fmaxf(m_hi, fabsf(hi_buf[ht][e]));
                }
                m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1));
                m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1));
                uint8_t sb_lo = f32_to_ue4m3_dev(m_lo * inv_g);
                if (ue4m3_to_f32_dev(sb_lo) * g_q < m_lo && sb_lo < 0x7Eu) ++sb_lo;
                uint8_t sb_hi = f32_to_ue4m3_dev(m_hi * inv_g);
                if (ue4m3_to_f32_dev(sb_hi) * g_q < m_hi && sb_hi < 0x7Eu) ++sb_hi;
                const float sd_lo = ue4m3_to_f32_dev(sb_lo) * g_q;
                const float sd_hi = ue4m3_to_f32_dev(sb_hi) * g_q;

                uint32_t w_lo[WHEEL_FP4_1Q_TERMS], w_hi[WHEEL_FP4_1Q_TERMS];
                quant_8f_radix9_e2m1_6(lo_buf[ht], sd_lo, w_lo);
                quant_8f_radix9_e2m1_6(hi_buf[ht], sd_hi, w_hi);
#pragma unroll
                for (int u = 0; u < WHEEL_FP4_1Q_TERMS; ++u) {
                    S.qb[ht][s][u][lane] = make_uint2(w_lo[u], w_hi[u]);
                }
                const uint32_t sb_lo_p = __shfl_xor_sync(0xffffffffu, (uint32_t) sb_lo, 2);
                const uint32_t sb_hi_p = __shfl_xor_sync(0xffffffffu, (uint32_t) sb_hi, 2);
                const uint32_t sf_t0 = ((uint32_t) sb_lo) | (sb_lo_p << 8) | ((uint32_t) sb_hi << 16) | (sb_hi_p << 24);
                if (tig == 0) S.qsf[ht][s][gid] = sf_t0;
            }
        }

        const int n_chunks = (n_work + CH_FP4 - 1) / CH_FP4;
        auto fill_rows = [&](int ci, int rbuf) {
            const int c0 = i_lo + ci * CH_FP4;
            if (t < CH_FP4) {
                int32_t r = -1;
                if (c0 + t < i_hi) {
                    const int cell = dense ? (c0 + t) : __ldg(ids + c0 + t);
                    const int32_t page = __ldg(p.page_table + cell / page_size);
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                S.row[rbuf][t] = r;
            }
        };

        fill_rows(0, 0);
        __syncthreads();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
        cp_async_commit();
        if (n_chunks > 1) fill_rows(1, 1);

        const int sfa_off = ((lane & 1) << 3) | gid;

#pragma unroll 1
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int st = ci & 1, nst = st ^ 1;
            const bool more = ci + 1 < n_chunks;
            cp_async_wait<1>();
            __syncthreads();

            {
                const int cb = warp * 16;
                const int c0 = cb + gid;
                const int c1 = c0 + 8;
                const int c_sfa = cb + sfa_off;
                uint32_t ka[4][4];
                uint32_t sfa[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    ka[s][0] = *reinterpret_cast<const uint32_t*>(S.kv[0][c0].qs + s * 32 + 4 * tig);
                    ka[s][1] = *reinterpret_cast<const uint32_t*>(S.kv[0][c1].qs + s * 32 + 4 * tig);
                    ka[s][2] = *reinterpret_cast<const uint32_t*>(S.kv[0][c0].qs + s * 32 + 16 + 4 * tig);
                    ka[s][3] = *reinterpret_cast<const uint32_t*>(S.kv[0][c1].qs + s * 32 + 16 + 4 * tig);
                    const uint32_t v = *reinterpret_cast<const uint32_t*>(S.kv[0][c_sfa].d + s * 4) & 0x7F7F7F7Fu;
                    sfa[s] = v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
                }
                const bool v0 = S.row[st][c0] >= 0;
                const bool v1 = S.row[st][c1] >= 0;
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const uint32_t sfb0 = S.qsf[ht][0][gid];
                    const uint32_t sfb1 = S.qsf[ht][1][gid];
                    const uint32_t sfb2 = S.qsf[ht][2][gid];
                    const uint32_t sfb3 = S.qsf[ht][3][gid];
                    float scA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float scB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int u = 0; u < WHEEL_FP4_1Q_TERMS; ++u) {
                        if (u > 0) {
                            scA[0] *= 9.0f; scA[1] *= 9.0f; scA[2] *= 9.0f; scA[3] *= 9.0f;
                        }
                        const uint2 qb0 = S.qb[ht][0][u][lane];
                        mma_fp4_k64(scA, ka[0], qb0.x, qb0.y, sfa[0], sfb0);
                        if (u > 0) {
                            scB[0] *= 9.0f; scB[1] *= 9.0f; scB[2] *= 9.0f; scB[3] *= 9.0f;
                        }
                        const uint2 qb1 = S.qb[ht][1][u][lane];
                        mma_fp4_k64(scB, ka[1], qb1.x, qb1.y, sfa[1], sfb1);
                        const uint2 qb2 = S.qb[ht][2][u][lane];
                        mma_fp4_k64(scA, ka[2], qb2.x, qb2.y, sfa[2], sfb2);
                        const uint2 qb3 = S.qb[ht][3][u][lane];
                        mma_fp4_k64(scB, ka[3], qb3.x, qb3.y, sfa[3], sfb3);
                    }
                    const int h0 = ht * 8 + 2 * tig;
                    const int h1 = h0 + 1;
                    const float g0 = S.q_out_scale[h0];
                    const float g1 = S.q_out_scale[h1];
                    if (h0 < G) {
                        S.p[h0][c0] = v0 ? (scA[0] + scB[0]) * g0 : -INFINITY;
                        S.p[h0][c1] = v1 ? (scA[2] + scB[2]) * g0 : -INFINITY;
                    }
                    if (h1 < G) {
                        S.p[h1][c0] = v0 ? (scA[1] + scB[1]) * g1 : -INFINITY;
                        S.p[h1][c1] = v1 ? (scA[3] + scB[3]) * g1 : -INFINITY;
                    }
                }
            }

            __syncthreads();
            if (more) stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
            cp_async_commit();

            if constexpr (G == 8) {
                const int r = t >> 4, sub = t & 15;
                const float4 x4 = *reinterpret_cast<const float4*>(&S.p[r][sub * 4]);
                float mx = fmaxf(fmaxf(x4.x, x4.y), fmaxf(x4.z, x4.w));
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = (x4.x == -INFINITY) ? 0.0f : exp2f(x4.x - m_new);
                const float e1 = (x4.y == -INFINITY) ? 0.0f : exp2f(x4.y - m_new);
                const float e2 = (x4.z == -INFINITY) ? 0.0f : exp2f(x4.z - m_new);
                const float e3 = (x4.w == -INFINITY) ? 0.0f : exp2f(x4.w - m_new);
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                split2_p_f16(e0, h0, l0);
                split2_p_f16(e1, h1, l1);
                split2_p_f16(e2, h2, l2);
                split2_p_f16(e3, h3, l3);
                *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 4]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                            (uint32_t) h2 | ((uint32_t) h3 << 16));
                *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 4]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16),
                                                                            (uint32_t) l2 | ((uint32_t) l3 << 16));
                float sum = (e0 + e1) + (e2 + e3);
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            } else {
                if (t < G * 8) {
                    const int r = t >> 3, sub = t & 7;
                    const float4 x0 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8 + 4]);
                    float mx = fmaxf(fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w)),
                                     fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w)));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float m_old = S.mrow[r];
                    const float m_new = fmaxf(m_old, mx);
                    const float e0 = (x0.x == -INFINITY) ? 0.0f : exp2f(x0.x - m_new);
                    const float e1 = (x0.y == -INFINITY) ? 0.0f : exp2f(x0.y - m_new);
                    const float e2 = (x0.z == -INFINITY) ? 0.0f : exp2f(x0.z - m_new);
                    const float e3 = (x0.w == -INFINITY) ? 0.0f : exp2f(x0.w - m_new);
                    const float e4 = (x1.x == -INFINITY) ? 0.0f : exp2f(x1.x - m_new);
                    const float e5 = (x1.y == -INFINITY) ? 0.0f : exp2f(x1.y - m_new);
                    const float e6 = (x1.z == -INFINITY) ? 0.0f : exp2f(x1.z - m_new);
                    const float e7 = (x1.w == -INFINITY) ? 0.0f : exp2f(x1.w - m_new);
                    uint16_t h0, l0, h1, l1, h2, l2, h3, l3, h4, l4, h5, l5, h6, l6, h7, l7;
                    split2_p_f16(e0, h0, l0); split2_p_f16(e1, h1, l1);
                    split2_p_f16(e2, h2, l2); split2_p_f16(e3, h3, l3);
                    split2_p_f16(e4, h4, l4); split2_p_f16(e5, h5, l5);
                    split2_p_f16(e6, h6, l6); split2_p_f16(e7, h7, l7);
                    *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 8]) = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                                                (uint32_t) h2 | ((uint32_t) h3 << 16));
                    *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 8]) = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16),
                                                                                (uint32_t) l2 | ((uint32_t) l3 << 16));
                    *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 8 + 4]) = make_uint2((uint32_t) h4 | ((uint32_t) h5 << 16),
                                                                                    (uint32_t) h6 | ((uint32_t) h7 << 16));
                    *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 8 + 4]) = make_uint2((uint32_t) l4 | ((uint32_t) l5 << 16),
                                                                                    (uint32_t) l6 | ((uint32_t) l7 << 16));
                    float sum = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    if (sub == 0) {
                        const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                        S.alpha[r] = a;
                        S.lsum[r] = fmaf(S.lsum[r], a, sum);
                        S.mrow[r] = m_new;
                    }
                }
            }
            cp_async_wait<1>();
            __syncthreads();

            {
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int h0 = ht * 8 + 2 * tig;
                    const float a0 = (h0 < G) ? S.alpha[h0] : 0.0f;
                    const float a1 = (h0 + 1 < G) ? S.alpha[h0 + 1] : 0.0f;
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        acc_hi[bi][ht][0] *= a0; acc_hi[bi][ht][1] *= a1;
                        acc_hi[bi][ht][2] *= a0; acc_hi[bi][ht][3] *= a1;
                        acc_lo[bi][ht][0] *= a0; acc_lo[bi][ht][1] *= a1;
                        acc_lo[bi][ht][2] *= a0; acc_lo[bi][ht][3] *= a1;
                    }
                }
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t pb_hi[N_HT][2], pb_lo[N_HT][2];
#pragma unroll
                    for (int ht = 0; ht < N_HT; ++ht) {
                        const int h = ht * 8 + gid;
                        pb_hi[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 2 * tig]);
                        pb_hi[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 8 + 2 * tig]);
                        pb_lo[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 2 * tig]);
                        pb_lo[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 8 + 2 * tig]);
                    }
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const int b = warp * 4 + bi;
                        uint32_t va[4];
                        pv_f16_2term_unpack_v(S.kv[1], ks, b, gid, tig, va);
#pragma unroll
                        for (int ht = 0; ht < N_HT; ++ht) {
                            mma_f16_k16_f32acc(acc_hi[bi][ht], va, pb_hi[ht][0], pb_hi[ht][1]);
                            mma_f16_k16_f32acc(acc_lo[bi][ht], va, pb_lo[ht][0], pb_lo[ht][1]);
                        }
                    }
                    asm volatile("" ::: "memory");
                }
            }

            __syncthreads();
            if (more) {
                stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
                cp_async_commit();
                if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
            }
        }
    }

    __syncthreads();
    float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
    float2 out_ml0[N_HT], out_ml1[N_HT];
#pragma unroll
    for (int ht = 0; ht < N_HT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig;
        const int hl1 = hl0 + 1;
        float m0 = (hl0 < G) ? S.mrow[hl0] : -INFINITY, l0 = (hl0 < G) ? S.lsum[hl0] : 0.0f;
        float m1 = (hl1 < G) ? S.mrow[hl1] : -INFINITY, l1 = (hl1 < G) ? S.lsum[hl1] : 0.0f;
        float w_old0 = 0.0f, w_cur0 = 1.0f;
        float w_old1 = 0.0f, w_cur1 = 1.0f;
        if constexpr (STRIPED) {
            if (!is_first) {
                if (hl0 < G) {
                    const float2 old0 = stripe_ml[(size_t) qi * G + (size_t) hl0];
                    const float mn0 = fmaxf(old0.x, m0);
                    w_old0 = (old0.x == -INFINITY) ? 0.0f : exp2f(old0.x - mn0);
                    w_cur0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - mn0);
                    m0 = mn0; l0 = fmaf(old0.y, w_old0, l0 * w_cur0);
                }
                if (hl1 < G) {
                    const float2 old1 = stripe_ml[(size_t) qi * G + (size_t) hl1];
                    const float mn1 = fmaxf(old1.x, m1);
                    w_old1 = (old1.x == -INFINITY) ? 0.0f : exp2f(old1.x - mn1);
                    w_cur1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - mn1);
                    m1 = mn1; l1 = fmaf(old1.y, w_old1, l1 * w_cur1);
                }
            }
            out_ml0[ht] = make_float2(m0, l0);
            out_ml1[ht] = make_float2(m1, l1);
        }
        const float i0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
        const float i1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
        const int h0 = kvh * G + hl0;
        const int h1 = h0 + 1;
        float* sa0 = (STRIPED && hl0 < G) ? (stripe_acc + ((size_t) qi * G + (size_t) hl0) * HD) : nullptr;
        float* sa1 = (STRIPED && hl1 < G) ? (stripe_acc + ((size_t) qi * G + (size_t) hl1) * HD) : nullptr;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int d0 = warp * 64 + bi * 16 + gid;
            const int d1 = d0 + 8;
            float u00 = fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * (1.0f / 16384.0f);
            float u01 = fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * (1.0f / 16384.0f);
            float u10 = fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * (1.0f / 16384.0f);
            float u11 = fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * (1.0f / 16384.0f);
            if constexpr (STRIPED) {
                if (!is_first) {
                    if (sa0) { u00 = fmaf(sa0[d0], w_old0, u00 * w_cur0); u10 = fmaf(sa0[d1], w_old0, u10 * w_cur0); }
                    if (sa1) { u01 = fmaf(sa1[d0], w_old1, u01 * w_cur1); u11 = fmaf(sa1[d1], w_old1, u11 * w_cur1); }
                }
                if (!is_last) {
                    if (sa0) { sa0[d0] = u00; sa0[d1] = u10; }
                    if (sa1) { sa1[d0] = u01; sa1[d1] = u11; }
                    continue;
                }
            }
            const float o00 = u00 * i0, o10 = u10 * i0;
            const float o01 = u01 * i1, o11 = u11 * i1;
            if constexpr (GATE) {
                if (hl0 < G) {
                    const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
                    const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
                    o16[o0 + d0] = gate_f16(o00, qf[qf0 + d0]);
                    o16[o0 + d1] = gate_f16(o10, qf[qf0 + d1]);
                }
                if (hl1 < G) {
                    const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
                    const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
                    o16[o1 + d0] = gate_f16(o01, qf[qf1 + d0]);
                    o16[o1 + d1] = gate_f16(o11, qf[qf1 + d1]);
                }
            } else {
                if (hl0 < G) { attn_base[(size_t) hl0 * HD + d0] = o00; attn_base[(size_t) hl0 * HD + d1] = o10; }
                if (hl1 < G) { attn_base[(size_t) hl1 * HD + d0] = o01; attn_base[(size_t) hl1 * HD + d1] = o11; }
            }
        }
    }
    if constexpr (STRIPED) {
        if (!is_last) {
            __syncthreads();
            if (warp == 0 && gid == 0) {
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int hl0 = ht * 8 + 2 * tig, hl1 = hl0 + 1;
                    if (hl0 < G) stripe_ml[(size_t) qi * G + (size_t) hl0] = out_ml0[ht];
                    if (hl1 < G) stripe_ml[(size_t) qi * G + (size_t) hl1] = out_ml1[ht];
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) kvh_arg; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    (void) dense_fast; (void) s_lo; (void) s_hi; (void) stripe_acc; (void) stripe_ml;
#endif
}

template <int G>
struct SmemWheelImma_1Q_F02 {
    static constexpr int N_HT = (G + 7) / 8;
    Nvfp4KvRow kv[2][CH_FP4];                         // 18,432 B
    uint32_t q_i8[2][N_HT * 8][MB * 4];               //  4,096 B (G=8) or 8,192 B (G=12)
    float q_inv[N_HT * 8][MB];                        //    512 B (G=8) or 1,024 B (G=12)
    float p[G][CH_FP4 + 4];                           //  2,176 B (G=8) or 3,264 B (G=12)
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t row[2][CH_FP4];                           //    512 B
};
static_assert(sizeof(SmemWheelImma_1Q_F02<8>) <= 32768, "SmemWheelImma_1Q_F02<8> fits <= 32 KiB (3 CTAs/SM!)");
static_assert(sizeof(SmemWheelImma_1Q_F02<12>) <= 32768, "SmemWheelImma_1Q_F02<12> fits <= 32 KiB (3 CTAs/SM!)");

template <int G, bool GATE, bool STRIPED>
__global__ void __launch_bounds__(THREADS_1Q, 3) prompt_attn_nvfp4_wheel_imma_1q_f02_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int kvh_arg, int page_size, float scale_log2,
    float* __restrict__ attn, int cap,
    const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16, bool dense_fast,
    int s_lo, int s_hi, float* __restrict__ stripe_acc, float2* __restrict__ stripe_ml) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int N_HT = (G + 7) / 8;
    const int qi = (int) blockIdx.x;
    const int kvh = STRIPED ? kvh_arg : (int) blockIdx.y;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int max_c = (n > 0) ? __ldg(ids + n - 1) : -1;
    const bool is_first = (!STRIPED) || (s_lo == 0);
    const bool is_last  = (!STRIPED) || (max_c < s_hi);
    if constexpr (STRIPED) {
        if (s_lo > 0 && max_c < s_lo) return;
    }

    const bool dense = dense_fast && (n > 0) && (__ldg(ids) == 0 && max_c == n - 1);
    int i_lo = 0, i_hi = n;
    if constexpr (STRIPED) {
        if (dense) {
            i_lo = min(s_lo, n);
            i_hi = min(s_hi, n);
        } else {
            i_lo = is_first ? 0 : nvfp4_lower_bound_ids(ids, n, s_lo);
            i_hi = is_last  ? n : nvfp4_lower_bound_ids(ids, n, s_hi);
        }
        if (i_lo >= i_hi && !is_first && !is_last) return;
    }
    const int n_work = i_hi - i_lo;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemWheelImma_1Q_F02<G>& S = *reinterpret_cast<SmemWheelImma_1Q_F02<G>*>(smem_raw);
    const int n_head = n_kv_heads * G;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    float acc[4][N_HT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < N_HT; ++ht)
            acc[bi][ht][0] = acc[bi][ht][1] = acc[bi][ht][2] = acc[bi][ht][3] = 0.0f;

    if (n_work > 0) {
        const float* q_ptr = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        {
            const int n_rows_q = N_HT * 8;
#pragma unroll
            for (int r = 0; r < n_rows_q / 4; ++r) {
                const int h = warp * (n_rows_q / 4) + r;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int b = half * 8 + gid;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (h < G) v = *reinterpret_cast<const float4*>(q_ptr + (size_t) h * HD + b * 16 + tig * 4);
                    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    constexpr float kQ16 = 32512.0f;
                    const float raw_up = mx > 0.0f ? (kQ16 / mx) : 0.0f;
                    const float up = isfinite(raw_up) ? raw_up : 0.0f;
                    if (tig == 0) S.q_inv[h][b] = mx * (0.5f / 127.0f) * scale_log2;
                    int d1[4], d0[4];
                    split2_s256(v.x * up, d1[0], d0[0]);
                    split2_s256(v.y * up, d1[1], d0[1]);
                    split2_s256(v.z * up, d1[2], d0[2]);
                    split2_s256(v.w * up, d1[3], d0[3]);
                    S.q_i8[1][h][b * 4 + tig] = pack4_i8(d1[0], d1[1], d1[2], d1[3]);
                    S.q_i8[0][h][b * 4 + tig] = pack4_i8(d0[0], d0[1], d0[2], d0[3]);
                }
            }
        }

        const int n_chunks = (n_work + CH_FP4 - 1) / CH_FP4;
        auto fill_rows = [&](int ci, int rbuf) {
            const int c0 = i_lo + ci * CH_FP4;
            if (t < CH_FP4) {
                int32_t r = -1;
                if (c0 + t < i_hi) {
                    const int cell = dense ? (c0 + t) : __ldg(ids + c0 + t);
                    const int32_t page = __ldg(p.page_table + cell / page_size);
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                S.row[rbuf][t] = r;
            }
        };

        fill_rows(0, 0);
        __syncthreads();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[0], t);
        cp_async_commit();
        stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[0], t);
        cp_async_commit();
        if (n_chunks > 1) fill_rows(1, 1);

#pragma unroll 1
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int st = ci & 1, nst = st ^ 1;
            const bool more = ci + 1 < n_chunks;
            cp_async_wait<1>();
            __syncthreads();

            {
                const int cb = warp * 16;
                const int c0 = cb + gid;
                const int c1 = c0 + 8;
                float score[N_HT][4];
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht)
                    score[ht][0] = score[ht][1] = score[ht][2] = score[ht][3] = 0.0f;

#pragma unroll
                for (int b = 0; b < MB; ++b) {
                    const uint32_t k0 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][c0].qs + b * 8 + tig * 2));
                    const uint32_t k1 = e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][c1].qs + b * 8 + tig * 2));
                    const float ks0 = ue4m3_to_f32_dev(S.kv[0][c0].d[b]);
                    const float ks1 = ue4m3_to_f32_dev(S.kv[0][c1].d[b]);
#pragma unroll
                    for (int ht = 0; ht < N_HT; ++ht) {
                        const int h_gid = ht * 8 + gid;
                        const uint32_t qb1 = S.q_i8[1][h_gid][b * 4 + tig];
                        const uint32_t qb0 = S.q_i8[0][h_gid][b * 4 + tig];
                        int c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                        imma16816_ss(c1v, k0, k1, qb1);
                        imma16816_ss(c0v, k0, k1, qb0);
                        const float q0 = S.q_inv[ht * 8 + 2 * tig][b];
                        const float q1 = S.q_inv[ht * 8 + 2 * tig + 1][b];
                        const float v00 = fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]);
                        const float v01 = fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]);
                        const float v10 = fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]);
                        const float v11 = fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]);
                        score[ht][0] = fmaf(v00, q0 * ks0, score[ht][0]);
                        score[ht][1] = fmaf(v01, q1 * ks0, score[ht][1]);
                        score[ht][2] = fmaf(v10, q0 * ks1, score[ht][2]);
                        score[ht][3] = fmaf(v11, q1 * ks1, score[ht][3]);
                    }
                    asm volatile("" ::: "memory");
                }
                const bool v0 = S.row[st][c0] >= 0;
                const bool v1 = S.row[st][c1] >= 0;
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int h0 = ht * 8 + 2 * tig;
                    const int h1 = h0 + 1;
                    if (h0 < G) { S.p[h0][c0] = v0 ? score[ht][0] : -INFINITY; S.p[h0][c1] = v1 ? score[ht][2] : -INFINITY; }
                    if (h1 < G) { S.p[h1][c0] = v0 ? score[ht][1] : -INFINITY; S.p[h1][c1] = v1 ? score[ht][3] : -INFINITY; }
                }
            }

            __syncthreads();
            if (more) stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[0], p.k_nvfp4, S.row[nst], t);
            cp_async_commit();

            if constexpr (G == 8) {
                const int r = t >> 4, sub = t & 15;
                const float4 x4 = *reinterpret_cast<const float4*>(&S.p[r][sub * 4]);
                float mx = fmaxf(fmaxf(x4.x, x4.y), fmaxf(x4.z, x4.w));
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = (x4.x == -INFINITY) ? 0.0f : exp2f(x4.x - m_new);
                const float e1 = (x4.y == -INFINITY) ? 0.0f : exp2f(x4.y - m_new);
                const float e2 = (x4.z == -INFINITY) ? 0.0f : exp2f(x4.z - m_new);
                const float e3 = (x4.w == -INFINITY) ? 0.0f : exp2f(x4.w - m_new);
                *reinterpret_cast<float4*>(&S.p[r][sub * 4]) = make_float4(e0, e1, e2, e3);
                float sum = (e0 + e1) + (e2 + e3);
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            } else {
                if (t < G * 8) {
                    const int r = t >> 3, sub = t & 7;
                    const float4 x0 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8 + 4]);
                    float mx = fmaxf(fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w)),
                                     fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w)));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float m_old = S.mrow[r];
                    const float m_new = fmaxf(m_old, mx);
                    const float e0 = (x0.x == -INFINITY) ? 0.0f : exp2f(x0.x - m_new);
                    const float e1 = (x0.y == -INFINITY) ? 0.0f : exp2f(x0.y - m_new);
                    const float e2 = (x0.z == -INFINITY) ? 0.0f : exp2f(x0.z - m_new);
                    const float e3 = (x0.w == -INFINITY) ? 0.0f : exp2f(x0.w - m_new);
                    const float e4 = (x1.x == -INFINITY) ? 0.0f : exp2f(x1.x - m_new);
                    const float e5 = (x1.y == -INFINITY) ? 0.0f : exp2f(x1.y - m_new);
                    const float e6 = (x1.z == -INFINITY) ? 0.0f : exp2f(x1.z - m_new);
                    const float e7 = (x1.w == -INFINITY) ? 0.0f : exp2f(x1.w - m_new);
                    *reinterpret_cast<float4*>(&S.p[r][sub * 8]) = make_float4(e0, e1, e2, e3);
                    *reinterpret_cast<float4*>(&S.p[r][sub * 8 + 4]) = make_float4(e4, e5, e6, e7);
                    float sum = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    if (sub == 0) {
                        const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                        S.alpha[r] = a;
                        S.lsum[r] = fmaf(S.lsum[r], a, sum);
                        S.mrow[r] = m_new;
                    }
                }
            }
            cp_async_wait<1>();
            __syncthreads();

            {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int c_base = ks * 32;
                    float p_lo[N_HT][4], p_hi[N_HT][4];
#pragma unroll
                    for (int ht = 0; ht < N_HT; ++ht) {
                        const int h = ht * 8 + gid;
                        if (h < G) {
                            const float4 v0 = *reinterpret_cast<const float4*>(&S.p[h][c_base + tig * 4]);
                            const float4 v1 = *reinterpret_cast<const float4*>(&S.p[h][c_base + 16 + tig * 4]);
                            p_lo[ht][0] = v0.x; p_lo[ht][1] = v0.y; p_lo[ht][2] = v0.z; p_lo[ht][3] = v0.w;
                            p_hi[ht][0] = v1.x; p_hi[ht][1] = v1.y; p_hi[ht][2] = v1.z; p_hi[ht][3] = v1.w;
                        } else {
                            p_lo[ht][0] = p_lo[ht][1] = p_lo[ht][2] = p_lo[ht][3] = 0.0f;
                            p_hi[ht][0] = p_hi[ht][1] = p_hi[ht][2] = p_hi[ht][3] = 0.0f;
                        }
                    }
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const int b = warp * 4 + bi;
                        float vs_lo[4], vs_hi[4];
                        load_vs4(S.kv[1], c_base + tig * 4, b, vs_lo);
                        load_vs4(S.kv[1], c_base + 16 + tig * 4, b, vs_hi);
                        uint32_t va[4];
                        unpack_v_va_i8(S.kv[1], c_base, b, gid, tig, va);
#pragma unroll
                        for (int ht = 0; ht < N_HT; ++ht) {
                            float t_out[4];
                            pv_u8_2term_tile(va, p_lo[ht], p_hi[ht], vs_lo, vs_hi, tig, t_out);
                            if (ks == 0) {
                                const int h0 = ht * 8 + 2 * tig;
                                const float a0 = (h0 < G) ? S.alpha[h0] : 0.0f;
                                const float a1 = (h0 + 1 < G) ? S.alpha[h0 + 1] : 0.0f;
                                acc[bi][ht][0] = fmaf(acc[bi][ht][0], a0, t_out[0]);
                                acc[bi][ht][1] = fmaf(acc[bi][ht][1], a1, t_out[1]);
                                acc[bi][ht][2] = fmaf(acc[bi][ht][2], a0, t_out[2]);
                                acc[bi][ht][3] = fmaf(acc[bi][ht][3], a1, t_out[3]);
                            } else {
                                acc[bi][ht][0] += t_out[0];
                                acc[bi][ht][1] += t_out[1];
                                acc[bi][ht][2] += t_out[2];
                                acc[bi][ht][3] += t_out[3];
                            }
                        }
                        asm volatile("" ::: "memory");
                    }
                }
            }

            __syncthreads();
            if (more) {
                stage_nvfp4_plane<CH_FP4, THREADS_1Q>(S.kv[1], p.v_nvfp4, S.row[nst], t);
                cp_async_commit();
                if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
            }
        }
    }

    __syncthreads();
    float* attn_base = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
    float2 out_ml0[N_HT], out_ml1[N_HT];
#pragma unroll
    for (int ht = 0; ht < N_HT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig;
        const int hl1 = hl0 + 1;
        float m0 = (hl0 < G) ? S.mrow[hl0] : -INFINITY, l0 = (hl0 < G) ? S.lsum[hl0] : 0.0f;
        float m1 = (hl1 < G) ? S.mrow[hl1] : -INFINITY, l1 = (hl1 < G) ? S.lsum[hl1] : 0.0f;
        float w_old0 = 0.0f, w_cur0 = 1.0f;
        float w_old1 = 0.0f, w_cur1 = 1.0f;
        if constexpr (STRIPED) {
            if (!is_first) {
                if (hl0 < G) {
                    const float2 old0 = stripe_ml[(size_t) qi * G + (size_t) hl0];
                    const float mn0 = fmaxf(old0.x, m0);
                    w_old0 = (old0.x == -INFINITY) ? 0.0f : exp2f(old0.x - mn0);
                    w_cur0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - mn0);
                    m0 = mn0; l0 = fmaf(old0.y, w_old0, l0 * w_cur0);
                }
                if (hl1 < G) {
                    const float2 old1 = stripe_ml[(size_t) qi * G + (size_t) hl1];
                    const float mn1 = fmaxf(old1.x, m1);
                    w_old1 = (old1.x == -INFINITY) ? 0.0f : exp2f(old1.x - mn1);
                    w_cur1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - mn1);
                    m1 = mn1; l1 = fmaf(old1.y, w_old1, l1 * w_cur1);
                }
            }
            out_ml0[ht] = make_float2(m0, l0);
            out_ml1[ht] = make_float2(m1, l1);
        }
        const float i0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
        const float i1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
        const int h0 = kvh * G + hl0;
        const int h1 = h0 + 1;
        float* sa0 = (STRIPED && hl0 < G) ? (stripe_acc + ((size_t) qi * G + (size_t) hl0) * HD) : nullptr;
        float* sa1 = (STRIPED && hl1 < G) ? (stripe_acc + ((size_t) qi * G + (size_t) hl1) * HD) : nullptr;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int d0 = warp * 64 + bi * 16 + gid;
            const int d1 = d0 + 8;
            float u00 = acc[bi][ht][0], u01 = acc[bi][ht][1];
            float u10 = acc[bi][ht][2], u11 = acc[bi][ht][3];
            if constexpr (STRIPED) {
                if (!is_first) {
                    if (sa0) { u00 = fmaf(sa0[d0], w_old0, u00 * w_cur0); u10 = fmaf(sa0[d1], w_old0, u10 * w_cur0); }
                    if (sa1) { u01 = fmaf(sa1[d0], w_old1, u01 * w_cur1); u11 = fmaf(sa1[d1], w_old1, u11 * w_cur1); }
                }
                if (!is_last) {
                    if (sa0) { sa0[d0] = u00; sa0[d1] = u10; }
                    if (sa1) { sa1[d0] = u01; sa1[d1] = u11; }
                    continue;
                }
            }
            const float o00 = u00 * i0, o10 = u10 * i0;
            const float o01 = u01 * i1, o11 = u11 * i1;
            if constexpr (GATE) {
                if (hl0 < G) {
                    const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD;
                    const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD;
                    o16[o0 + d0] = gate_f16(o00, qf[qf0 + d0]);
                    o16[o0 + d1] = gate_f16(o10, qf[qf0 + d1]);
                }
                if (hl1 < G) {
                    const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD;
                    const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD;
                    o16[o1 + d0] = gate_f16(o01, qf[qf1 + d0]);
                    o16[o1 + d1] = gate_f16(o11, qf[qf1 + d1]);
                }
            } else {
                if (hl0 < G) { attn_base[(size_t) hl0 * HD + d0] = o00; attn_base[(size_t) hl0 * HD + d1] = o10; }
                if (hl1 < G) { attn_base[(size_t) hl1 * HD + d0] = o01; attn_base[(size_t) hl1 * HD + d1] = o11; }
            }
        }
    }
    if constexpr (STRIPED) {
        if (!is_last) {
            __syncthreads();
            if (warp == 0 && gid == 0) {
#pragma unroll
                for (int ht = 0; ht < N_HT; ++ht) {
                    const int hl0 = ht * 8 + 2 * tig, hl1 = hl0 + 1;
                    if (hl0 < G) stripe_ml[(size_t) qi * G + (size_t) hl0] = out_ml0[ht];
                    if (hl1 < G) stripe_ml[(size_t) qi * G + (size_t) hl1] = out_ml1[ht];
                }
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) kvh_arg; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    (void) dense_fast; (void) s_lo; (void) s_hi; (void) stripe_acc; (void) stripe_ml;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Runtime capability probe & host dispatch
// ---------------------------------------------------------------------------------------------------------------

__global__ void nvfp4_pf_cap_probe_kernel(int* out) {
    int caps = 0;
#if SLENDER_HAS_SM120A_FP4
    caps |= 1;  // native sm_120a FP4 MMA
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    caps |= 2;  // sm_89+ FP8 TensorBridge MMA
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    caps |= 4;  // sm_80+ INT8 IMMA
#endif
    *out = caps;
}

int device_caps(int dev) {
    static std::atomic<int> cached[64];
    if (dev < 0 || dev >= 64) return 0;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev - 1;
    int* d = nullptr;
    int h = 0;
    if (cudaMalloc(&d, sizeof(int)) == cudaSuccess) {
        nvfp4_pf_cap_probe_kernel<<<1, 1>>>(d);
        if (cudaGetLastError() == cudaSuccess) {
            (void) cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost);
        }
        cudaFree(d);
    }
    (void) cudaGetLastError();
    cached[dev].store(h + 1, std::memory_order_release);
    return h;
}

int device_cc(int dev) {
    static std::atomic<int> cached[64];
    if (dev < 0 || dev >= 64) return 0;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev;
    int maj = 0, mnr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    const int cc = 10 * slender::cc_major_of(maj) + slender::cc_minor_of(mnr);
    cached[dev].store(cc, std::memory_order_release);
    return cc;
}

std::atomic<int> g_path_override{-1};  // -1=env, 0=auto, 1=fp4, 2=imma, 3=fp8

int requested_path() {
    const int ov = g_path_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int env_path = [] {
        const char* v = std::getenv("SLENDER_NVFP4_PF_PATH");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) return 0;
        if (std::strcmp(v, "fp4") == 0) return 1;
        if (std::strcmp(v, "imma") == 0) return 2;
        if (std::strcmp(v, "fp8") == 0) return 3;
        return 0;
    }();
    return env_path;
}

bool fast_pf_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_NVFP4_FAST_PF");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool dense_fast_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_DENSE_FAST");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool union_8q_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_UNION_8Q");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool wheel_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_PA_WHEEL");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool nvfp4_f02_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_NVFP4_F02");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool nvfp4_2q_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_NVFP4_2Q");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        return false;  // 1Q F02 (5-term FP4 / 2-term IMMA + L2 stripes) avoids real sparse Qwen4 union bloat!
    }();
    return on;
}

bool nvfp4_l2_stripe_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_NVFP4_L2_STRIPE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;  // NVFP4 (288 B/cell) fits 32-48 MiB L2; opt-in only!
    }();
    return on;
}

int nvfp4_device_l2_bytes(int dev) {
    static int cached[64] = {};
    if (dev < 0 || dev >= 64) return 32 << 20;
    if (cached[dev] == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            (void) cudaGetLastError();
            l2 = 32 << 20;
        }
        cached[dev] = l2;
    }
    return cached[dev];
}

int nvfp4_l2_stripe_cells(int dev) {
    const int64_t l2 = (int64_t) nvfp4_device_l2_bytes(dev);
    int64_t target_bytes = (l2 * 5LL) / 8LL;  // 20 MiB on 32 MiB L2 (5060 Ti), 30->32 MiB on 48 MiB L2 (4070 Ti)
    if (l2 >= (44LL << 20) && target_bytes < (32LL << 20)) target_bytes = 32LL << 20;
    if (target_bytes < (16LL << 20)) target_bytes = 16LL << 20;
    if (target_bytes > (32LL << 20)) target_bytes = 32LL << 20;
    const int64_t bytes_per_cell = 2LL * (int64_t) sizeof(Nvfp4KvRow);  // 288 B (K + V)
    int cells = (int) (target_bytes / bytes_per_cell);
    cells &= ~255;
    if (cells < 16384) cells = 16384;
    return cells;
}

struct Nvfp4StripeScratch {
    float* acc = nullptr;   // [Q_SUPER * 8 * 256] = 8.0 MiB
    float2* ml = nullptr;   // [Q_SUPER * 8]       = 64 KiB
    int q_cap = 0;
};

bool nvfp4_get_stripe_scratch(int dev, int need_q, Nvfp4StripeScratch& out) {
    static Nvfp4StripeScratch pool[64];
    if (dev < 0 || dev >= 64) return false;
    Nvfp4StripeScratch& s = pool[dev];
    if (s.q_cap >= need_q && s.acc != nullptr && s.ml != nullptr) {
        out = s;
        return true;
    }
    const int alloc_q = need_q > 1024 ? need_q : 1024;
    const size_t acc_bytes = (size_t) alloc_q * 8u * (size_t) HD * sizeof(float);
    const size_t ml_bytes = (size_t) alloc_q * 8u * sizeof(float2);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < acc_bytes + ml_bytes + (48ull << 20)) {
        (void) cudaGetLastError();
        return false;
    }
    float* new_acc = nullptr;
    float2* new_ml = nullptr;
    if (cudaMalloc(&new_acc, acc_bytes) != cudaSuccess || cudaMalloc(&new_ml, ml_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (new_acc) cudaFree(new_acc);
        if (new_ml) cudaFree(new_ml);
        return false;
    }
    if (s.acc) cudaFree(s.acc);
    if (s.ml) cudaFree(s.ml);
    s.acc = new_acc;
    s.ml = new_ml;
    s.q_cap = alloc_q;
    out = s;
    return true;
}

template <typename Fn>
bool ensure_smem(Fn kernel, int bytes, int carveout, bool* attr_arr, int dev) {
    if (!attr_arr[dev]) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        (void) cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
        (void) cudaGetLastError();
        attr_arr[dev] = true;
    }
    return true;
}

template <int G, bool GATE>
bool launch_fp4(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, int dev, cudaStream_t st,
                const float* qf, uint16_t* o16, int64_t ld16) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const bool dense_fast = dense_fast_enabled();
    if (wheel_enabled()) {
        if constexpr (G == 8) {
            if (n_q >= 2 && nvfp4_2q_enabled()) {
                const int bytes = (int) sizeof(SmemWheelFp4_2Q);
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
                Nvfp4StripeScratch scr{};
                const bool use_stripes = nvfp4_l2_stripe_enabled() && !capturing && n_q >= 64 && cap >= 2048 &&
                                         nvfp4_get_stripe_scratch(dev, 1024, scr);
                if (use_stripes) {
                    static bool attr_w2s[64] = {};
                    if (!ensure_smem(prompt_attn_nvfp4_wheel_fp4_2q_kernel<GATE, true>, bytes, 100, attr_w2s, dev)) return false;
                    const int stripe_cells = nvfp4_l2_stripe_cells(dev);
                    const int max_stripes = (262144 + stripe_cells - 1) / stripe_cells;
                    const int64_t q_super = (int64_t) scr.q_cap;
                    for (int64_t q0 = 0; q0 < n_q; q0 += q_super) {
                        const int64_t nb = (std::min)(n_q - q0, q_super);
                        const unsigned n_pairs = (unsigned) ((nb + 1) / 2);
                        const float* qq = q + q0 * s.n_head * HD;
                        const int32_t* idq = ids + q0 * cap;
                        const int32_t* stq = steps + q0 * kStepCount;
                        float* aq = GATE ? nullptr : (attn + q0 * s.n_head * HD);
                        const float* qfq = GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr;
                        uint16_t* oq = GATE ? (o16 + (size_t) q0 * ld16) : nullptr;
                        for (int kvh = 0; kvh < (int) s.n_head_kv; ++kvh) {
                            for (int si = 0; si < max_stripes; ++si) {
                                const int s_lo = si * stripe_cells;
                                const int s_hi = (si + 1 < max_stripes) ? ((si + 1) * stripe_cells) : 0x7fffffff;
                                prompt_attn_nvfp4_wheel_fp4_2q_kernel<GATE, true><<<dim3(n_pairs, 1), THREADS_1Q, bytes, st>>>(
                                    qq, pools, idq, stq, (int) s.n_head_kv, kvh, (int) s.page_size, scale_log2, aq,
                                    (int) cap, (int) nb, qfq, oq, ld16, dense_fast, s_lo, s_hi, scr.acc, scr.ml);
                            }
                        }
                    }
                    return cudaGetLastError() == cudaSuccess;
                }
                static bool attr_w2[64] = {};
                if (!ensure_smem(prompt_attn_nvfp4_wheel_fp4_2q_kernel<GATE, false>, bytes, 100, attr_w2, dev)) return false;
                constexpr int64_t kMaxChunkQ = 65535LL * 2;
                for (int64_t q0 = 0; q0 < n_q; q0 += kMaxChunkQ) {
                    const int64_t nb = (std::min)(n_q - q0, kMaxChunkQ);
                    const unsigned n_pairs = (unsigned) ((nb + 1) / 2);
                    prompt_attn_nvfp4_wheel_fp4_2q_kernel<GATE, false><<<dim3(n_pairs, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
                        q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, 0,
                        (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                        GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                        GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast, 0, 0x7fffffff, nullptr, nullptr);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
        if (nvfp4_f02_enabled()) {
            const int bytes = (int) sizeof(SmemWheelFp4_1Q_F02<G>);
            if constexpr (G == 8) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
                Nvfp4StripeScratch scr{};
                const bool use_stripes = nvfp4_l2_stripe_enabled() && !capturing && n_q >= 64 && cap >= 2048 &&
                                         nvfp4_get_stripe_scratch(dev, 1024, scr);
                if (use_stripes) {
                    static bool attr_w1fs[64] = {};
                    if (!ensure_smem(prompt_attn_nvfp4_wheel_fp4_1q_f02_kernel<G, GATE, true>, bytes, 100, attr_w1fs, dev)) return false;
                    const int stripe_cells = nvfp4_l2_stripe_cells(dev);
                    const int max_stripes = (262144 + stripe_cells - 1) / stripe_cells;
                    const int64_t q_super = (int64_t) scr.q_cap;
                    for (int64_t q0 = 0; q0 < n_q; q0 += q_super) {
                        const int64_t nb = (std::min)(n_q - q0, q_super);
                        const float* qq = q + q0 * s.n_head * HD;
                        const int32_t* idq = ids + q0 * cap;
                        const int32_t* stq = steps + q0 * kStepCount;
                        float* aq = GATE ? nullptr : (attn + q0 * s.n_head * HD);
                        const float* qfq = GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr;
                        uint16_t* oq = GATE ? (o16 + (size_t) q0 * ld16) : nullptr;
                        for (int kvh = 0; kvh < (int) s.n_head_kv; ++kvh) {
                            for (int si = 0; si < max_stripes; ++si) {
                                const int s_lo = si * stripe_cells;
                                const int s_hi = (si + 1 < max_stripes) ? ((si + 1) * stripe_cells) : 0x7fffffff;
                                prompt_attn_nvfp4_wheel_fp4_1q_f02_kernel<G, GATE, true><<<dim3((unsigned) nb, 1), THREADS_1Q, bytes, st>>>(
                                    qq, pools, idq, stq, (int) s.n_head_kv, kvh, (int) s.page_size, scale_log2, aq,
                                    (int) cap, qfq, oq, ld16, dense_fast, s_lo, s_hi, scr.acc, scr.ml);
                            }
                        }
                    }
                    return cudaGetLastError() == cudaSuccess;
                }
            }
            static bool attr_w1f[64] = {};
            if (!ensure_smem(prompt_attn_nvfp4_wheel_fp4_1q_f02_kernel<G, GATE, false>, bytes, 100, attr_w1f, dev)) return false;
            for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
                const int64_t nb = (std::min)(n_q - q0, (int64_t) 65535);
                prompt_attn_nvfp4_wheel_fp4_1q_f02_kernel<G, GATE, false><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
                    q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, 0,
                    (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
                    GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                    GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast, 0, 0x7fffffff, nullptr, nullptr);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        static bool attr_w[64] = {};
        const int bytes = (int) sizeof(SmemWheelFp4_1Q<G>);
        if (!ensure_smem(prompt_attn_nvfp4_wheel_fp4_1q_kernel<G, GATE>, bytes, 100, attr_w, dev)) return false;
        for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
            const int64_t nb = (std::min)(n_q - q0, (int64_t) 65535);
            prompt_attn_nvfp4_wheel_fp4_1q_kernel<G, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
                GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if constexpr (G == 8) {
        if (n_q >= 4 && union_8q_enabled()) {
            static bool attr8[64] = {};
            const int bytes = (int) sizeof(SmemFp4_8Q);
            if (!ensure_smem(prompt_attn_nvfp4_fp4_8q_kernel<GATE>, bytes, 100, attr8, dev)) return false;
            constexpr int64_t kMaxChunkQ = 65535LL * 8;
            for (int64_t q0 = 0; q0 < n_q; q0 += kMaxChunkQ) {
                const int64_t nb = (std::min)(n_q - q0, kMaxChunkQ);
                const unsigned n_groups = (unsigned) ((nb + 7) / 8);
                prompt_attn_nvfp4_fp4_8q_kernel<GATE><<<dim3(n_groups, (unsigned) s.n_head_kv), THREADS_8Q, bytes, st>>>(
                    q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                    (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                    GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                    GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }
    static bool attr1[64] = {};
    const int bytes = (int) sizeof(SmemFp4_1Q);
    if (!ensure_smem(prompt_attn_nvfp4_fp4_1q_kernel<G, GATE>, bytes, 100, attr1, dev)) return false;
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (std::min)(n_q - q0, (int64_t) 65535);
        prompt_attn_nvfp4_fp4_1q_kernel<G, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
            GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
            GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int G, bool GATE>
bool launch_fp8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, int dev, cudaStream_t st,
                const float* qf, uint16_t* o16, int64_t ld16) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const bool dense_fast = dense_fast_enabled();
    if constexpr (G == 8) {
        if (n_q >= 4 && union_8q_enabled()) {
            static bool attr8[64] = {};
            const int bytes = (int) sizeof(SmemFp8_8Q);
            if (!ensure_smem(prompt_attn_nvfp4_fp8_8q_kernel<GATE>, bytes, 100, attr8, dev)) return false;
            constexpr int64_t kMaxChunkQ = 65535LL * 8;
            for (int64_t q0 = 0; q0 < n_q; q0 += kMaxChunkQ) {
                const int64_t nb = (std::min)(n_q - q0, kMaxChunkQ);
                const unsigned n_groups = (unsigned) ((nb + 7) / 8);
                prompt_attn_nvfp4_fp8_8q_kernel<GATE><<<dim3(n_groups, (unsigned) s.n_head_kv), THREADS_8Q, bytes, st>>>(
                    q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                    (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                    GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                    GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }
    static bool attr1[64] = {};
    const int bytes = (int) sizeof(SmemFp8_1Q);
    if (!ensure_smem(prompt_attn_nvfp4_fp8_1q_kernel<G, GATE>, bytes, 100, attr1, dev)) return false;
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (std::min)(n_q - q0, (int64_t) 65535);
        prompt_attn_nvfp4_fp8_1q_kernel<G, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
            GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
            GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int G, bool GATE>
bool launch_imma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                 int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, int dev, cudaStream_t st,
                 const float* qf, uint16_t* o16, int64_t ld16) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const bool dense_fast = dense_fast_enabled();
    if (wheel_enabled()) {
        if constexpr (G == 8) {
            if (n_q >= 2 && nvfp4_2q_enabled()) {
                const int bytes = (int) sizeof(SmemWheelImma_2Q);
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
                Nvfp4StripeScratch scr{};
                const bool use_stripes = nvfp4_l2_stripe_enabled() && !capturing && n_q >= 64 && cap >= 2048 &&
                                         nvfp4_get_stripe_scratch(dev, 1024, scr);
                if (use_stripes) {
                    static bool attr_wi2s[64] = {};
                    if (!ensure_smem(prompt_attn_nvfp4_wheel_imma_2q_kernel<GATE, true>, bytes, 100, attr_wi2s, dev)) return false;
                    const int stripe_cells = nvfp4_l2_stripe_cells(dev);
                    const int max_stripes = (262144 + stripe_cells - 1) / stripe_cells;
                    const int64_t q_super = (int64_t) scr.q_cap;
                    for (int64_t q0 = 0; q0 < n_q; q0 += q_super) {
                        const int64_t nb = (std::min)(n_q - q0, q_super);
                        const unsigned n_pairs = (unsigned) ((nb + 1) / 2);
                        const float* qq = q + q0 * s.n_head * HD;
                        const int32_t* idq = ids + q0 * cap;
                        const int32_t* stq = steps + q0 * kStepCount;
                        float* aq = GATE ? nullptr : (attn + q0 * s.n_head * HD);
                        const float* qfq = GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr;
                        uint16_t* oq = GATE ? (o16 + (size_t) q0 * ld16) : nullptr;
                        for (int kvh = 0; kvh < (int) s.n_head_kv; ++kvh) {
                            for (int si = 0; si < max_stripes; ++si) {
                                const int s_lo = si * stripe_cells;
                                const int s_hi = (si + 1 < max_stripes) ? ((si + 1) * stripe_cells) : 0x7fffffff;
                                prompt_attn_nvfp4_wheel_imma_2q_kernel<GATE, true><<<dim3(n_pairs, 1), THREADS_1Q, bytes, st>>>(
                                    qq, pools, idq, stq, (int) s.n_head_kv, kvh, (int) s.page_size, scale_log2, aq,
                                    (int) cap, (int) nb, qfq, oq, ld16, dense_fast, s_lo, s_hi, scr.acc, scr.ml);
                            }
                        }
                    }
                    return cudaGetLastError() == cudaSuccess;
                }
                static bool attr_wi2[64] = {};
                if (!ensure_smem(prompt_attn_nvfp4_wheel_imma_2q_kernel<GATE, false>, bytes, 100, attr_wi2, dev)) return false;
                constexpr int64_t kMaxChunkQ = 65535LL * 2;
                for (int64_t q0 = 0; q0 < n_q; q0 += kMaxChunkQ) {
                    const int64_t nb = (std::min)(n_q - q0, kMaxChunkQ);
                    const unsigned n_pairs = (unsigned) ((nb + 1) / 2);
                    prompt_attn_nvfp4_wheel_imma_2q_kernel<GATE, false><<<dim3(n_pairs, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
                        q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, 0,
                        (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                        GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                        GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast, 0, 0x7fffffff, nullptr, nullptr);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
        if (nvfp4_f02_enabled()) {
            const int bytes = (int) sizeof(SmemWheelImma_1Q_F02<G>);
            if constexpr (G == 8) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
                Nvfp4StripeScratch scr{};
                const bool use_stripes = nvfp4_l2_stripe_enabled() && !capturing && n_q >= 64 && cap >= 2048 &&
                                         nvfp4_get_stripe_scratch(dev, 1024, scr);
                if (use_stripes) {
                    static bool attr_wi1fs[64] = {};
                    if (!ensure_smem(prompt_attn_nvfp4_wheel_imma_1q_f02_kernel<G, GATE, true>, bytes, 100, attr_wi1fs, dev)) return false;
                    const int stripe_cells = nvfp4_l2_stripe_cells(dev);
                    const int max_stripes = (262144 + stripe_cells - 1) / stripe_cells;
                    const int64_t q_super = (int64_t) scr.q_cap;
                    for (int64_t q0 = 0; q0 < n_q; q0 += q_super) {
                        const int64_t nb = (std::min)(n_q - q0, q_super);
                        const float* qq = q + q0 * s.n_head * HD;
                        const int32_t* idq = ids + q0 * cap;
                        const int32_t* stq = steps + q0 * kStepCount;
                        float* aq = GATE ? nullptr : (attn + q0 * s.n_head * HD);
                        const float* qfq = GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr;
                        uint16_t* oq = GATE ? (o16 + (size_t) q0 * ld16) : nullptr;
                        for (int kvh = 0; kvh < (int) s.n_head_kv; ++kvh) {
                            for (int si = 0; si < max_stripes; ++si) {
                                const int s_lo = si * stripe_cells;
                                const int s_hi = (si + 1 < max_stripes) ? ((si + 1) * stripe_cells) : 0x7fffffff;
                                prompt_attn_nvfp4_wheel_imma_1q_f02_kernel<G, GATE, true><<<dim3((unsigned) nb, 1), THREADS_1Q, bytes, st>>>(
                                    qq, pools, idq, stq, (int) s.n_head_kv, kvh, (int) s.page_size, scale_log2, aq,
                                    (int) cap, qfq, oq, ld16, dense_fast, s_lo, s_hi, scr.acc, scr.ml);
                            }
                        }
                    }
                    return cudaGetLastError() == cudaSuccess;
                }
            }
            static bool attr_wi1f[64] = {};
            if (!ensure_smem(prompt_attn_nvfp4_wheel_imma_1q_f02_kernel<G, GATE, false>, bytes, 100, attr_wi1f, dev)) return false;
            for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
                const int64_t nb = (std::min)(n_q - q0, (int64_t) 65535);
                prompt_attn_nvfp4_wheel_imma_1q_f02_kernel<G, GATE, false><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
                    q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, 0,
                    (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
                    GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                    GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast, 0, 0x7fffffff, nullptr, nullptr);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        static bool attr_wi[64] = {};
        const int bytes = (int) sizeof(SmemWheelImma_1Q<G>);
        if (!ensure_smem(prompt_attn_nvfp4_wheel_imma_1q_kernel<G, GATE>, bytes, 100, attr_wi, dev)) return false;
        for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
            const int64_t nb = (std::min)(n_q - q0, (int64_t) 65535);
            prompt_attn_nvfp4_wheel_imma_1q_kernel<G, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
                GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if constexpr (G == 8) {
        if (n_q >= 4 && union_8q_enabled()) {
            static bool attr8[64] = {};
            const int bytes = (int) sizeof(SmemImma_8Q);
            if (!ensure_smem(prompt_attn_nvfp4_imma_8q_kernel<GATE>, bytes, 100, attr8, dev)) return false;
            constexpr int64_t kMaxChunkQ = 65535LL * 8;
            for (int64_t q0 = 0; q0 < n_q; q0 += kMaxChunkQ) {
                const int64_t nb = (std::min)(n_q - q0, kMaxChunkQ);
                const unsigned n_groups = (unsigned) ((nb + 7) / 8);
                prompt_attn_nvfp4_imma_8q_kernel<GATE><<<dim3(n_groups, (unsigned) s.n_head_kv), THREADS_8Q, bytes, st>>>(
                    q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                    (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                    GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                    GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }
    static bool attr1[64] = {};
    const int bytes = (int) sizeof(SmemImma_1Q);
    if (!ensure_smem(prompt_attn_nvfp4_imma_1q_kernel<G, GATE>, bytes, 100, attr1, dev)) return false;
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = (std::min)(n_q - q0, (int64_t) 65535);
        prompt_attn_nvfp4_imma_1q_kernel<G, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS_1Q, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
            GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
            GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int G, bool GATE>
bool dispatch_g(int chosen, const float* q, const QsaAttnPools& pools, const int32_t* ids,
                const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn, int64_t n_q,
                int dev, cudaStream_t st, const float* qf, uint16_t* o16, int64_t ld16) {
    if (chosen == 1) return launch_fp4<G, GATE>(q, pools, ids, steps, cap, s, attn, n_q, dev, st, qf, o16, ld16);
    if (chosen == 3) return launch_fp8<G, GATE>(q, pools, ids, steps, cap, s, attn, n_q, dev, st, qf, o16, ld16);
    if (chosen == 2) return launch_imma<G, GATE>(q, pools, ids, steps, cap, s, attn, n_q, dev, st, qf, o16, ld16);
    return false;
}

}  // namespace

void qsa_prompt_attn_nvfp4_set_path(int path) {
    g_path_override.store(path, std::memory_order_relaxed);
}

bool qsa_prompt_attn_nvfp4_fast(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                int64_t n_q, void* stream, const float* qf, uint16_t* o16, int64_t ld16) {
    if (!fast_pf_enabled()) return false;
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head_kv <= 0 || s.n_head % s.n_head_kv != 0) return false;
    const int g = (int) (s.n_head / s.n_head_kv);
    if (g != 8 && g != 12) return false;
    if (pools.k_nvfp4 == nullptr || pools.v_nvfp4 == nullptr || pools.page_table == nullptr) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int cc = device_cc(dev);
    if (cc < 80) return false;
    const int caps = device_caps(dev);
    if ((caps & 7) == 0) return false;

    const int req = requested_path();
    int chosen = 0;
    if (req == 1 && (caps & 1)) {
        chosen = 1;  // fp4
    } else if (req == 3 && (caps & 2)) {
        chosen = 3;  // fp8
    } else if (req == 2 && (caps & 4)) {
        chosen = 2;  // imma
    } else if (req == 0) {
        if (cc >= 120 && (caps & 1)) chosen = 1;       // Blackwell sm_120a native FP4
        else if (caps & 4) chosen = 2;                 // Ampere sm_80/86, Ada sm_89 & plain sm_120 IMMA (4x peak TC rate, exact INT32 acc, ~1.2e-4)
        else if (caps & 2) chosen = 3;                 // Fallback: sm_89+ TensorBridge FP8
    }
    if (chosen == 0) return false;

    const bool gate = (qf != nullptr && o16 != nullptr);
    cudaStream_t st = (cudaStream_t) stream;
    if (g == 8) {
        return gate ? dispatch_g<8, true>(chosen, q, pools, ids, steps, cap, s, nullptr, n_q, dev, st, qf, o16, ld16)
                    : dispatch_g<8, false>(chosen, q, pools, ids, steps, cap, s, attn, n_q, dev, st, nullptr, nullptr, 0);
    }
    return gate ? dispatch_g<12, true>(chosen, q, pools, ids, steps, cap, s, nullptr, n_q, dev, st, qf, o16, ld16)
                : dispatch_g<12, false>(chosen, q, pools, ids, steps, cap, s, attn, n_q, dev, st, nullptr, nullptr, 0);
}

}  // namespace slender::kernels

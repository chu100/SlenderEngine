#pragma once
// CUDA's FP8 names over HIP's (Inkling 2's NVFP4 scale quantizer, Gemma 4's FP8 KV cache).
// ROCm 6.3+ provides OCP E4M3 (__HIP_E4M3) in <hip/hip_fp8.h> for __HIPCC__ translation units;
// older ROCm (< 6.3) or plain host C++ TUs fall back to an exact software OCP E4M3 converter.
#include <hip/hip_version.h>

#if defined(__HIPCC__) && (HIP_VERSION_MAJOR > 6 || (HIP_VERSION_MAJOR == 6 && HIP_VERSION_MINOR >= 3))
#include <hip/hip_fp8.h>
typedef __hip_fp8_storage_t __nv_fp8_storage_t;
typedef __hip_fp8x2_storage_t __nv_fp8x2_storage_t;
#define __nv_cvt_fp8_to_halfraw __hip_cvt_fp8_to_halfraw
#define __nv_cvt_fp8x2_to_halfraw2 __hip_cvt_fp8x2_to_halfraw2
#define __nv_cvt_float_to_fp8 __hip_cvt_float_to_fp8
#define __NV_SATFINITE __HIP_SATFINITE
#define __NV_E4M3 __HIP_E4M3
#else
#include <cstdint>
#include <cstring>
#include <hip/hip_fp16.h>

typedef uint8_t __nv_fp8_storage_t;
typedef uint16_t __nv_fp8x2_storage_t;
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };

#if defined(__HIPCC__)
#define SLENDER_FP8_HD __host__ __device__ __forceinline__
#else
#define SLENDER_FP8_HD inline
#endif

namespace slender::hip_compat {

SLENDER_FP8_HD uint16_t ocp_e4m3_to_f16_bits(uint8_t x) {
    const uint16_t sign = static_cast<uint16_t>(x & 0x80u) << 8;
    const unsigned exp = (x >> 3) & 0xFu;
    const unsigned man = x & 0x7u;
    if (exp == 0xFu && man == 0x7u) return static_cast<uint16_t>(sign | 0x7E00u);
    if (exp == 0u) {
        if (man == 0u) return sign;
        unsigned e16, m16;
        if (man >= 4u) { e16 = 8u; m16 = (man & 3u) << 8; }
        else if (man >= 2u) { e16 = 7u; m16 = (man & 1u) << 9; }
        else { e16 = 6u; m16 = 0u; }
        return static_cast<uint16_t>(sign | (e16 << 10) | m16);
    }
    return static_cast<uint16_t>(sign | ((exp + 8u) << 10) | (man << 7));
}

SLENDER_FP8_HD uint8_t f32_to_ocp_e4m3_sat(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t ax = u & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (ax >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 0x3A800000u) return sign;
    if (ax < 0x3C800000u) {
        const unsigned e32 = ax >> 23;
        const unsigned rs = 20u + (121u - e32);
        const uint32_t sig = (1u << 23) | (ax & 0x7FFFFFu);
        uint32_t q = sig >> rs;
        const uint32_t rem = sig & ((1u << rs) - 1u);
        const uint32_t half = 1u << (rs - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    const uint32_t rebiased = ax - (120u << 23);
    uint32_t q = rebiased >> 20;
    const uint32_t rem = rebiased & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++q;
    if (q > 0x7Eu) q = 0x7Eu;
    return static_cast<uint8_t>(sign | q);
}

}  // namespace slender::hip_compat

SLENDER_FP8_HD __nv_fp8_storage_t __nv_cvt_float_to_fp8(
    float f, __nv_saturation_t, __nv_fp8_interpretation_t) {
    return ::slender::hip_compat::f32_to_ocp_e4m3_sat(f);
}

SLENDER_FP8_HD __half_raw __nv_cvt_fp8_to_halfraw(
    __nv_fp8_storage_t x, __nv_fp8_interpretation_t) {
    const uint16_t bits = ::slender::hip_compat::ocp_e4m3_to_f16_bits(x);
    __half_raw r{};
    std::memcpy(&r, &bits, sizeof(bits));
    return r;
}

SLENDER_FP8_HD __half2_raw __nv_cvt_fp8x2_to_halfraw2(
    __nv_fp8x2_storage_t x, __nv_fp8_interpretation_t) {
    const uint16_t lo = ::slender::hip_compat::ocp_e4m3_to_f16_bits(static_cast<uint8_t>(x & 0xFFu));
    const uint16_t hi = ::slender::hip_compat::ocp_e4m3_to_f16_bits(static_cast<uint8_t>(x >> 8));
    const uint16_t pair[2] = {lo, hi};
    __half2_raw r{};
    std::memcpy(&r, pair, sizeof(pair));
    return r;
}

#undef SLENDER_FP8_HD
#endif

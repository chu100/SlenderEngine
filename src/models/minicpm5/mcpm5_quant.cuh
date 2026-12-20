#pragma once
// src/models/minicpm5/mcpm5_quant.cuh - Portable (sm_75..sm_120) GGML multi-quant device helpers for MiniCPM5.
//
// Supports all 25 GGML quant types (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
// IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, MXFP4, NVFP4, Q2_0) using native dp4a
// (sm_61+) with zero sm_80+ mma.sync or nv_bfloat16 traps.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../../../third_party/ggml/ggml-common.h"

namespace slender::mcpm5gpu::qdev {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
#define MCPM5_DP4A(a, b, c) __dp4a((a), (b), (c))
#else
__device__ __forceinline__ int mcpm5_dp4a_sw(int a, int b, int c) {
    int s = c;
    s += static_cast<int>(static_cast<int8_t>(a & 0xFF)) * static_cast<int>(static_cast<int8_t>(b & 0xFF));
    s += static_cast<int>(static_cast<int8_t>((a >> 8) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 8) & 0xFF));
    s += static_cast<int>(static_cast<int8_t>((a >> 16) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 16) & 0xFF));
    s += static_cast<int>(static_cast<int8_t>((a >> 24) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 24) & 0xFF));
    return s;
}
#define MCPM5_DP4A(a, b, c) ::slender::mcpm5gpu::qdev::mcpm5_dp4a_sw((a), (b), (c))
#endif

__device__ __forceinline__ int get_int_b1(const void* x, int byte_off) {
    const uint8_t* p = static_cast<const uint8_t*>(x) + byte_off;
    return static_cast<int>(static_cast<uint32_t>(p[0]) |
                            (static_cast<uint32_t>(p[1]) << 8) |
                            (static_cast<uint32_t>(p[2]) << 16) |
                            (static_cast<uint32_t>(p[3]) << 24));
}

__device__ __forceinline__ int get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    return static_cast<int>(static_cast<uint32_t>(x16[2 * i32 + 0]) |
                            (static_cast<uint32_t>(x16[2 * i32 + 1]) << 16));
}

__device__ __forceinline__ int get_int_b4(const void* x, int i32) {
    return static_cast<const int*>(x)[i32];
}

__device__ __forceinline__ uint32_t unpack_ksigns(uint8_t v) {
    const uint32_t p = static_cast<uint32_t>(__popc(static_cast<unsigned>(v)) & 1);
    const uint32_t s = static_cast<uint32_t>(v) ^ (p << 7);
    return s * 0x01010101u;
}

__device__ __forceinline__ int2 get_int_from_table_16(int q4, const int8_t* table) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(table);
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((static_cast<uint32_t>(q4) & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t sh = 16u * i;
        const uint32_t lo = __byte_perm(table32[0], table32[1], static_cast<uint32_t>(q4) >> sh);
        const uint32_t hi = __byte_perm(table32[2], table32[3], static_cast<uint32_t>(q4) >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2(static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x6420u)),
                     static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x7531u)));
}

__device__ __forceinline__ float e8m0_to_f32_half(uint8_t x) {
    const uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ue4m3_to_f32_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    return (exp == 0u) ? (static_cast<float>(man) * 0.0009765625f)
                       : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ int q4_0_centred(int v) {
    const uint32_t b = static_cast<uint32_t>(v) ^ 0x08080808u;
    return static_cast<int>(b | ((b & 0x08080808u) * 0x1Eu));
}

__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

constexpr int kVdrQ4_0 = 2, kVdrQ4_1 = 2, kVdrQ5_0 = 2, kVdrQ5_1 = 2, kVdrQ8_0 = 2;
constexpr int kVdrQ2_K = 1, kVdrQ3_K = 1, kVdrQ4_K = 2, kVdrQ5_K = 2, kVdrQ6_K = 1;

__device__ __forceinline__ float vec_dot_q4_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q4_0* bq4 = static_cast<const block_q4_0*>(vbq) + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < kVdrQ4_0; ++i) {
        const int v = get_int_b2(bq4->qs, iqs + i);
        sumi = MCPM5_DP4A(q4_0_centred((v >> 0) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i), sumi);
        sumi = MCPM5_DP4A(q4_0_centred((v >> 4) & 0x0F0F0F0F), get_int_b4(bq8_1->qs, iqs + i + QI4_0), sumi);
    }
    return __half2float(bq4->d) * __low2float(bq8_1->ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_q4_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q4_1* bq4 = static_cast<const block_q4_1*>(vbq) + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < kVdrQ4_1; ++i) {
        const int v = get_int_b4(bq4->qs, iqs + i);
        const int u0 = get_int_b4(bq8_1->qs, iqs + i);
        const int u1 = get_int_b4(bq8_1->qs, iqs + i + QI4_1);
        sumi = MCPM5_DP4A((v >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = MCPM5_DP4A((v >> 4) & 0x0F0F0F0F, u1, sumi);
        sumu = MCPM5_DP4A(0x01010101, u1, MCPM5_DP4A(0x01010101, u0, sumu));
    }
    const float2 dm4 = __half22float2(bq4->dm);
    const float d8 = __low2float(bq8_1->ds);
    return static_cast<float>(sumi) * (dm4.x * d8) + static_cast<float>(sumu) * (dm4.y * d8);
}

__device__ __forceinline__ float vec_dot_q5_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q5_0* bq5 = static_cast<const block_q5_0*>(vbq) + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < kVdrQ5_0; ++i) {
        const int vl = get_int_b2(bq5->qs, iqs + i);
        const int vh = get_int_b2(bq5->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i);
        const int u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = MCPM5_DP4A(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = MCPM5_DP4A(vi1, u1, sumi);
        sumu = MCPM5_DP4A(0x01010101, u1, MCPM5_DP4A(0x01010101, u0, sumu));
    }
    return __half2float(bq5->d) * __low2float(bq8_1->ds) * static_cast<float>(sumi - 16 * sumu);
}

__device__ __forceinline__ float vec_dot_q5_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q5_1* bq5 = static_cast<const block_q5_1*>(vbq) + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < kVdrQ5_1; ++i) {
        const int vl = get_int_b4(bq5->qs, iqs + i);
        const int vh = get_int_b4(bq5->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i);
        const int u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = MCPM5_DP4A(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = MCPM5_DP4A(vi1, u1, sumi);
        sumu = MCPM5_DP4A(0x01010101, u1, MCPM5_DP4A(0x01010101, u0, sumu));
    }
    const float2 dm5 = __half22float2(bq5->dm);
    const float d8 = __low2float(bq8_1->ds);
    return fmaf(static_cast<float>(sumi), dm5.x * d8, static_cast<float>(sumu) * (dm5.y * d8));
}

__device__ __forceinline__ float vec_dot_q8_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q8_0* bq8_0 = static_cast<const block_q8_0*>(vbq) + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < kVdrQ8_0; ++i) {
        sumi = MCPM5_DP4A(get_int_b2(bq8_0->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    }
    return __half2float(bq8_0->d) * __low2float(bq8_1->ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q2_K* bq2_K = static_cast<const block_q2_K*>(vbq) + kbx;
    const int bq8_offset = QR2_K * (iqs / (QI2_K / 2));
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const int q8_i = iqs % QI8_1;
    const uint32_t v = static_cast<uint32_t>(get_int_b4(bq2_K->qs, iqs));
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int vi = static_cast<int>((v >> (2 * i)) & 0x03030303u);
        const uint8_t sb = bq2_K->scales[scale_offset + 2 * i];
        const int sc = sb & 0x0F;
        const int m = sb >> 4;
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        const int u = get_int_b4(bq8i->qs, q8_i);
        const float d8 = __low2float(bq8i->ds);
        sumf_d += d8 * static_cast<float>(MCPM5_DP4A(vi, u, 0) * sc);
        sumf_m += d8 * static_cast<float>(MCPM5_DP4A(0x01010101, u, 0) * m);
    }
    const float2 dm2f = __half22float2(bq2_K->dm);
    return dm2f.x * sumf_d - dm2f.y * sumf_m;
}

__device__ __forceinline__ float vec_dot_q3_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q3_K* bq3_K = static_cast<const block_q3_K*>(vbq) + kbx;
    const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const int q8_i = iqs % QI8_1;
    const uint32_t vl = static_cast<uint32_t>(get_int_b2(bq3_K->qs, iqs));
    const uint32_t vh = (~static_cast<uint32_t>(get_int_b2(bq3_K->hmask, iqs % (QI3_K / 2)))) >> bq8_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2 * i;
        const int sc_low = (bq3_K->scales[isc % 8] >> (4 * (isc / 8))) & 0xf;
        const int sc_high = ((bq3_K->scales[8 + (isc % 4)] >> (2 * (isc / 4))) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = static_cast<int>((vl >> (2 * i)) & 0x03030303u);
        const int vih = static_cast<int>(((vh >> i) << 2) & 0x04040404u);
        const int vi = __vsubss4(vil, vih);
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        const int u = get_int_b4(bq8i->qs, q8_i);
        const float d8 = __low2float(bq8i->ds);
        sumf += d8 * static_cast<float>(MCPM5_DP4A(vi, u, 0) * sc);
    }
    return __half2float(bq3_K->d) * sumf;
}

__device__ __forceinline__ float vec_dot_q4_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q4_K* bq4_K = static_cast<const block_q4_K*>(vbq) + kbx;
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int* q4 = reinterpret_cast<const int*>(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int v0 = q4[0], v1 = q4[4];
    uint16_t aux[2];
    k_scale_min(bq4_K->scales, bq8_offset, aux);
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        const float d8 = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        const int u0 = q8[0], u1 = q8[4];
        const int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = MCPM5_DP4A(v1i, u1, MCPM5_DP4A(v0i, u0, 0));
        const int dot2 = MCPM5_DP4A(0x01010101, u1, MCPM5_DP4A(0x01010101, u0, 0));
        sumf_d += d8 * static_cast<float>(dot1 * sc[i]);
        sumf_m += d8 * static_cast<float>(dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(bq4_K->dm);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q5_K* bq5_K = static_cast<const block_q5_K*>(vbq) + kbx;
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = reinterpret_cast<const int*>(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5_K->qh + 4 * ((iqs / 2) % 4));
    const int vl0 = ql[0], vl1 = ql[4];
    const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
    uint16_t aux[2];
    k_scale_min(bq5_K->scales, bq8_offset, aux);
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        const float d8 = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        const int u0 = q8[0], u1 = q8[4];
        const int v0i = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
        const int v1i = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
        const int dot1 = MCPM5_DP4A(v0i, u0, MCPM5_DP4A(v1i, u1, 0));
        const int dot2 = MCPM5_DP4A(0x01010101, u0, MCPM5_DP4A(0x01010101, u1, 0));
        sumf_d += d8 * static_cast<float>(dot1 * sc[i]);
        sumf_m += d8 * static_cast<float>(dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(bq5_K->dm);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q6_K* bq6_K = static_cast<const block_q6_K*>(vbq) + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2(bq6_K->ql, iqs);
    const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = bq6_K->scales + scale_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        const block_q8_1* bq8i = bq8_1 + bq8_offset + 2 * i;
        const int u = get_int_b4(bq8i->qs, iqs % QI8_1);
        sumf += __low2float(bq8i->ds) * static_cast<float>(MCPM5_DP4A(vi, u, 0) * sc);
    }
    return __half2float(bq6_K->d) * sumf;
}

__device__ __forceinline__ float vec_dot_q2_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int iqs) {
    const block_q2_0* bq2_0 = static_cast<const block_q2_0*>(vbq) + kbx;
    const float d2 = __half2float(bq2_0->d);
    const int16_t* qs = reinterpret_cast<const int16_t*>(bq2_0->qs) + iqs * 4;
    const block_q8_1* bq8_c = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = get_int_b4(bq8_c->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_c->qs, j * 2 + 1);
        const int qe = static_cast<int>(__byte_perm(0x020100FFu, 0x020100FFu, static_cast<uint32_t>(q) >> 0));
        const int qo = static_cast<int>(__byte_perm(0x020100FFu, 0x020100FFu, static_cast<uint32_t>(q) >> 2));
        const int qx = static_cast<int>(__byte_perm(static_cast<uint32_t>(qe), static_cast<uint32_t>(qo), 0x5140u));
        const int qy = static_cast<int>(__byte_perm(static_cast<uint32_t>(qe), static_cast<uint32_t>(qo), 0x7362u));
        sumi = MCPM5_DP4A(u, qx, sumi);
        sumi = MCPM5_DP4A(v, qy, sumi);
    }
    return d2 * __low2float(bq8_c->ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      int kbx, int iqs) {
    const block_iq2_xxs* bq2 = static_cast<const block_iq2_xxs*>(vbq) + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&q2);
    const uint32_t aux32 = static_cast<uint32_t>(get_int_b2(bq2->qs, iqs + 1));
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = reinterpret_cast<const uint2*>(iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(static_cast<uint8_t>(aux32 >> (7 * k0 / 2)));
        const int signs0 = static_cast<int>(__vcmpne4(signs & 0x08040201u, 0u));
        const int grid0 = static_cast<int>(__vsub4(grid_pos.x ^ static_cast<uint32_t>(signs0), static_cast<uint32_t>(signs0)));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = MCPM5_DP4A(grid0, u0, sumi);
        const int signs1 = static_cast<int>(__vcmpne4(signs & 0x80402010u, 0u));
        const int grid1 = static_cast<int>(__vsub4(grid_pos.y ^ static_cast<uint32_t>(signs1), static_cast<uint32_t>(signs1)));
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = MCPM5_DP4A(grid1, u1, sumi);
    }
    const int ls = static_cast<int>(aux32 >> 27) | 1;
    sumi = sumi * ls / 8;
    return __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     int kbx, int iqs) {
    const block_iq2_xs* bq2 = static_cast<const block_iq2_xs*>(vbq) + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = reinterpret_cast<const uint16_t*>(&q2_packed);
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = reinterpret_cast<const uint2*>(iq2xs_grid)[q2[l0 / 2] & 0x1FFu];
        const uint32_t signs = unpack_ksigns(static_cast<uint8_t>(q2[l0 / 2] >> 9));
        const int signs0 = static_cast<int>(__vcmpne4(signs & 0x08040201u, 0u));
        const int grid_l = static_cast<int>(__vsub4(grid_pos.x ^ static_cast<uint32_t>(signs0), static_cast<uint32_t>(signs0)));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = static_cast<int>(__vcmpne4(signs & 0x80402010u, 0u));
        const int grid_h = static_cast<int>(__vsub4(grid_pos.y ^ static_cast<uint32_t>(signs1), static_cast<uint32_t>(signs1)));
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = MCPM5_DP4A(grid_l, u0, sumi0);
            sumi0 = MCPM5_DP4A(grid_h, u1, sumi0);
        } else {
            sumi1 = MCPM5_DP4A(grid_l, u0, sumi1);
            sumi1 = MCPM5_DP4A(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
    const block_iq2_s* bq2 = static_cast<const block_iq2_s*>(vbq) + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t* grid_pos = reinterpret_cast<const uint32_t*>(iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const uint32_t s8 = signs_packed_8[l0 / 2];
        const uint32_t signs0 = __vcmpne4(((s8 & 0x03u) << 7) | ((s8 & 0x0Cu) << 21), 0u);
        const uint32_t signs1 = __vcmpne4(((s8 & 0x30u) << 3) | ((s8 & 0xC0u) << 17), 0u);
        const int grid_l = static_cast<int>(__vsub4(grid_pos[0] ^ signs0, signs0));
        const int grid_h = static_cast<int>(__vsub4(grid_pos[1] ^ signs1, signs1));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = MCPM5_DP4A(grid_l, u0, sumi0);
            sumi0 = MCPM5_DP4A(grid_h, u1, sumi0);
        } else {
            sumi1 = MCPM5_DP4A(grid_l, u0, sumi1);
            sumi1 = MCPM5_DP4A(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      int kbx, int iqs) {
    const block_iq3_xxs* bq3 = static_cast<const block_iq3_xxs*>(vbq) + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_packed);
    const uint32_t aux32 = static_cast<uint32_t>(get_int_b2(bq3->qs, QK_K / 16 + iqs / 2));
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = make_uint2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(static_cast<uint8_t>(aux32 >> (7 * l0 / 2)));
        const uint32_t signs0 = __vcmpne4(signs & 0x08040201u, 0u);
        const int grid_l = static_cast<int>(__vsub4(grid_pos.x ^ signs0, signs0));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const uint32_t signs1 = __vcmpne4(signs & 0x80402010u, 0u);
        const int grid_h = static_cast<int>(__vsub4(grid_pos.y ^ signs1, signs1));
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = MCPM5_DP4A(grid_l, u0, sumi);
        sumi = MCPM5_DP4A(grid_h, u1, sumi);
    }
    const int ls = static_cast<int>(aux32 >> 28);
    sumi = (ls * sumi + sumi / 2) / 2;
    return __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
    const block_iq3_s* bq3 = static_cast<const block_iq3_s*>(vbq) + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = reinterpret_cast<const uint8_t*>(&signs_packed_32);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = make_uint2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                          iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const uint32_t s8 = signs_packed_8[l0 / 2];
        const uint32_t signs0 = __vcmpne4(((s8 & 0x03u) << 7) | ((s8 & 0x0Cu) << 21), 0u);
        const uint32_t signs1 = __vcmpne4(((s8 & 0x30u) << 3) | ((s8 & 0xC0u) << 17), 0u);
        const int grid_l = static_cast<int>(__vsub4(grid_pos.x ^ signs0, signs0));
        const int grid_h = static_cast<int>(__vsub4(grid_pos.y ^ signs1, signs1));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = MCPM5_DP4A(grid_l, u0, sumi);
        sumi = MCPM5_DP4A(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_iq1_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
    const block_iq1_s* bq1 = static_cast<const block_iq1_s*>(vbq) + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
    const int qh = bq1->qh[iqs];
    int sumi = 0, sumy = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> (3 * (l0 / 2))) & 0x07) << 8)];
        const int grid0 = static_cast<int>((grid >> 0) & 0x0F0F0F0Fu);
        const int grid1 = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = MCPM5_DP4A(grid0, u0, sumi);
        sumi = MCPM5_DP4A(grid1, u1, sumi);
        sumy = MCPM5_DP4A(u0, 0x01010101, sumy);
        sumy = MCPM5_DP4A(u1, 0x01010101, sumy);
    }
    const float delta = (qh & 0x8000) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const int sc = 2 * ((qh >> 12) & 0x07) + 1;
    return __half2float(bq1->d) * __low2float(bq8_1[iqs].ds) *
           (fmaf(delta, static_cast<float>(sumy), static_cast<float>(sumi)) * static_cast<float>(sc));
}

__device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
    const block_iq1_m* bq1 = static_cast<const block_iq1_m*>(vbq) + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const uint32_t grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = static_cast<int>((grid >> 0) & 0x0F0F0F0Fu);
        const int grid1 = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = MCPM5_DP4A(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = MCPM5_DP4A(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - static_cast<float>(qhl & 0x08) * (2.0f * IQ1M_DELTA / 8.0f);
        int sumy = MCPM5_DP4A(u0, 0x01010101, 0);
        sumy = MCPM5_DP4A(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * static_cast<float>(sumy);
    }
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(bq1->scales);
    iq1m_scale_t scale;
    scale.u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                      ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((static_cast<float>(sumi[0]) + sumf[0]) * static_cast<float>(sc0) +
                (static_cast<float>(sumi[1]) + sumf[1]) * static_cast<float>(sc1));
}

__device__ __forceinline__ float vec_dot_iq4_nl_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     int kbx, int iqs) {
    const block_iq4_nl* bq4 = static_cast<const block_iq4_nl*>(vbq) + kbx;
    const int* q8 = reinterpret_cast<const int*>(bq8_1->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = MCPM5_DP4A(v.x, q8[l + 0], sumi);
        sumi = MCPM5_DP4A(v.y, q8[l + 4], sumi);
    }
    return __half2float(bq4->d) * __low2float(bq8_1->ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     int kbx, int iqs) {
    const block_iq4_xs* bq4 = static_cast<const block_iq4_xs*>(vbq) + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = MCPM5_DP4A(v.x, u0, sumi);
        sumi = MCPM5_DP4A(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    return __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_mxfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    int kbx, int /*iqs*/) {
    const uint8_t* blk = static_cast<const uint8_t*>(vbq) + static_cast<size_t>(kbx) * 17u;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q4 = get_int_b1(blk + 1, 4 * j);
        const int2 v = get_int_from_table_16(q4, kvalues_fp4);
        const int u0 = get_int_b4(bq8_1->qs, j + 0);
        const int u1 = get_int_b4(bq8_1->qs, j + 4);
        sumi = MCPM5_DP4A(v.x, u0, sumi);
        sumi = MCPM5_DP4A(v.y, u1, sumi);
    }
    return e8m0_to_f32_half(blk[0]) * __low2float(bq8_1->ds) * static_cast<float>(sumi);
}

__device__ __forceinline__ float vec_dot_nvfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
    const block_nvfp4* bq4 = static_cast<const block_nvfp4*>(vbq) + kbx;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
        const int2 v0 = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_fp4);
        const int2 v1 = get_int_from_table_16(get_int_b4(bq4->qs, iqs1), kvalues_fp4);
        const block_q8_1* bq8 = bq8_1 + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = MCPM5_DP4A(v0.x, get_int_b4(bq8->qs, i8 + 0), 0);
        sumi = MCPM5_DP4A(v0.y, get_int_b4(bq8->qs, i8 + 2), sumi);
        sumi = MCPM5_DP4A(v1.x, get_int_b4(bq8->qs, i8 + 1), sumi);
        sumi = MCPM5_DP4A(v1.y, get_int_b4(bq8->qs, i8 + 3), sumi);
        sum += ue4m3_to_f32_half(bq4->d[is]) * __low2float(bq8->ds) * static_cast<float>(sumi);
    }
    return sum;
}

__device__ __forceinline__ float vec_dot_f32_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                  int kbx, int /*iqs*/) {
    const float* w = static_cast<const float*>(vbq) + static_cast<size_t>(kbx) * 32u;
    const float d8 = __low2float(bq8_1->ds);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc = fmaf(w[i], static_cast<float>(bq8_1->qs[i]), acc);
    }
    return acc * d8;
}

__device__ __forceinline__ float vec_dot_f16_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                  int kbx, int /*iqs*/) {
    const __half* w = static_cast<const __half*>(vbq) + static_cast<size_t>(kbx) * 32u;
    const float d8 = __low2float(bq8_1->ds);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc = fmaf(__half2float(w[i]), static_cast<float>(bq8_1->qs[i]), acc);
    }
    return acc * d8;
}

__device__ __forceinline__ float vec_dot_bf16_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   int kbx, int /*iqs*/) {
    const uint16_t* w = static_cast<const uint16_t*>(vbq) + static_cast<size_t>(kbx) * 32u;
    const float d8 = __low2float(bq8_1->ds);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc = fmaf(bf16_u16_to_f32(w[i]), static_cast<float>(bq8_1->qs[i]), acc);
    }
    return acc * d8;
}

template <int TY>
struct Mcpm5Fmt;

template <> struct Mcpm5Fmt<0>  { static constexpr int qk = 32,  ipb = 1,                  step = 0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_f32_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<1>  { static constexpr int qk = 32,  ipb = 1,                  step = 0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_f16_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<30> { static constexpr int qk = 32,  ipb = 1,                  step = 0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_bf16_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<2>  { static constexpr int qk = 32,  ipb = QI4_0 / kVdrQ4_0,   step = kVdrQ4_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_0_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<3>  { static constexpr int qk = 32,  ipb = QI4_1 / kVdrQ4_1,   step = kVdrQ4_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_1_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<6>  { static constexpr int qk = 32,  ipb = QI5_0 / kVdrQ5_0,   step = kVdrQ5_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<7>  { static constexpr int qk = 32,  ipb = QI5_1 / kVdrQ5_1,   step = kVdrQ5_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_1_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<8>  { static constexpr int qk = 32,  ipb = QI8_0 / kVdrQ8_0,   step = kVdrQ8_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<10> { static constexpr int qk = 256, ipb = QI2_K / kVdrQ2_K,   step = kVdrQ2_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_K_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<11> { static constexpr int qk = 256, ipb = QI3_K / kVdrQ3_K,   step = kVdrQ3_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q3_K_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / kVdrQ4_K,   step = kVdrQ4_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / kVdrQ5_K,   step = kVdrQ5_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / kVdrQ6_K,   step = kVdrQ6_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<16> { static constexpr int qk = 256, ipb = 8,                  step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<17> { static constexpr int qk = 256, ipb = 8,                  step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<18> { static constexpr int qk = 256, ipb = 8,                  step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<19> { static constexpr int qk = 256, ipb = 8,                  step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<20> { static constexpr int qk = 32,  ipb = 2,                  step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<21> { static constexpr int qk = 256, ipb = 8,                  step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<22> { static constexpr int qk = 256, ipb = 8,                  step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<23> { static constexpr int qk = 256, ipb = 8,                  step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<29> { static constexpr int qk = 256, ipb = 8,                  step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<39> { static constexpr int qk = 32,  ipb = 1,                  step = 0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_mxfp4_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<40> { static constexpr int qk = 64,  ipb = 2,                  step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_nvfp4_q8_1(v, y, kbx, iqs); } };
template <> struct Mcpm5Fmt<42> { static constexpr int qk = 64,  ipb = 2,                  step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); } };

#define MCPM5_ALL_QUANT_TYPES(X) \
    X(0) X(1) X(2) X(3) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) \
    X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(30) X(39) X(40) X(42)

}  // namespace slender::mcpm5gpu::qdev

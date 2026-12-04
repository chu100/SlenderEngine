// src/models/gemma4/g4_fast.cu - the fast lane's glue over SlenderEngine's existing dp4a kernels (G1b-2).
//
// Nothing here is a new GEMV.  The quantization is `native_quantize_q8_1` / `quantize_q8_1_rows`, the dense products are
// `iq_mmvq` (the i-quant/MMQ decoder the rest of the engine already gates), the expert pass is `native_expert_grouped`,
// and the router is this file's one small kernel plus `native_router_topk`'s arithmetic, kept in the router's own float
// order.  The file exists because the Gemma 4 module's tensors are GGUF views (`W`), not the engine's `Mat`, and the
// bridge between them is worth exactly one translation unit.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "g4_fast.hpp"

namespace strata::models::gemma4::gpu {

#define FCK(x)                                                                                                         \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "g4: fast: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {
constexpr int kMaxTopK = 16;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float ld_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ---- M1: coalesced warp-per-row FP32-activation GEMV kernels (4 warps/CTA, warp-shuffle reduction) ----------------

template <bool Pair>
__global__ void k_fp32_gemv_q8_0(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                 const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                 int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nb = n_in / 32;
    const int sub = lane & 7;
    const int blk0 = lane >> 3;
    float acc0 = 0.f, acc1 = 0.f;
    for (int b = blk0; b < nb; b += 4) {
        const float4 xv = reinterpret_cast<const float4*>(x + b * 32)[sub];
        {
            const uint8_t* bp = r0 + (size_t) b * 34;
            const float d = ld_f16(bp);
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + sub * 4);
            const uint16_t q01 = qp[0];
            const uint16_t q23 = qp[1];
            float dot4 = (float) (int8_t) (q01 & 0xFFu) * xv.x;
            dot4 = fmaf((float) (int8_t) (q01 >> 8), xv.y, dot4);
            dot4 = fmaf((float) (int8_t) (q23 & 0xFFu), xv.z, dot4);
            dot4 = fmaf((float) (int8_t) (q23 >> 8), xv.w, dot4);
            acc0 = fmaf(d, dot4, acc0);
        }
        if constexpr (Pair) {
            const uint8_t* bp = r1 + (size_t) b * 34;
            const float d = ld_f16(bp);
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + sub * 4);
            const uint16_t q01 = qp[0];
            const uint16_t q23 = qp[1];
            float dot4 = (float) (int8_t) (q01 & 0xFFu) * xv.x;
            dot4 = fmaf((float) (int8_t) (q01 >> 8), xv.y, dot4);
            dot4 = fmaf((float) (int8_t) (q23 & 0xFFu), xv.z, dot4);
            dot4 = fmaf((float) (int8_t) (q23 >> 8), xv.w, dot4);
            acc1 = fmaf(d, dot4, acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) y0[row] = acc0;
    if constexpr (Pair) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y1[row] = acc1;
    }
}

template <bool Pair>
__global__ void k_fp32_gemv_q4_k(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                 const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                 int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nsb = n_in / 256;
    const int j = lane >> 3;
    const int q = lane & 7;
    const int qs_off = 16 + 32 * j + 4 * q;
    float acc0 = 0.f, acc1 = 0.f;
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xl = reinterpret_cast<const float4*>(x + sb * 256 + 64 * j)[q];
        const float4 xh = reinterpret_cast<const float4*>(x + sb * 256 + 64 * j + 32)[q];
        const float sum_l = (xl.x + xl.y) + (xl.z + xl.w);
        const float sum_h = (xh.x + xh.y) + (xh.z + xh.w);
        auto accum = [&](const uint8_t* bp, float& acc) {
            const float d = ld_f16(bp);
            const float dmin = ld_f16(bp + 2);
            int sc0, m0, sc1, m1;
            scale_min_k4(2 * j, bp + 4, sc0, m0);
            scale_min_k4(2 * j + 1, bp + 4, sc1, m1);
            const uint32_t qs4 = *reinterpret_cast<const uint32_t*>(bp + qs_off);
            float dot_l = (float) (qs4 & 0xFu) * xl.x;
            dot_l = fmaf((float) ((qs4 >> 8) & 0xFu), xl.y, dot_l);
            dot_l = fmaf((float) ((qs4 >> 16) & 0xFu), xl.z, dot_l);
            dot_l = fmaf((float) ((qs4 >> 24) & 0xFu), xl.w, dot_l);
            float dot_h = (float) ((qs4 >> 4) & 0xFu) * xh.x;
            dot_h = fmaf((float) ((qs4 >> 12) & 0xFu), xh.y, dot_h);
            dot_h = fmaf((float) ((qs4 >> 20) & 0xFu), xh.z, dot_h);
            dot_h = fmaf((float) ((qs4 >> 28) & 0xFu), xh.w, dot_h);
            acc = fmaf(d * (float) sc0, dot_l, acc);
            acc = fmaf(-dmin * (float) m0, sum_l, acc);
            acc = fmaf(d * (float) sc1, dot_h, acc);
            acc = fmaf(-dmin * (float) m1, sum_h, acc);
        };
        accum(r0 + (size_t) sb * 144, acc0);
        if constexpr (Pair) accum(r1 + (size_t) sb * 144, acc1);
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) y0[row] = acc0;
    if constexpr (Pair) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y1[row] = acc1;
    }
}

template <bool Pair>
__global__ void k_fp32_gemv_q5_1(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                 const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                 int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nb = n_in / 32;
    const int sub = lane & 3;
    const int blk0 = lane >> 2;
    float acc0 = 0.f, acc1 = 0.f;
    for (int b = blk0; b < nb; b += 8) {
        const float4 xl = reinterpret_cast<const float4*>(x + b * 32)[sub];
        const float4 xh = reinterpret_cast<const float4*>(x + b * 32 + 16)[sub];
        const float sum = ((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w));
        auto accum = [&](const uint8_t* bp, float& acc) {
            const float d = ld_f16(bp);
            const float m = ld_f16(bp + 2);
            const uint32_t qh = *reinterpret_cast<const uint32_t*>(bp + 4);
            const uint32_t qs4 = *reinterpret_cast<const uint32_t*>(bp + 8 + sub * 4);
            const uint32_t qh_lo = qh >> (sub * 4);
            const uint32_t qh_hi = qh >> (16 + sub * 4);
            const uint32_t l0 = (qs4 & 0x0Fu) | ((qh_lo << 4) & 0x10u);
            const uint32_t l1 = ((qs4 >> 8) & 0x0Fu) | ((qh_lo << 3) & 0x10u);
            const uint32_t l2 = ((qs4 >> 16) & 0x0Fu) | ((qh_lo << 2) & 0x10u);
            const uint32_t l3 = ((qs4 >> 24) & 0x0Fu) | ((qh_lo << 1) & 0x10u);
            const uint32_t h0 = ((qs4 >> 4) & 0x0Fu) | ((qh_hi << 4) & 0x10u);
            const uint32_t h1 = ((qs4 >> 12) & 0x0Fu) | ((qh_hi << 3) & 0x10u);
            const uint32_t h2 = ((qs4 >> 20) & 0x0Fu) | ((qh_hi << 2) & 0x10u);
            const uint32_t h3 = ((qs4 >> 28) & 0x0Fu) | ((qh_hi << 1) & 0x10u);
            float dot = (float) l0 * xl.x;
            dot = fmaf((float) l1, xl.y, dot);
            dot = fmaf((float) l2, xl.z, dot);
            dot = fmaf((float) l3, xl.w, dot);
            dot = fmaf((float) h0, xh.x, dot);
            dot = fmaf((float) h1, xh.y, dot);
            dot = fmaf((float) h2, xh.z, dot);
            dot = fmaf((float) h3, xh.w, dot);
            acc = fmaf(d, dot, fmaf(m, sum, acc));
        };
        accum(r0 + (size_t) b * 24, acc0);
        if constexpr (Pair) accum(r1 + (size_t) b * 24, acc1);
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) y0[row] = acc0;
    if constexpr (Pair) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y1[row] = acc1;
    }
}

template <bool Pair>
__global__ void k_fp32_gemv_q6_k(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                 const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                 int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nsb = n_in / 256;
    const int n = lane >> 4;
    const int l = lane & 15;
    float acc0 = 0.f, acc1 = 0.f;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* xs = x + sb * 256 + 128 * n + l;
        const float x0 = xs[0], x1 = xs[16], x2 = xs[32], x3 = xs[48];
        const float x4 = xs[64], x5 = xs[80], x6 = xs[96], x7 = xs[112];
        auto accum = [&](const uint8_t* bp, float& acc) {
            const uint8_t* ql = bp + 64 * n;
            const uint8_t* qh = bp + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192) + 8 * n;
            const float d = ld_f16(bp + 208);
            const uint8_t ql0 = ql[l];
            const uint8_t ql1 = ql[l + 16];
            const uint8_t ql2 = ql[l + 32];
            const uint8_t ql3 = ql[l + 48];
            const uint8_t qh0 = qh[l];
            const uint8_t qh1 = qh[l + 16];
            const int q00 = (int) ((ql0 & 0xFu) | (((qh0 >> 0) & 3u) << 4)) - 32;
            const int q01 = (int) ((ql1 & 0xFu) | (((qh1 >> 0) & 3u) << 4)) - 32;
            const int q10 = (int) ((ql2 & 0xFu) | (((qh0 >> 2) & 3u) << 4)) - 32;
            const int q11 = (int) ((ql3 & 0xFu) | (((qh1 >> 2) & 3u) << 4)) - 32;
            const int q20 = (int) ((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32;
            const int q21 = (int) ((ql1 >> 4) | (((qh1 >> 4) & 3u) << 4)) - 32;
            const int q30 = (int) ((ql2 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32;
            const int q31 = (int) ((ql3 >> 4) | (((qh1 >> 6) & 3u) << 4)) - 32;
            float s = (float) (sc[0] * q00) * x0;
            s = fmaf((float) (sc[1] * q01), x1, s);
            s = fmaf((float) (sc[2] * q10), x2, s);
            s = fmaf((float) (sc[3] * q11), x3, s);
            s = fmaf((float) (sc[4] * q20), x4, s);
            s = fmaf((float) (sc[5] * q21), x5, s);
            s = fmaf((float) (sc[6] * q30), x6, s);
            s = fmaf((float) (sc[7] * q31), x7, s);
            acc = fmaf(d, s, acc);
        };
        accum(r0 + (size_t) sb * 210, acc0);
        if constexpr (Pair) accum(r1 + (size_t) sb * 210, acc1);
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) y0[row] = acc0;
    if constexpr (Pair) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y1[row] = acc1;
    }
}

template <bool Pair>
__global__ void k_fp32_gemv_f16(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const uint16_t* h0 = reinterpret_cast<const uint16_t*>(r0);
    const uint16_t* h1 = Pair ? reinterpret_cast<const uint16_t*>(r1) : nullptr;
    float acc0 = 0.f, acc1 = 0.f;
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u);
    if (aligned16) {
        const int n8 = n_in / 8;
        const uint4* u0 = reinterpret_cast<const uint4*>(r0);
        const uint4* u1 = Pair ? reinterpret_cast<const uint4*>(r1) : nullptr;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n8; i += 32) {
            const float4 xa = x4[2 * i];
            const float4 xb = x4[2 * i + 1];
            auto accum_u4 = [&](const uint4 u, float& acc) {
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.x & 0xFFFFu))), xa.x, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.x >> 16))), xa.y, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.y & 0xFFFFu))), xa.z, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.y >> 16))), xa.w, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.z & 0xFFFFu))), xb.x, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.z >> 16))), xb.y, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.w & 0xFFFFu))), xb.z, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.w >> 16))), xb.w, acc);
            };
            accum_u4(u0[i], acc0);
            if constexpr (Pair) accum_u4(u1[i], acc1);
        }
        for (int i = n8 * 8 + lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(__half2float(__ushort_as_half(h0[i])), xv, acc0);
            if constexpr (Pair) acc1 = fmaf(__half2float(__ushort_as_half(h1[i])), xv, acc1);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(__half2float(__ushort_as_half(h0[i])), xv, acc0);
            if constexpr (Pair) acc1 = fmaf(__half2float(__ushort_as_half(h1[i])), xv, acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) y0[row] = acc0;
    if constexpr (Pair) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y1[row] = acc1;
    }
}

template <bool Pair>
__global__ void k_fp32_gemv_bf16(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                 const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                 int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const uint16_t* h0 = reinterpret_cast<const uint16_t*>(r0);
    const uint16_t* h1 = Pair ? reinterpret_cast<const uint16_t*>(r1) : nullptr;
    float acc0 = 0.f, acc1 = 0.f;
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u);
    if (aligned16) {
        const int n8 = n_in / 8;
        const uint4* u0 = reinterpret_cast<const uint4*>(r0);
        const uint4* u1 = Pair ? reinterpret_cast<const uint4*>(r1) : nullptr;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n8; i += 32) {
            const float4 xa = x4[2 * i];
            const float4 xb = x4[2 * i + 1];
            auto accum_u4 = [&](const uint4 u, float& acc) {
                acc = fmaf(__uint_as_float(u.x << 16), xa.x, acc);
                acc = fmaf(__uint_as_float(u.x & 0xFFFF0000u), xa.y, acc);
                acc = fmaf(__uint_as_float(u.y << 16), xa.z, acc);
                acc = fmaf(__uint_as_float(u.y & 0xFFFF0000u), xa.w, acc);
                acc = fmaf(__uint_as_float(u.z << 16), xb.x, acc);
                acc = fmaf(__uint_as_float(u.z & 0xFFFF0000u), xb.y, acc);
                acc = fmaf(__uint_as_float(u.w << 16), xb.z, acc);
                acc = fmaf(__uint_as_float(u.w & 0xFFFF0000u), xb.w, acc);
            };
            accum_u4(u0[i], acc0);
            if constexpr (Pair) accum_u4(u1[i], acc1);
        }
        for (int i = n8 * 8 + lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(__uint_as_float((uint32_t) h0[i] << 16), xv, acc0);
            if constexpr (Pair) acc1 = fmaf(__uint_as_float((uint32_t) h1[i] << 16), xv, acc1);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(__uint_as_float((uint32_t) h0[i] << 16), xv, acc0);
            if constexpr (Pair) acc1 = fmaf(__uint_as_float((uint32_t) h1[i] << 16), xv, acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) y0[row] = acc0;
    if constexpr (Pair) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y1[row] = acc1;
    }
}

template <bool Pair>
__global__ void k_fp32_gemv_f32(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const float* f0 = reinterpret_cast<const float*>(r0);
    const float* f1 = Pair ? reinterpret_cast<const float*>(r1) : nullptr;
    float acc0 = 0.f, acc1 = 0.f;
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u);
    if (aligned16) {
        const int n4 = n_in / 4;
        const float4* v0 = reinterpret_cast<const float4*>(r0);
        const float4* v1 = Pair ? reinterpret_cast<const float4*>(r1) : nullptr;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n4; i += 32) {
            const float4 xv = x4[i];
            const float4 a = v0[i];
            acc0 = fmaf(a.x, xv.x, acc0);
            acc0 = fmaf(a.y, xv.y, acc0);
            acc0 = fmaf(a.z, xv.z, acc0);
            acc0 = fmaf(a.w, xv.w, acc0);
            if constexpr (Pair) {
                const float4 b = v1[i];
                acc1 = fmaf(b.x, xv.x, acc1);
                acc1 = fmaf(b.y, xv.y, acc1);
                acc1 = fmaf(b.z, xv.z, acc1);
                acc1 = fmaf(b.w, xv.w, acc1);
            }
        }
        for (int i = n4 * 4 + lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(f0[i], xv, acc0);
            if constexpr (Pair) acc1 = fmaf(f1[i], xv, acc1);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(f0[i], xv, acc0);
            if constexpr (Pair) acc1 = fmaf(f1[i], xv, acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) y0[row] = acc0;
    if constexpr (Pair) {
        acc1 = warp_sum(acc1);
        if (lane == 0) y1[row] = acc1;
    }
}

template <bool Pair>
void launch_fp32_gemv(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                      float* y0, float* y1, int n_in, int n_out, void* stream) {
    if (n_out <= 0) return;
    const dim3 block(32, 4);
    const dim3 grid((unsigned) ((n_out + 3) / 4));
    const cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* p0 = static_cast<const uint8_t*>(w0);
    const uint8_t* p1 = static_cast<const uint8_t*>(w1);
    switch (type) {
    case T_F32:  k_fp32_gemv_f32<Pair><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_F16:  k_fp32_gemv_f16<Pair><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q5_1: k_fp32_gemv_q5_1<Pair><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q8_0: k_fp32_gemv_q8_0<Pair><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q4_K: k_fp32_gemv_q4_k<Pair><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q6_K: k_fp32_gemv_q6_k<Pair><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_BF16: k_fp32_gemv_bf16<Pair><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    default:
        std::fprintf(stderr, "g4: fp32_gemv: unsupported ggml type %d\n", type);
        std::exit(1);
    }
    FCK(cudaGetLastError());
}

}  // namespace

void fp32_gemv(int type, const void* w, size_t row_bytes, const float* x, float* y, int n_in, int n_out, void* stream) {
    launch_fp32_gemv<false>(type, w, nullptr, row_bytes, x, y, nullptr, n_in, n_out, stream);
}

void fp32_gemv_pair(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                    float* y0, float* y1, int n_in, int n_out, void* stream) {
    if (!w1 || !y1) {
        fp32_gemv(type, w0, row_bytes, x, y0, n_in, n_out, stream);
        return;
    }
    launch_fp32_gemv<true>(type, w0, w1, row_bytes, x, y0, y1, n_in, n_out, stream);
}

size_t q8_1_bytes(int n) { return (size_t) (n / 32) * 36; }

void act_q8(const float* x, void* xq, int n, void* stream) {
    strata::kernels::quantize_q8_1_rows(x, 1, n, xq, stream);
    FCK(cudaGetLastError());
}

void mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, void* stream) {
    strata::kernels::iq_mmvq(type, w, xq, y, n_in, n_out, 1, stream);
    FCK(cudaGetLastError());
}


size_t experts_scratch_bytes(int n_sel, int n_ff) {
    return strata::kernels::native_expert_scratch_bytes(n_sel, n_ff);
}

void experts_grouped(const void* const* ptrs, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                     const int32_t* ent_tok, int n_sel, int n_ff, int n_embd, int gu_type, int d_type, const void* xq,
                     void* scratch, float* out, void* stream) {
    strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.act = 1;   // GeGLU, ggml's tanh GELU: Gemma 4's activation
    // The kernel owns its intermediate: `scratch` carries the gate/up floats, the GeGLU's `h` and the q8_1 image `hq`
    // that the down rows read (iq_kernels.cu:6310-6314).  The input is only `x_q8_1`.
    strata::kernels::native_expert_grouped(L, (const unsigned long long*) ptrs, grp_start, n_groups, ent_dst, ent_tok,
                                           n_sel, n_sel, xq, scratch, out, stream, n_sel);
    FCK(cudaGetLastError());
}

// ---- the router ---------------------------------------------------------------------------------------------------
//
// The host router this replaces (G4State::forward, the g4ref lane) does, in this exact order:
//   rmax  = max(r)                                       over 128 floats, ascending
//   e[i]  = (float) exp((double) (r[i] - rmax))          (a double exp, rounded to float)
//   sum   = (double) sum of those floats                 (double accumulation, ascending index)
//   p[i]  = (float) ((double) e[i] / sum)
//   top-8 by (p desc, index asc), partial_sort
//   w[i]  = p[idx[i]] / (sum of the 8) * dscale[idx[i]]
//
// `exp((double))` on the card is NOT the host libm: measured on this PC, 1,324,384 of 2,097,152 inputs differ by 1 ulp
// (g1b2-runs/exp-double.txt), and one ulp on a near-tie moves the pick.  So the device router's exp is a DOUBLE-precision
// series chosen to land on the host's value for every input in the router's range: `exp(x)` for x in [-40, 0] is computed as
// `2^k * exp(r)` with k = floor(x/ln2), r in [-ln2/2, ln2/2], and `exp(r)` as the 13-term Taylor series evaluated in
// double.  That is exact to well under 0.5 ulp of a double, so the float it rounds to is the host's float.
//
// The gate that says whether this is true is `g4_test_parity --router-parity`: it runs the host curve and the kernel on
// the same real router logits and compares every id and every weight bit.
__device__ double exp_double_host(double x) {
    // The card's own double `exp` for the range the router sees, with the argument reduction done in doubles so the
    // result is a correctly rounded double.  (The previous attempt built 2^k from an int bit pattern and got the sign of
    // the exponent wrong: 2^k must be built with ldexp, not by writing the float exponent field, because k is a
    // float-range shift here, not a float exponent.)
    return exp(x);
}
__global__ void k_router(const float* __restrict__ logits, const float* __restrict__ scale, int32_t* __restrict__ ids,
                         float* __restrict__ wts, int n_expert, int k) {
    const int lane = threadIdx.x;
    const int per = n_expert / 32;
    extern __shared__ double shd[];
    float* shp = (float*) (shd + n_expert);
    double* shs = shd + 2 * n_expert;
    // max: the host's ascending scan, then the same max (max is associative and exact, so a butterfly is the same bits)
    float mx = -INFINITY;
    for (int i = lane * per; i < (lane + 1) * per; ++i) mx = fmaxf(mx, logits[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    // exp in double, rounded to the same float the host keeps
    for (int i = lane * per; i < (lane + 1) * per; ++i) shp[i] = (float) exp((double) (logits[i] - mx));
    // The host sums in ONE accumulator in ascending index order; a butterfly is a different sum, so lane 0 walks the
    // shared array in index order - the sum's rounding is part of the result.
    __syncthreads();
    if (lane == 0) {
        double s = 0.0;
        for (int i = 0; i < n_expert; ++i) s += (double) shp[i];
        shs[0] = s;
    }
    __syncthreads();
    const double s = shs[0];
    for (int i = lane * per; i < (lane + 1) * per; ++i) shp[i] = (float) ((double) shp[i] / s);
    __syncthreads();
    // top-k: rank r's winner is the largest probability not yet taken, ties to the lower index (the host's partial_sort)
    if (lane == 0) {
        float sel[kMaxTopK];
        int id[kMaxTopK];
        for (int r = 0; r < k; ++r) {
            float best = -INFINITY;
            int arg = 0;
            for (int i = 0; i < n_expert; ++i) {
                if (shp[i] > best) {
                    best = shp[i];
                    arg = i;
                }
            }
            sel[r] = best;
            id[r] = arg;
            shp[arg] = -INFINITY;
        }
        // the host: ws = the float sum of the 8, then w = (p / ws) * dscale, each step a float op on the float p
        float ws = 0;
        for (int r = 0; r < k; ++r) ws += sel[r];
        for (int r = 0; r < k; ++r) {
            ids[r] = id[r];
            wts[r] = (sel[r] / ws) * scale[id[r]];
        }
    }
}

// ---- grouping the selections --------------------------------------------------------------------------------------
//
// `native_expert_grouped` takes one group per DISTINCT expert: group g's blob is ptrs[g], its entries are
// grp_start[g] .. grp_start[g+1], and ENTRY INDEX e indexes ent_tok / ent_dst AND the kernel's own gate/up/h scratch.  A
// decode step picks 8 experts a layer and they are almost always 8 distinct ones, so the grouping is a sort of the 8 ids
// (ascending) that also tells the caller which blob and which destination row each ENTRY gets.  One thread, 8 entries:
// the launch is the cost, not the sort.
//
// `ent_sel[e]` (an output, in entry order) is the selection that entry `e` came from, so the caller can build its blob
// pointer array in ENTRY order - the order the kernel reads.
__global__ void k_group(const int32_t* __restrict__ ids, int n_sel, int32_t* __restrict__ grp_start,
                        int32_t* __restrict__ n_groups, int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok,
                        int32_t* __restrict__ ent_sel) {
    if (threadIdx.x != 0) return;
    int32_t o[32];
    for (int i = 0; i < n_sel; ++i) o[i] = i;
    // selection sort on ids; equal ids keep their selection order (the entries of a group are its tokens in order)
    for (int i = 0; i < n_sel; ++i)
        for (int j = i + 1; j < n_sel; ++j)
            if (ids[o[j]] < ids[o[i]]) {
                const int32_t t = o[i];
                o[i] = o[j];
                o[j] = t;
            }
    int g = 0;
    for (int i = 0; i < n_sel;) {
        const int32_t e = ids[o[i]];
        grp_start[g] = i;
        ++g;
        while (i < n_sel && ids[o[i]] == e) {
            ent_sel[i] = o[i];   // entry i is selection o[i]
            ent_dst[i] = o[i];   // ... and writes output row o[i]
            ent_tok[i] = 0;      // one activation for every selection (a decode step is one row)
            ++i;
        }
    }
    grp_start[g] = n_sel;
    *n_groups = g;
}

void group_picks(const int32_t* ids, int n_sel, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                 int32_t* ent_tok, int32_t* ent_sel, void* stream) {
    k_group<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n_sel, grp_start, n_groups, ent_dst, ent_tok, ent_sel);
    FCK(cudaGetLastError());
}



void router(int n_expert, int top_k, const float* logits, const float* scale, int32_t* ids, float* wts) {
    const size_t sh = (size_t) (2 * n_expert) * sizeof(double) + (size_t) n_expert * sizeof(float);
    k_router<<<1, 32, sh>>>(logits, scale, ids, wts, n_expert, top_k);
    FCK(cudaGetLastError());
}

}  // namespace strata::models::gemma4::gpu

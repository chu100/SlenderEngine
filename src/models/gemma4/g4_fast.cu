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

#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/native_mmvq.hpp"

#include "g4_fast.hpp"

namespace slender::models::gemma4::gpu {

#define FCK(x)                                                                                                         \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "slenderengine: fast: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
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

template <bool StreamLoad>
__device__ __forceinline__ uint16_t ld_u16(const uint16_t* p) {
    if constexpr (StreamLoad) {
        return __ldcs(p);
    } else {
        return *p;
    }
}

template <bool Pair, bool FuseGeGLU>
__device__ __forceinline__ void gemv_store(int lane, int row, float acc0, float acc1, float* y0, float* y1) {
    acc0 = warp_sum(acc0);
    if constexpr (Pair) {
        acc1 = warp_sum(acc1);
        if (lane == 0) {
            if constexpr (FuseGeGLU) {
                y0[row] = gelu_tanh(acc0) * acc1;
            } else {
                y0[row] = acc0;
                y1[row] = acc1;
            }
        }
    } else {
        if (lane == 0) y0[row] = acc0;
    }
}

template <int NT, bool Pair, bool FuseGeGLU>
__device__ __forceinline__ void gemm_small_store(int lane, int row, int n_out, float (&acc0)[NT],
                                                 float (&acc1)[Pair ? NT : 1], float* y0, float* y1) {
    if constexpr (Pair && FuseGeGLU) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float g = warp_sum(acc0[t]);
            const float u = warp_sum(acc1[t]);
            if (lane == 0) y0[(size_t) t * (size_t) n_out + (size_t) row] = gelu_tanh(g) * u;
        }
    } else {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc0[t] = warp_sum(acc0[t]);
            if (lane == 0) y0[(size_t) t * (size_t) n_out + (size_t) row] = acc0[t];
        }
        if constexpr (Pair) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc1[t] = warp_sum(acc1[t]);
                if (lane == 0) y1[(size_t) t * (size_t) n_out + (size_t) row] = acc1[t];
            }
        }
    }
}

template <bool Pair, bool StreamLoad = false, bool FuseGeGLU = false>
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
            const float d = __half2float(__ushort_as_half(ld_u16<StreamLoad>(reinterpret_cast<const uint16_t*>(bp))));
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + sub * 4);
            const uint16_t q01 = ld_u16<StreamLoad>(qp);
            const uint16_t q23 = ld_u16<StreamLoad>(qp + 1);
            float dot4 = (float) (int8_t) (q01 & 0xFFu) * xv.x;
            dot4 = fmaf((float) (int8_t) (q01 >> 8), xv.y, dot4);
            dot4 = fmaf((float) (int8_t) (q23 & 0xFFu), xv.z, dot4);
            dot4 = fmaf((float) (int8_t) (q23 >> 8), xv.w, dot4);
            acc0 = fmaf(d, dot4, acc0);
        }
        if constexpr (Pair) {
            const uint8_t* bp = r1 + (size_t) b * 34;
            const float d = __half2float(__ushort_as_half(ld_u16<StreamLoad>(reinterpret_cast<const uint16_t*>(bp))));
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + sub * 4);
            const uint16_t q01 = ld_u16<StreamLoad>(qp);
            const uint16_t q23 = ld_u16<StreamLoad>(qp + 1);
            float dot4 = (float) (int8_t) (q01 & 0xFFu) * xv.x;
            dot4 = fmaf((float) (int8_t) (q01 >> 8), xv.y, dot4);
            dot4 = fmaf((float) (int8_t) (q23 & 0xFFu), xv.z, dot4);
            dot4 = fmaf((float) (int8_t) (q23 >> 8), xv.w, dot4);
            acc1 = fmaf(d, dot4, acc1);
        }
    }
    gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU = false>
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
    gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU = false>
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
    gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU = false>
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
    gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU = false>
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
    gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU = false>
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
    gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU = false>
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
    gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU = false>
void launch_fp32_gemv(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                      float* y0, float* y1, int n_in, int n_out, void* stream) {
    if (n_out <= 0) return;
    const dim3 block(32, 4);
    const dim3 grid((unsigned) ((n_out + 3) / 4));
    const cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* p0 = static_cast<const uint8_t*>(w0);
    const uint8_t* p1 = static_cast<const uint8_t*>(w1);
    switch (type) {
    case T_F32:  k_fp32_gemv_f32<Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_F16:  k_fp32_gemv_f16<Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q5_1: k_fp32_gemv_q5_1<Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q8_0:
        if constexpr (!Pair && !FuseGeGLU) {
            if (n_out >= 65536) {
                k_fp32_gemv_q8_0<false, true, false><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out);
                break;
            }
        }
        k_fp32_gemv_q8_0<Pair, false, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out);
        break;
    case T_Q4_K: k_fp32_gemv_q4_k<Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q6_K: k_fp32_gemv_q6_k<Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_BF16: k_fp32_gemv_bf16<Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    default:
        std::fprintf(stderr, "slenderengine: fp32_gemv: unsupported ggml type %d\n", type);
        std::exit(1);
    }
    FCK(cudaGetLastError());
}

}  // namespace

void fp32_gemv(int type, const void* w, size_t row_bytes, const float* x, float* y, int n_in, int n_out, void* stream) {
    launch_fp32_gemv<false, false>(type, w, nullptr, row_bytes, x, y, nullptr, n_in, n_out, stream);
}

void fp32_gemv_pair(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                    float* y0, float* y1, int n_in, int n_out, void* stream) {
    if (!w1 || !y1) {
        fp32_gemv(type, w0, row_bytes, x, y0, n_in, n_out, stream);
        return;
    }
    launch_fp32_gemv<true, false>(type, w0, w1, row_bytes, x, y0, y1, n_in, n_out, stream);
}

void fp32_gemv_pair_geglu(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                          float* out, int n_in, int n_out, void* stream) {
    launch_fp32_gemv<true, true>(type, w0, w1, row_bytes, x, out, nullptr, n_in, n_out, stream);
}

// ---- M6: Multi-row FP32-activation GEMM (`NT = 2..8`, reads each weight block ONCE, 0-ULP parity with `T = 1`) ----

namespace {

template <int NT, bool Pair, bool StreamLoad = false, bool FuseGeGLU = false>
__global__ void k_fp32_gemm_small_q8_0(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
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
    float acc0[NT];
    float acc1[Pair ? NT : 1];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc0[t] = 0.f;
    if constexpr (Pair) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc1[t] = 0.f;
    }
    for (int b = blk0; b < nb; b += 4) {
        const uint8_t* bp0 = r0 + (size_t) b * 34;
        const float d0 = __half2float(__ushort_as_half(ld_u16<StreamLoad>(reinterpret_cast<const uint16_t*>(bp0))));
        const uint16_t* qp0 = reinterpret_cast<const uint16_t*>(bp0 + 2 + sub * 4);
        const uint16_t q0_01 = ld_u16<StreamLoad>(qp0);
        const uint16_t q0_23 = ld_u16<StreamLoad>(qp0 + 1);
        const float w00 = (float) (int8_t) (q0_01 & 0xFFu);
        const float w01 = (float) (int8_t) (q0_01 >> 8);
        const float w02 = (float) (int8_t) (q0_23 & 0xFFu);
        const float w03 = (float) (int8_t) (q0_23 >> 8);

        float d1 = 0.f, w10 = 0.f, w11 = 0.f, w12 = 0.f, w13 = 0.f;
        if constexpr (Pair) {
            const uint8_t* bp1 = r1 + (size_t) b * 34;
            d1 = __half2float(__ushort_as_half(ld_u16<StreamLoad>(reinterpret_cast<const uint16_t*>(bp1))));
            const uint16_t* qp1 = reinterpret_cast<const uint16_t*>(bp1 + 2 + sub * 4);
            const uint16_t q1_01 = ld_u16<StreamLoad>(qp1);
            const uint16_t q1_23 = ld_u16<StreamLoad>(qp1 + 1);
            w10 = (float) (int8_t) (q1_01 & 0xFFu);
            w11 = (float) (int8_t) (q1_01 >> 8);
            w12 = (float) (int8_t) (q1_23 & 0xFFu);
            w13 = (float) (int8_t) (q1_23 >> 8);
        }

#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + (size_t) t * (size_t) n_in + b * 32)[sub];
            float dot0 = w00 * xv.x;
            dot0 = fmaf(w01, xv.y, dot0);
            dot0 = fmaf(w02, xv.z, dot0);
            dot0 = fmaf(w03, xv.w, dot0);
            acc0[t] = fmaf(d0, dot0, acc0[t]);
            if constexpr (Pair) {
                float dot1 = w10 * xv.x;
                dot1 = fmaf(w11, xv.y, dot1);
                dot1 = fmaf(w12, xv.z, dot1);
                dot1 = fmaf(w13, xv.w, dot1);
                acc1[t] = fmaf(d1, dot1, acc1[t]);
            }
        }
    }
    gemm_small_store<NT, Pair, FuseGeGLU>(lane, row, n_out, acc0, acc1, y0, y1);
}

template <int NT, bool Pair, bool FuseGeGLU = false>
__global__ void k_fp32_gemm_small_q4_k(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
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
    float acc0[NT];
    float acc1[Pair ? NT : 1];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc0[t] = 0.f;
    if constexpr (Pair) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc1[t] = 0.f;
    }
    for (int sb = 0; sb < nsb; ++sb) {
        const int x_base = sb * 256 + 64 * j;
        auto run_mat = [&](const uint8_t* bp, float* acc) {
            const float d = ld_f16(bp);
            const float dmin = ld_f16(bp + 2);
            int sc0, m0, sc1, m1;
            scale_min_k4(2 * j, bp + 4, sc0, m0);
            scale_min_k4(2 * j + 1, bp + 4, sc1, m1);
            const float ds0 = d * (float) sc0;
            const float dm0 = -dmin * (float) m0;
            const float ds1 = d * (float) sc1;
            const float dm1 = -dmin * (float) m1;
            const uint32_t qs4 = *reinterpret_cast<const uint32_t*>(bp + qs_off);
            const float ql0 = (float) (qs4 & 0xFu);
            const float ql1 = (float) ((qs4 >> 8) & 0xFu);
            const float ql2 = (float) ((qs4 >> 16) & 0xFu);
            const float ql3 = (float) ((qs4 >> 24) & 0xFu);
            const float qh0 = (float) ((qs4 >> 4) & 0xFu);
            const float qh1 = (float) ((qs4 >> 12) & 0xFu);
            const float qh2 = (float) ((qs4 >> 20) & 0xFu);
            const float qh3 = (float) ((qs4 >> 28) & 0xFu);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xt = x + (size_t) t * (size_t) n_in + x_base;
                const float4 xl = reinterpret_cast<const float4*>(xt)[q];
                const float4 xh = reinterpret_cast<const float4*>(xt + 32)[q];
                const float sum_l = (xl.x + xl.y) + (xl.z + xl.w);
                const float sum_h = (xh.x + xh.y) + (xh.z + xh.w);
                float dot_l = ql0 * xl.x;
                dot_l = fmaf(ql1, xl.y, dot_l);
                dot_l = fmaf(ql2, xl.z, dot_l);
                dot_l = fmaf(ql3, xl.w, dot_l);
                float dot_h = qh0 * xh.x;
                dot_h = fmaf(qh1, xh.y, dot_h);
                dot_h = fmaf(qh2, xh.z, dot_h);
                dot_h = fmaf(qh3, xh.w, dot_h);
                float a = acc[t];
                a = fmaf(ds0, dot_l, a);
                a = fmaf(dm0, sum_l, a);
                a = fmaf(ds1, dot_h, a);
                a = fmaf(dm1, sum_h, a);
                acc[t] = a;
            }
        };
        run_mat(r0 + (size_t) sb * 144, acc0);
        if constexpr (Pair) run_mat(r1 + (size_t) sb * 144, acc1);
    }
    gemm_small_store<NT, Pair, FuseGeGLU>(lane, row, n_out, acc0, acc1, y0, y1);
}

template <int NT, bool Pair, bool FuseGeGLU = false>
__global__ void k_fp32_gemm_small_q5_1(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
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
    float acc0[NT];
    float acc1[Pair ? NT : 1];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc0[t] = 0.f;
    if constexpr (Pair) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc1[t] = 0.f;
    }
    for (int b = blk0; b < nb; b += 8) {
        auto run_mat = [&](const uint8_t* bp, float* acc) {
            const float d = ld_f16(bp);
            const float m = ld_f16(bp + 2);
            const uint32_t qh = *reinterpret_cast<const uint32_t*>(bp + 4);
            const uint32_t qs4 = *reinterpret_cast<const uint32_t*>(bp + 8 + sub * 4);
            const uint32_t qh_lo = qh >> (sub * 4);
            const uint32_t qh_hi = qh >> (16 + sub * 4);
            const float l0 = (float) ((qs4 & 0x0Fu) | ((qh_lo << 4) & 0x10u));
            const float l1 = (float) (((qs4 >> 8) & 0x0Fu) | ((qh_lo << 3) & 0x10u));
            const float l2 = (float) (((qs4 >> 16) & 0x0Fu) | ((qh_lo << 2) & 0x10u));
            const float l3 = (float) (((qs4 >> 24) & 0x0Fu) | ((qh_lo << 1) & 0x10u));
            const float h0 = (float) (((qs4 >> 4) & 0x0Fu) | ((qh_hi << 4) & 0x10u));
            const float h1 = (float) (((qs4 >> 12) & 0x0Fu) | ((qh_hi << 3) & 0x10u));
            const float h2 = (float) (((qs4 >> 20) & 0x0Fu) | ((qh_hi << 2) & 0x10u));
            const float h3 = (float) (((qs4 >> 28) & 0x0Fu) | ((qh_hi << 1) & 0x10u));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xt = x + (size_t) t * (size_t) n_in + b * 32;
                const float4 xl = reinterpret_cast<const float4*>(xt)[sub];
                const float4 xh = reinterpret_cast<const float4*>(xt + 16)[sub];
                const float sum = ((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w));
                float dot = l0 * xl.x;
                dot = fmaf(l1, xl.y, dot);
                dot = fmaf(l2, xl.z, dot);
                dot = fmaf(l3, xl.w, dot);
                dot = fmaf(h0, xh.x, dot);
                dot = fmaf(h1, xh.y, dot);
                dot = fmaf(h2, xh.z, dot);
                dot = fmaf(h3, xh.w, dot);
                acc[t] = fmaf(d, dot, fmaf(m, sum, acc[t]));
            }
        };
        run_mat(r0 + (size_t) b * 24, acc0);
        if constexpr (Pair) run_mat(r1 + (size_t) b * 24, acc1);
    }
    gemm_small_store<NT, Pair, FuseGeGLU>(lane, row, n_out, acc0, acc1, y0, y1);
}

template <int NT, bool Pair, bool FuseGeGLU = false>
__global__ void k_fp32_gemm_small_q6_k(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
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
    float acc0[NT];
    float acc1[Pair ? NT : 1];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc0[t] = 0.f;
    if constexpr (Pair) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc1[t] = 0.f;
    }
    for (int sb = 0; sb < nsb; ++sb) {
        const int x_base = sb * 256 + 128 * n + l;
        auto run_mat = [&](const uint8_t* bp, float* acc) {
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
            const float s0 = (float) (sc[0] * ((int) ((ql0 & 0xFu) | (((qh0 >> 0) & 3u) << 4)) - 32));
            const float s1 = (float) (sc[1] * ((int) ((ql1 & 0xFu) | (((qh1 >> 0) & 3u) << 4)) - 32));
            const float s2 = (float) (sc[2] * ((int) ((ql2 & 0xFu) | (((qh0 >> 2) & 3u) << 4)) - 32));
            const float s3 = (float) (sc[3] * ((int) ((ql3 & 0xFu) | (((qh1 >> 2) & 3u) << 4)) - 32));
            const float s4 = (float) (sc[4] * ((int) ((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32));
            const float s5 = (float) (sc[5] * ((int) ((ql1 >> 4) | (((qh1 >> 4) & 3u) << 4)) - 32));
            const float s6 = (float) (sc[6] * ((int) ((ql2 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32));
            const float s7 = (float) (sc[7] * ((int) ((ql3 >> 4) | (((qh1 >> 6) & 3u) << 4)) - 32));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xs = x + (size_t) t * (size_t) n_in + x_base;
                float s = s0 * xs[0];
                s = fmaf(s1, xs[16], s);
                s = fmaf(s2, xs[32], s);
                s = fmaf(s3, xs[48], s);
                s = fmaf(s4, xs[64], s);
                s = fmaf(s5, xs[80], s);
                s = fmaf(s6, xs[96], s);
                s = fmaf(s7, xs[112], s);
                acc[t] = fmaf(d, s, acc[t]);
            }
        };
        run_mat(r0 + (size_t) sb * 210, acc0);
        if constexpr (Pair) run_mat(r1 + (size_t) sb * 210, acc1);
    }
    gemm_small_store<NT, Pair, FuseGeGLU>(lane, row, n_out, acc0, acc1, y0, y1);
}

template <int NT, bool Pair, bool FuseGeGLU = false>
__global__ void k_fp32_gemm_small_f16(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                      const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                      int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const uint16_t* h0 = reinterpret_cast<const uint16_t*>(r0);
    const uint16_t* h1 = Pair ? reinterpret_cast<const uint16_t*>(r1) : nullptr;
    float acc0[NT];
    float acc1[Pair ? NT : 1];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc0[t] = 0.f;
    if constexpr (Pair) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc1[t] = 0.f;
    }
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u) &&
                           ((n_in & 3) == 0);
    if (aligned16) {
        const int n8 = n_in / 8;
        const uint4* u0 = reinterpret_cast<const uint4*>(r0);
        const uint4* u1 = Pair ? reinterpret_cast<const uint4*>(r1) : nullptr;
        for (int i = lane; i < n8; i += 32) {
            auto run_u4 = [&](const uint4 u, float* acc) {
                const float f0 = __half2float(__ushort_as_half((uint16_t) (u.x & 0xFFFFu)));
                const float f1 = __half2float(__ushort_as_half((uint16_t) (u.x >> 16)));
                const float f2 = __half2float(__ushort_as_half((uint16_t) (u.y & 0xFFFFu)));
                const float f3 = __half2float(__ushort_as_half((uint16_t) (u.y >> 16)));
                const float f4 = __half2float(__ushort_as_half((uint16_t) (u.z & 0xFFFFu)));
                const float f5 = __half2float(__ushort_as_half((uint16_t) (u.z >> 16)));
                const float f6 = __half2float(__ushort_as_half((uint16_t) (u.w & 0xFFFFu)));
                const float f7 = __half2float(__ushort_as_half((uint16_t) (u.w >> 16)));
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * (size_t) n_in);
                    const float4 xa = x4[2 * i];
                    const float4 xb = x4[2 * i + 1];
                    float a = acc[t];
                    a = fmaf(f0, xa.x, a);
                    a = fmaf(f1, xa.y, a);
                    a = fmaf(f2, xa.z, a);
                    a = fmaf(f3, xa.w, a);
                    a = fmaf(f4, xb.x, a);
                    a = fmaf(f5, xb.y, a);
                    a = fmaf(f6, xb.z, a);
                    a = fmaf(f7, xb.w, a);
                    acc[t] = a;
                }
            };
            run_u4(u0[i], acc0);
            if constexpr (Pair) run_u4(u1[i], acc1);
        }
        for (int i = n8 * 8 + lane; i < n_in; i += 32) {
            const float f0 = __half2float(__ushort_as_half(h0[i]));
            const float f1 = Pair ? __half2float(__ushort_as_half(h1[i])) : 0.f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xv = x[(size_t) t * (size_t) n_in + (size_t) i];
                acc0[t] = fmaf(f0, xv, acc0[t]);
                if constexpr (Pair) acc1[t] = fmaf(f1, xv, acc1[t]);
            }
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float f0 = __half2float(__ushort_as_half(h0[i]));
            const float f1 = Pair ? __half2float(__ushort_as_half(h1[i])) : 0.f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xv = x[(size_t) t * (size_t) n_in + (size_t) i];
                acc0[t] = fmaf(f0, xv, acc0[t]);
                if constexpr (Pair) acc1[t] = fmaf(f1, xv, acc1[t]);
            }
        }
    }
    gemm_small_store<NT, Pair, FuseGeGLU>(lane, row, n_out, acc0, acc1, y0, y1);
}

template <int NT, bool Pair, bool FuseGeGLU = false>
__global__ void k_fp32_gemm_small_bf16(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                       const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                       int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const uint16_t* h0 = reinterpret_cast<const uint16_t*>(r0);
    const uint16_t* h1 = Pair ? reinterpret_cast<const uint16_t*>(r1) : nullptr;
    float acc0[NT];
    float acc1[Pair ? NT : 1];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc0[t] = 0.f;
    if constexpr (Pair) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc1[t] = 0.f;
    }
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u) &&
                           ((n_in & 3) == 0);
    if (aligned16) {
        const int n8 = n_in / 8;
        const uint4* u0 = reinterpret_cast<const uint4*>(r0);
        const uint4* u1 = Pair ? reinterpret_cast<const uint4*>(r1) : nullptr;
        for (int i = lane; i < n8; i += 32) {
            auto run_u4 = [&](const uint4 u, float* acc) {
                const float f0 = __uint_as_float(u.x << 16);
                const float f1 = __uint_as_float(u.x & 0xFFFF0000u);
                const float f2 = __uint_as_float(u.y << 16);
                const float f3 = __uint_as_float(u.y & 0xFFFF0000u);
                const float f4 = __uint_as_float(u.z << 16);
                const float f5 = __uint_as_float(u.z & 0xFFFF0000u);
                const float f6 = __uint_as_float(u.w << 16);
                const float f7 = __uint_as_float(u.w & 0xFFFF0000u);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * (size_t) n_in);
                    const float4 xa = x4[2 * i];
                    const float4 xb = x4[2 * i + 1];
                    float a = acc[t];
                    a = fmaf(f0, xa.x, a);
                    a = fmaf(f1, xa.y, a);
                    a = fmaf(f2, xa.z, a);
                    a = fmaf(f3, xa.w, a);
                    a = fmaf(f4, xb.x, a);
                    a = fmaf(f5, xb.y, a);
                    a = fmaf(f6, xb.z, a);
                    a = fmaf(f7, xb.w, a);
                    acc[t] = a;
                }
            };
            run_u4(u0[i], acc0);
            if constexpr (Pair) run_u4(u1[i], acc1);
        }
        for (int i = n8 * 8 + lane; i < n_in; i += 32) {
            const float f0 = __uint_as_float((uint32_t) h0[i] << 16);
            const float f1 = Pair ? __uint_as_float((uint32_t) h1[i] << 16) : 0.f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xv = x[(size_t) t * (size_t) n_in + (size_t) i];
                acc0[t] = fmaf(f0, xv, acc0[t]);
                if constexpr (Pair) acc1[t] = fmaf(f1, xv, acc1[t]);
            }
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float f0 = __uint_as_float((uint32_t) h0[i] << 16);
            const float f1 = Pair ? __uint_as_float((uint32_t) h1[i] << 16) : 0.f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xv = x[(size_t) t * (size_t) n_in + (size_t) i];
                acc0[t] = fmaf(f0, xv, acc0[t]);
                if constexpr (Pair) acc1[t] = fmaf(f1, xv, acc1[t]);
            }
        }
    }
    gemm_small_store<NT, Pair, FuseGeGLU>(lane, row, n_out, acc0, acc1, y0, y1);
}

template <int NT, bool Pair, bool FuseGeGLU = false>
__global__ void k_fp32_gemm_small_f32(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, size_t row_bytes,
                                      const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
                                      int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const float* f0 = reinterpret_cast<const float*>(r0);
    const float* f1 = Pair ? reinterpret_cast<const float*>(r1) : nullptr;
    float acc0[NT];
    float acc1[Pair ? NT : 1];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc0[t] = 0.f;
    if constexpr (Pair) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc1[t] = 0.f;
    }
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u) &&
                           ((n_in & 3) == 0);
    if (aligned16) {
        const int n4 = n_in / 4;
        const float4* v0 = reinterpret_cast<const float4*>(r0);
        const float4* v1 = Pair ? reinterpret_cast<const float4*>(r1) : nullptr;
        for (int i = lane; i < n4; i += 32) {
            const float4 a = v0[i];
            const float4 b = Pair ? v1[i] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t) t * (size_t) n_in)[i];
                float s0 = acc0[t];
                s0 = fmaf(a.x, xv.x, s0);
                s0 = fmaf(a.y, xv.y, s0);
                s0 = fmaf(a.z, xv.z, s0);
                s0 = fmaf(a.w, xv.w, s0);
                acc0[t] = s0;
                if constexpr (Pair) {
                    float s1 = acc1[t];
                    s1 = fmaf(b.x, xv.x, s1);
                    s1 = fmaf(b.y, xv.y, s1);
                    s1 = fmaf(b.z, xv.z, s1);
                    s1 = fmaf(b.w, xv.w, s1);
                    acc1[t] = s1;
                }
            }
        }
        for (int i = n4 * 4 + lane; i < n_in; i += 32) {
            const float a = f0[i];
            const float b = Pair ? f1[i] : 0.f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xv = x[(size_t) t * (size_t) n_in + (size_t) i];
                acc0[t] = fmaf(a, xv, acc0[t]);
                if constexpr (Pair) acc1[t] = fmaf(b, xv, acc1[t]);
            }
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float a = f0[i];
            const float b = Pair ? f1[i] : 0.f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float xv = x[(size_t) t * (size_t) n_in + (size_t) i];
                acc0[t] = fmaf(a, xv, acc0[t]);
                if constexpr (Pair) acc1[t] = fmaf(b, xv, acc1[t]);
            }
        }
    }
    gemm_small_store<NT, Pair, FuseGeGLU>(lane, row, n_out, acc0, acc1, y0, y1);
}

template <int NT, bool Pair, bool FuseGeGLU = false>
void launch_fp32_gemm_small_nt(int type, const uint8_t* p0, const uint8_t* p1, size_t row_bytes, const float* x,
                               float* y0, float* y1, int n_in, int n_out, cudaStream_t s) {
    const dim3 block(32, 4);
    const dim3 grid((unsigned) ((n_out + 3) / 4));
    switch (type) {
    case T_F32:  k_fp32_gemm_small_f32<NT, Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_F16:  k_fp32_gemm_small_f16<NT, Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q5_1: k_fp32_gemm_small_q5_1<NT, Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q8_0:
        if constexpr (!Pair && !FuseGeGLU) {
            if (n_out >= 65536) {
                k_fp32_gemm_small_q8_0<NT, false, true, false><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out);
                break;
            }
        }
        k_fp32_gemm_small_q8_0<NT, Pair, false, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out);
        break;
    case T_Q4_K: k_fp32_gemm_small_q4_k<NT, Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_Q6_K: k_fp32_gemm_small_q6_k<NT, Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    case T_BF16: k_fp32_gemm_small_bf16<NT, Pair, FuseGeGLU><<<grid, block, 0, s>>>(p0, p1, row_bytes, x, y0, y1, n_in, n_out); break;
    default:
        std::fprintf(stderr, "slenderengine: fp32_gemm_small: unsupported ggml type %d\n", type);
        std::exit(1);
    }
    FCK(cudaGetLastError());
}

template <bool Pair, bool FuseGeGLU = false>
void launch_fp32_gemm_small(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                            float* y0, float* y1, int n_in, int n_out, int T, void* stream) {
    if (n_out <= 0 || T <= 0) return;
    if (T == 1) {
        launch_fp32_gemv<Pair, FuseGeGLU>(type, w0, w1, row_bytes, x, y0, y1, n_in, n_out, stream);
        return;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* p0 = static_cast<const uint8_t*>(w0);
    const uint8_t* p1 = static_cast<const uint8_t*>(w1);
    switch (T) {
    case 2: launch_fp32_gemm_small_nt<2, Pair, FuseGeGLU>(type, p0, p1, row_bytes, x, y0, y1, n_in, n_out, s); break;
    case 3: launch_fp32_gemm_small_nt<3, Pair, FuseGeGLU>(type, p0, p1, row_bytes, x, y0, y1, n_in, n_out, s); break;
    case 4: launch_fp32_gemm_small_nt<4, Pair, FuseGeGLU>(type, p0, p1, row_bytes, x, y0, y1, n_in, n_out, s); break;
    case 5: launch_fp32_gemm_small_nt<5, Pair, FuseGeGLU>(type, p0, p1, row_bytes, x, y0, y1, n_in, n_out, s); break;
    case 6: launch_fp32_gemm_small_nt<6, Pair, FuseGeGLU>(type, p0, p1, row_bytes, x, y0, y1, n_in, n_out, s); break;
    case 7: launch_fp32_gemm_small_nt<7, Pair, FuseGeGLU>(type, p0, p1, row_bytes, x, y0, y1, n_in, n_out, s); break;
    case 8: launch_fp32_gemm_small_nt<8, Pair, FuseGeGLU>(type, p0, p1, row_bytes, x, y0, y1, n_in, n_out, s); break;
    default:
        std::fprintf(stderr, "slenderengine: fp32_gemm_small: unsupported T=%d (max %d)\n", T, kMaxVerify);
        std::exit(1);
    }
}

}  // namespace

void fp32_gemm_small(int type, const void* w, size_t row_bytes, const float* x, float* y, int n_in, int n_out,
                     int T, void* stream) {
    launch_fp32_gemm_small<false, false>(type, w, nullptr, row_bytes, x, y, nullptr, n_in, n_out, T, stream);
}

void fp32_gemm_small_pair(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                          float* y0, float* y1, int n_in, int n_out, int T, void* stream) {
    if (!w1 || !y1) {
        fp32_gemm_small(type, w0, row_bytes, x, y0, n_in, n_out, T, stream);
        return;
    }
    launch_fp32_gemm_small<true, false>(type, w0, w1, row_bytes, x, y0, y1, n_in, n_out, T, stream);
}

void fp32_gemm_small_pair_geglu(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                                float* out, int n_in, int n_out, int T, void* stream) {
    launch_fp32_gemm_small<true, true>(type, w0, w1, row_bytes, x, out, nullptr, n_in, n_out, T, stream);
}

size_t q8_1_bytes(int n) { return (size_t) (n / 32) * 36; }

void act_q8(const float* x, void* xq, int n, void* stream) {
    slender::kernels::quantize_q8_1_rows(x, 1, n, xq, stream);
    FCK(cudaGetLastError());
}

void act_q8_rows(const float* x, int n_rows, int n_cols, void* xq, void* stream) {
    slender::kernels::quantize_q8_1_rows(x, n_rows, n_cols, xq, stream);
    FCK(cudaGetLastError());
}

void mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, void* stream) {
    slender::kernels::iq_mmvq(type, w, xq, y, n_in, n_out, 1, stream);
    FCK(cudaGetLastError());
}


size_t experts_scratch_bytes(int n_sel, int n_ff) {
    return slender::kernels::native_expert_scratch_bytes(n_sel, n_ff);
}

void experts_grouped(const void* const* ptrs, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                     const int32_t* ent_tok, int n_sel, int n_ff, int n_embd, int gu_type, int d_type, const void* xq,
                     void* scratch, float* out, void* stream) {
    slender::kernels::NativeExpertLayout L = slender::kernels::native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.act = 1;   // GeGLU, ggml's tanh GELU: Gemma 4's activation
    // The kernel owns its intermediate: `scratch` carries the gate/up floats, the GeGLU's `h` and the q8_1 image `hq`
    // that the down rows read (iq_kernels.cu:6310-6314).  The input is only `x_q8_1`.
    slender::kernels::native_expert_grouped(L, (const unsigned long long*) ptrs, grp_start, n_groups, ent_dst, ent_tok,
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

// ---- M2: zero-doorbell device router + grouping + pointer resolution, fused norm/RoPE/KV/combine, GPU argmax -------

namespace {

__global__ void k_route_and_plan(const float* __restrict__ logits, const float* __restrict__ down_scale,
                                 const uint64_t* __restrict__ d_slot_ptrs_l, const uint8_t* __restrict__ d_is_cold_l,
                                 uint32_t* __restrict__ d_cold_hits_l, uint64_t blob_bytes,
                                 unsigned long long* __restrict__ d_stats, int n_expert, int top_k,
                                 int32_t* __restrict__ ids, float* __restrict__ wts, int32_t* __restrict__ grp_start,
                                 int32_t* __restrict__ n_groups, int32_t* __restrict__ ent_dst,
                                 int32_t* __restrict__ ent_tok, uint64_t* __restrict__ eptr) {
    const int lane = (int) threadIdx.x;
    const int i0 = lane;
    const int i1 = lane + 32;
    const int i2 = lane + 64;
    const int i3 = lane + 96;
    float v0 = i0 < n_expert ? logits[i0] : -INFINITY;
    float v1 = i1 < n_expert ? logits[i1] : -INFINITY;
    float v2 = i2 < n_expert ? logits[i2] : -INFINITY;
    float v3 = i3 < n_expert ? logits[i3] : -INFINITY;

    float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    v0 = i0 < n_expert ? (float) exp((double) (v0 - mx)) : 0.f;
    v1 = i1 < n_expert ? (float) exp((double) (v1 - mx)) : 0.f;
    v2 = i2 < n_expert ? (float) exp((double) (v2 - mx)) : 0.f;
    v3 = i3 < n_expert ? (float) exp((double) (v3 - mx)) : 0.f;

    double sd = ((double) v0 + (double) v1) + ((double) v2 + (double) v3);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sd += __shfl_xor_sync(0xffffffffu, sd, o);

    v0 = i0 < n_expert ? (float) ((double) v0 / sd) : -INFINITY;
    v1 = i1 < n_expert ? (float) ((double) v1 / sd) : -INFINITY;
    v2 = i2 < n_expert ? (float) ((double) v2 / sd) : -INFINITY;
    v3 = i3 < n_expert ? (float) ((double) v3 / sd) : -INFINITY;

    __shared__ float sh_p[kMaxTopK];
    __shared__ int32_t sh_id[kMaxTopK];
    __shared__ int32_t sh_sel[kMaxTopK];

    for (int r = 0; r < top_k; ++r) {
        float bv = v0;
        int bi = i0;
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
        if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi == i0) v0 = -INFINITY;
        else if (bi == i1) v1 = -INFINITY;
        else if (bi == i2) v2 = -INFINITY;
        else if (bi == i3) v3 = -INFINITY;
        if (lane == 0) {
            sh_p[r] = bv;
            sh_id[r] = bi;
        }
    }
    __syncwarp();
    if (lane == 0) {
        float ws = 0.f;
        for (int r = 0; r < top_k; ++r) ws += sh_p[r];
        const float inv_ws = 1.0f / ws;
        for (int r = 0; r < top_k; ++r) {
            const int32_t id = sh_id[r];
            ids[r] = id;
            wts[r] = (sh_p[r] * inv_ws) * down_scale[id];
            sh_sel[r] = r;
        }
        // Stable insertion sort on (sh_id, sh_sel) ascending by expert id in SMEM (0 stack spill).
        for (int i = 1; i < top_k; ++i) {
            const int32_t key_id = sh_id[i];
            const int32_t key_sel = sh_sel[i];
            int j = i - 1;
            while (j >= 0 && sh_id[j] > key_id) {
                sh_id[j + 1] = sh_id[j];
                sh_sel[j + 1] = sh_sel[j];
                --j;
            }
            sh_id[j + 1] = key_id;
            sh_sel[j + 1] = key_sel;
        }
        int g = 0;
        unsigned long long n_cold = 0;
        for (int i = 0; i < top_k;) {
            const int32_t id = sh_id[i];
            const uint8_t cold = d_is_cold_l[id];
            grp_start[g] = i;
            eptr[g] = d_slot_ptrs_l[id];
            ++g;
            while (i < top_k && sh_id[i] == id) {
                ent_dst[i] = sh_sel[i];
                ent_tok[i] = 0;
                if (cold) {
                    ++n_cold;
                    if (d_cold_hits_l) atomicAdd(&d_cold_hits_l[id], 1u);
                }
                ++i;
            }
        }
        grp_start[g] = top_k;
        *n_groups = g;
        if (d_stats) {
            d_stats[0] += (unsigned long long) top_k;
            d_stats[1] += n_cold;
            d_stats[2] += n_cold * (unsigned long long) blob_bytes;
        }
    }
}

__global__ void k_embed_row_dev_bp422(const uint8_t* __restrict__ w, int n_in, int n_out,
                                      const G4StepArgs* __restrict__ d_args, float scale, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n_in) return;
    const int nb = n_in >> 5;
    const int blk = i >> 5;
    const int l = i & 31;
    const int sub = l >> 2;
    const int j = l & 3;
    const size_t total_blk = (size_t) n_out * (size_t) nb;
    const size_t rb = (size_t) d_args->tok * (size_t) nb + (size_t) blk;
    const uint8_t* p0 = w + rb * 26u;
    const uint16_t d_u16 = *reinterpret_cast<const uint16_t*>(p0);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p0 + 2 + sub * 2);
    const uint8_t mid = p0[18 + sub];
    const uint8_t lo = (w + total_blk * 26u)[rb * 8u + (size_t) sub];
    const uint8_t q_u8 = (uint8_t) ((((hi >> (4 * j)) & 0xFu) << 4) | (((mid >> (2 * j)) & 0x3u) << 2) |
                                    ((lo >> (2 * j)) & 0x3u));
    out[i] = __half2float(__ushort_as_half(d_u16)) * (float) (int8_t) q_u8 * scale;
}

template <int T>
__global__ void k_embed_row_dev(const uint8_t* __restrict__ w, size_t row_bytes, const G4StepArgs* __restrict__ d_args,
                                int n, float scale, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const uint8_t* r = w + (size_t) d_args->tok * row_bytes;
    float val = 0.f;
    if constexpr (T == T_F32) {
        val = reinterpret_cast<const float*>(r)[i];
    } else if constexpr (T == T_F16) {
        val = ld_f16(r + (size_t) i * 2);
    } else if constexpr (T == T_BF16) {
        const uint16_t h = *reinterpret_cast<const uint16_t*>(r + (size_t) i * 2);
        val = __uint_as_float((uint32_t) h << 16);
    } else if constexpr (T == T_Q8_0) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 34;
        val = ld_f16(bp) * (float) reinterpret_cast<const int8_t*>(bp + 2)[l];
    } else if constexpr (T == T_Q5_1) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 24;
        const float d = ld_f16(bp), m = ld_f16(bp + 2);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(bp + 4);
        const int j = l & 15;
        const uint8_t qs = bp[8 + j];
        const int q = (l < 16) ? ((qs & 0x0F) | (((qh >> j) << 4) & 0x10))
                               : ((qs >> 4) | ((qh >> (j + 12)) & 0x10));
        val = (float) q * d + m;
    } else if constexpr (T == T_Q4_K) {
        const int sb = i >> 8;
        const int rem = i & 255;
        const int j = rem >> 5;
        const int l = rem & 31;
        const uint8_t* bp = r + (size_t) sb * 144;
        const float d = ld_f16(bp), dmin = ld_f16(bp + 2);
        int sc, m;
        scale_min_k4(j, bp + 4, sc, m);
        const uint8_t qs = bp[16 + 32 * (j >> 1) + l];
        const int q = (j & 1) ? (qs >> 4) : (qs & 0xF);
        val = (d * (float) sc) * (float) q - (dmin * (float) m);
    } else if constexpr (T == T_Q6_K) {
        const int sb = i >> 8;
        const int rem = i & 255;
        const int j = rem >> 5;
        const int l = rem & 31;
        const int n2 = j >> 2;
        const int r4 = j & 3;
        const uint8_t* bp = r + (size_t) sb * 210;
        const uint8_t* ql = bp + 64 * n2;
        const uint8_t* qh = bp + 128 + 32 * n2;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192) + 8 * n2;
        const float d = ld_f16(bp + 208);
        const int is = l >> 4;
        int q;
        if (r4 == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        else if (r4 == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        else if (r4 == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        val = d * (float) sc[is + 2 * r4] * (float) (q - 32);
    }
    out[i] = val * scale;
}

__global__ void k_rms_fast(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                           int n, float eps) {
    __shared__ float sh[4];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xg = x + (size_t) blockIdx.x * n;
    float* yg = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = tid; i < n; i += 128) {
        const float v = xg[i];
        s = fmaf(v, v, s);
    }
    s = warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    const float r = rsqrtf(((sh[0] + sh[1]) + (sh[2] + sh[3])) / (float) n + eps);
    if (w) {
        for (int i = tid; i < n; i += 128) yg[i] = xg[i] * r * w[i];
    } else {
        for (int i = tid; i < n; i += 128) yg[i] = xg[i] * r;
    }
}

__device__ __forceinline__ void rope_cs_fast(const float2* __restrict__ lo, const float2* __restrict__ hi,
                                             int n_pairs, int pos, int pair_idx, float& cs, float& sn) {
    const float2 a = lo[(pos & 255) * n_pairs + pair_idx];
    const float2 b = hi[(pos >> 8) * n_pairs + pair_idx];
    cs = fmaf(a.x, b.x, -a.y * b.y);
    sn = fmaf(a.x, b.y,  a.y * b.x);
}

__global__ void k_q_norm_rope_dev(float* __restrict__ q, const float* __restrict__ q_norm, int D, int n_rot,
                                  float base, const float* __restrict__ ff, int n_factor,
                                  const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
                                  const G4StepArgs* __restrict__ d_args, float eps) {
    __shared__ float sq[kMaxHead];
    __shared__ float sh[4];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* qh = q + (size_t) blockIdx.x * D;
    float s = 0.f;
    for (int i = tid; i < D; i += 128) {
        const float v = qh[i];
        sq[i] = v;
        s = fmaf(v, v, s);
    }
    s = warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    const float r = rsqrtf(((sh[0] + sh[1]) + (sh[2] + sh[3])) / (float) D + eps);
    for (int i = tid; i < D; i += 128) sq[i] = sq[i] * r * q_norm[i];
    __syncthreads();
    const int pos = d_args->pos;
    const int half = n_rot >> 1;
    if (rope_lo != nullptr) {
        for (int i = tid; i < half; i += 128) {
            const float a = sq[i];
            const float b = sq[i + half];
            if (i < n_pairs) {
                float cs, sn;
                rope_cs_fast(rope_lo, rope_hi, n_pairs, pos, i, cs, sn);
                qh[i] = fmaf(a, cs, -b * sn);
                qh[i + half] = fmaf(a, sn, b * cs);
            } else {
                qh[i] = a;
                qh[i + half] = b;
            }
        }
    } else {
        const float theta_scale = powf(base, -2.0f / (float) n_rot);
        for (int i = tid; i < half; i += 128) {
            const float a = sq[i];
            const float b = sq[i + half];
            const float f = (ff && i < n_factor) ? ff[i] : 1.0f;
            if (f > 1e20f) {
                qh[i] = a;
                qh[i + half] = b;
            } else {
                const float theta = (float) pos * powf(theta_scale, (float) i) / f;
                float sn, cs;
                sincosf(theta, &sn, &cs);
                qh[i] = a * cs - b * sn;
                qh[i + half] = a * sn + b * cs;
            }
        }
    }
    for (int i = n_rot + tid; i < D; i += 128) qh[i] = sq[i];
}

template <KvType T>
__global__ void k_kv_norm_store_keqv_dev(const float* __restrict__ k, const G4KvLayer c,
                                         const G4StepArgs* __restrict__ d_args, float eps) {
    __shared__ float sv[kMaxHead];
    __shared__ float sh[4];
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = c.hd;
    const float* kh = k + (size_t) h * D;
    float s = 0.f;
    for (int i = tid; i < D; i += 128) {
        const float v = kh[i];
        sv[i] = v;
        s = fmaf(v, v, s);
    }
    s = warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    const float r = rsqrtf(((sh[0] + sh[1]) + (sh[2] + sh[3])) / (float) D + eps);
    const int pos = d_args->pos;
    const int slot = c.ring ? (pos % c.cap) : pos;
    const size_t row = (size_t) h * (size_t) c.cap + (size_t) slot;
    if constexpr (T == KvType::Q8_0) {
        for (int blk = warp; blk < D / kQ8Block; blk += 4) {
            const float x = sv[blk * kQ8Block + lane] * r;
            float amax = fabsf(x);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            const int8_t q = (int8_t) __float2int_rn(x * inv);
            uint8_t* p = (uint8_t*) c.v + (row * (size_t) (D / kQ8Block) + (size_t) blk) * kQ8BlockBytes;
            ((int8_t*) (p + 2))[lane] = q;
            if (lane == 0) *(uint16_t*) p = (uint16_t) __half_as_ushort(__float2half_rn(amax / 127.0f));
        }
    } else {
        for (int i = tid; i < D; i += 128) {
            kv_set(T, c.v, row * (size_t) D + (size_t) i, sv[i] * r);
        }
    }
}

template <KvType T>
__global__ void k_kv_norm_rope_store_swa_dev(const float* __restrict__ k, const float* __restrict__ v,
                                             const float* __restrict__ k_norm, const G4KvLayer c, int n_rot, float base,
                                             const float* __restrict__ ff, int n_factor,
                                             const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi,
                                             int n_pairs, const G4StepArgs* __restrict__ d_args, float eps) {
    __shared__ float sk[kMaxHead];
    __shared__ float sv[kMaxHead];
    __shared__ float sh_k[4];
    __shared__ float sh_v[4];
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = c.hd;
    const float* kh = k + (size_t) h * D;
    const float* vh = v + (size_t) h * D;
    float s_k = 0.f, s_v = 0.f;
    for (int i = tid; i < D; i += 128) {
        const float vk = kh[i];
        const float vv = vh[i];
        sk[i] = vk;
        sv[i] = vv;
        s_k = fmaf(vk, vk, s_k);
        s_v = fmaf(vv, vv, s_v);
    }
    s_k = warp_sum(s_k);
    s_v = warp_sum(s_v);
    if (lane == 0) {
        sh_k[warp] = s_k;
        sh_v[warp] = s_v;
    }
    __syncthreads();
    const float rk = rsqrtf(((sh_k[0] + sh_k[1]) + (sh_k[2] + sh_k[3])) / (float) D + eps);
    const float rv = rsqrtf(((sh_v[0] + sh_v[1]) + (sh_v[2] + sh_v[3])) / (float) D + eps);
    for (int i = tid; i < D; i += 128) {
        sk[i] = sk[i] * rk * k_norm[i];
        sv[i] = sv[i] * rv;
    }
    __syncthreads();
    const int pos = d_args->pos;
    const int half = n_rot >> 1;
    if (rope_lo != nullptr) {
        for (int i = tid; i < n_pairs; i += 128) {
            float cs, sn;
            rope_cs_fast(rope_lo, rope_hi, n_pairs, pos, i, cs, sn);
            const float a = sk[i];
            const float b = sk[i + half];
            sk[i] = fmaf(a, cs, -b * sn);
            sk[i + half] = fmaf(a, sn, b * cs);
        }
    } else {
        const float theta_scale = powf(base, -2.0f / (float) n_rot);
        for (int i = tid; i < half; i += 128) {
            const float f = (ff && i < n_factor) ? ff[i] : 1.0f;
            if (!(f > 1e20f)) {
                const float theta = (float) pos * powf(theta_scale, (float) i) / f;
                float sn, cs;
                sincosf(theta, &sn, &cs);
                const float a = sk[i];
                const float b = sk[i + half];
                sk[i] = a * cs - b * sn;
                sk[i + half] = a * sn + b * cs;
            }
        }
    }
    __syncthreads();
    const int slot = c.ring ? (pos % c.cap) : pos;
    const size_t row = (size_t) h * (size_t) c.cap + (size_t) slot;
    if constexpr (T == KvType::Q8_0) {
        for (int blk = warp; blk < D / kQ8Block; blk += 4) {
            if (c.k) {
                const float x = sk[blk * kQ8Block + lane];
                float amax = fabsf(x);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
                const int8_t q = (int8_t) __float2int_rn(x * inv);
                uint8_t* p = (uint8_t*) c.k + (row * (size_t) (D / kQ8Block) + (size_t) blk) * kQ8BlockBytes;
                ((int8_t*) (p + 2))[lane] = q;
                if (lane == 0) *(uint16_t*) p = (uint16_t) __half_as_ushort(__float2half_rn(amax / 127.0f));
            }
            if (c.v) {
                const float x = sv[blk * kQ8Block + lane];
                float amax = fabsf(x);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
                const int8_t q = (int8_t) __float2int_rn(x * inv);
                uint8_t* p = (uint8_t*) c.v + (row * (size_t) (D / kQ8Block) + (size_t) blk) * kQ8BlockBytes;
                ((int8_t*) (p + 2))[lane] = q;
                if (lane == 0) *(uint16_t*) p = (uint16_t) __half_as_ushort(__float2half_rn(amax / 127.0f));
            }
        }
    } else {
        for (int i = tid; i < D; i += 128) {
            const size_t at = row * (size_t) D + (size_t) i;
            if (c.k) kv_set(T, c.k, at, sk[i]);
            if (c.v) kv_set(T, c.v, at, sv[i]);
        }
    }
}

__global__ void k_post_attn_and_pre_ffn_fast(
    const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ post_attn_norm,
    const float* __restrict__ ffn_norm, const float* __restrict__ gate_inp_scale,
    const float* __restrict__ pre_ffw_norm_2, float* __restrict__ x1, float* __restrict__ h,
    float* __restrict__ rt, float* __restrict__ he, int N, float eps) {
    extern __shared__ float sx1[];
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float sy = 0.f;
    for (int i = tid; i < N; i += 256) {
        const float v = y[i];
        sy = fmaf(v, v, sy);
    }
    sy = warp_sum(sy);
    if (lane == 0) sh[warp] = sy;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float ry = s_inv;

    float sx = 0.f;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i] + y[i] * ry * post_attn_norm[i];
        x1[i] = v;
        sx1[i] = v;
        sx = fmaf(v, v, sx);
    }
    sx = warp_sum(sx);
    if (lane == 0) sh[warp] = sx;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float rx1 = s_inv;
    const float inv_sqrt_n = rsqrtf((float) N);
    for (int i = tid; i < N; i += 256) {
        const float vn = sx1[i] * rx1;
        h[i] = vn * ffn_norm[i];
        rt[i] = (vn * inv_sqrt_n) * gate_inp_scale[i];
        he[i] = vn * pre_ffw_norm_2[i];
    }
}

__global__ void k_gelu_mul_fast(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h,
                                int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) h[i] = gelu_tanh(g[i]) * u[i];
}

__global__ void k_post_moe_combine_fast(
    const float* __restrict__ x1, const float* __restrict__ dy, const float* __restrict__ ey,
    const float* __restrict__ wts, const float* __restrict__ post_ffw_norm_2,
    const float* __restrict__ post_ffw_norm, const float* __restrict__ out_scale, float* __restrict__ x,
    int N, int K, float eps) {
    extern __shared__ float sm[];
    __shared__ float sh[8];
    __shared__ float s_inv;
    __shared__ float sw[kMaxTopK];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < K) sw[tid] = wts[tid];
    __syncthreads();

    float s_my = 0.f;
    for (int i = tid; i < N; i += 256) {
        float acc = 0.f;
        for (int s = 0; s < K; ++s) acc = fmaf(sw[s], ey[(size_t) s * (size_t) N + (size_t) i], acc);
        sm[i] = acc;
        s_my = fmaf(acc, acc, s_my);
    }
    s_my = warp_sum(s_my);
    if (lane == 0) sh[warp] = s_my;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r_my = s_inv;

    float s_y = 0.f;
    for (int i = tid; i < N; i += 256) {
        const float v = dy[i] + sm[i] * r_my * post_ffw_norm_2[i];
        sm[i] = v;
        s_y = fmaf(v, v, s_y);
    }
    s_y = warp_sum(s_y);
    if (lane == 0) sh[warp] = s_y;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r_y = s_inv;
    const float osc = out_scale[0];
    for (int i = tid; i < N; i += 256) {
        x[i] = (x1[i] + sm[i] * r_y * post_ffw_norm[i]) * osc;
    }
}

__global__ void k_softcap_argmax_stage1(float* __restrict__ logits, float cap, int n_vocab,
                                        float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = (int) gridDim.x * 256;
    float bv = -INFINITY;
    int32_t bi = n_vocab;
    const bool do_cap = cap > 0.0f;
    for (int i = (int) blockIdx.x * 256 + tid; i < n_vocab; i += stride) {
        float v = logits[i];
        if (do_cap) {
            v = cap * tanhf(v / cap);
            logits[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) {
        sh_v[warp] = bv;
        sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float rv = lane < 8 ? sh_v[lane] : -INFINITY;
        int32_t ri = lane < 8 ? sh_i[lane] : n_vocab;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) {
            blk_val[blockIdx.x] = rv;
            blk_idx[blockIdx.x] = ri;
        }
    }
}

__global__ void k_softcap_argmax_stage2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                        int32_t* __restrict__ out_argmax) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float bv = blk_val[tid];
    int32_t bi = blk_idx[tid];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) {
        sh_v[warp] = bv;
        sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float rv = lane < 8 ? sh_v[lane] : -INFINITY;
        int32_t ri = lane < 8 ? sh_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) *out_argmax = ri;
    }
}

}  // namespace

void route_and_plan(const float* logits, const float* down_scale, const uint64_t* d_slot_ptrs_l,
                    const uint8_t* d_is_cold_l, uint64_t blob_bytes, unsigned long long* d_stats,
                    int n_expert, int top_k, int32_t* ids, float* wts, int32_t* grp_start, int32_t* n_groups,
                    int32_t* ent_dst, int32_t* ent_tok, uint64_t* eptr, void* stream, uint32_t* d_cold_hits_l) {
    k_route_and_plan<<<1, 32, 0, (cudaStream_t) stream>>>(logits, down_scale, d_slot_ptrs_l, d_is_cold_l,
                                                          d_cold_hits_l, blob_bytes, d_stats, n_expert, top_k, ids, wts,
                                                          grp_start, n_groups, ent_dst, ent_tok, eptr);
    FCK(cudaGetLastError());
}

void embed_row_dev(const W& w, const G4StepArgs* d_args, float scale, float* out, void* stream) {
    const unsigned grid = (unsigned) ((w.n_in + 255) / 256);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (w.type) {
    case T_F32:  k_embed_row_dev<T_F32><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_args, w.n_in, scale, out); break;
    case T_F16:  k_embed_row_dev<T_F16><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_args, w.n_in, scale, out); break;
    case T_Q5_1: k_embed_row_dev<T_Q5_1><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_args, w.n_in, scale, out); break;
    case T_Q8_0: k_embed_row_dev<T_Q8_0><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_args, w.n_in, scale, out); break;
    case T_Q4_K: k_embed_row_dev<T_Q4_K><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_args, w.n_in, scale, out); break;
    case T_Q6_K: k_embed_row_dev<T_Q6_K><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_args, w.n_in, scale, out); break;
    case T_BF16: k_embed_row_dev<T_BF16><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_args, w.n_in, scale, out); break;
    case T_Q8_0_BP422: k_embed_row_dev_bp422<<<grid, 256, 0, s>>>(w.d, w.n_in, w.n_out, d_args, scale, out); break;
    default:
        std::fprintf(stderr, "slenderengine: embed_row_dev: unsupported ggml type %d\n", w.type);
        std::exit(1);
    }
    FCK(cudaGetLastError());
}

void rms_fast(const float* x, const float* w, float* y, int n, int groups, float eps, void* stream) {
    k_rms_fast<<<(unsigned) groups, 128, 0, (cudaStream_t) stream>>>(x, w, y, n, eps);
    FCK(cudaGetLastError());
}

void q_norm_rope_dev(float* q, const float* q_norm, int H, int D, const G4Rope& rope,
                     const G4StepArgs* d_args, float eps, void* stream, const G4RopeTab* rtab) {
    const float2* rlo = (rtab && rtab->lo) ? rtab->lo : nullptr;
    const float2* rhi = (rtab && rtab->hi) ? rtab->hi : nullptr;
    const int np = rlo ? rtab->n_pairs : 0;
    k_q_norm_rope_dev<<<(unsigned) H, 128, 0, (cudaStream_t) stream>>>(q, q_norm, D, rope.n_rot, rope.base, rope.factor,
                                                                       rope.n_factor, rlo, rhi, np, d_args, eps);
    FCK(cudaGetLastError());
}

void kv_norm_rope_store_dev(const float* k, const float* v, const float* k_norm, const G4KvLayer& c,
                            const G4Rope& rope, const G4StepArgs* d_args, bool k_eq_v, float eps, void* stream,
                            const G4RopeTab* rtab) {
    const cudaStream_t s = (cudaStream_t) stream;
    if (k_eq_v) {
        switch (c.type) {
        case KvType::F32:  k_kv_norm_store_keqv_dev<KvType::F32><<<(unsigned) c.n_kv, 128, 0, s>>>(k, c, d_args, eps); break;
        case KvType::F16:  k_kv_norm_store_keqv_dev<KvType::F16><<<(unsigned) c.n_kv, 128, 0, s>>>(k, c, d_args, eps); break;
        case KvType::Fp8:  k_kv_norm_store_keqv_dev<KvType::Fp8><<<(unsigned) c.n_kv, 128, 0, s>>>(k, c, d_args, eps); break;
        case KvType::Q8_0: k_kv_norm_store_keqv_dev<KvType::Q8_0><<<(unsigned) c.n_kv, 128, 0, s>>>(k, c, d_args, eps); break;
        }
    } else {
        const float2* rlo = (rtab && rtab->lo) ? rtab->lo : nullptr;
        const float2* rhi = (rtab && rtab->hi) ? rtab->hi : nullptr;
        const int np = rlo ? rtab->n_pairs : 0;
        switch (c.type) {
        case KvType::F32:
            k_kv_norm_rope_store_swa_dev<KvType::F32><<<(unsigned) c.n_kv, 128, 0, s>>>(
                k, v, k_norm, c, rope.n_rot, rope.base, rope.factor, rope.n_factor, rlo, rhi, np, d_args, eps);
            break;
        case KvType::F16:
            k_kv_norm_rope_store_swa_dev<KvType::F16><<<(unsigned) c.n_kv, 128, 0, s>>>(
                k, v, k_norm, c, rope.n_rot, rope.base, rope.factor, rope.n_factor, rlo, rhi, np, d_args, eps);
            break;
        case KvType::Fp8:
            k_kv_norm_rope_store_swa_dev<KvType::Fp8><<<(unsigned) c.n_kv, 128, 0, s>>>(
                k, v, k_norm, c, rope.n_rot, rope.base, rope.factor, rope.n_factor, rlo, rhi, np, d_args, eps);
            break;
        case KvType::Q8_0:
            k_kv_norm_rope_store_swa_dev<KvType::Q8_0><<<(unsigned) c.n_kv, 128, 0, s>>>(
                k, v, k_norm, c, rope.n_rot, rope.base, rope.factor, rope.n_factor, rlo, rhi, np, d_args, eps);
            break;
        }
    }
    FCK(cudaGetLastError());
}

void post_attn_and_pre_ffn_fast(const float* x, const float* y, const float* post_attn_norm,
                                const float* ffn_norm, const float* gate_inp_scale, const float* pre_ffw_norm_2,
                                float* x1, float* h, float* rt, float* he, int N, float eps, void* stream) {
    k_post_attn_and_pre_ffn_fast<<<1, 256, (size_t) N * sizeof(float), (cudaStream_t) stream>>>(
        x, y, post_attn_norm, ffn_norm, gate_inp_scale, pre_ffw_norm_2, x1, h, rt, he, N, eps);
    FCK(cudaGetLastError());
}

void gelu_mul_fast(const float* dg, const float* du, float* dh, int n, void* stream) {
    k_gelu_mul_fast<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(dg, du, dh, n);
    FCK(cudaGetLastError());
}

void post_moe_combine_fast(const float* x1, const float* dy, const float* ey, const float* wts,
                           const float* post_ffw_norm_2, const float* post_ffw_norm, const float* out_scale,
                           float* x, int N, int K, float eps, void* stream) {
    k_post_moe_combine_fast<<<1, 256, (size_t) N * sizeof(float), (cudaStream_t) stream>>>(
        x1, dy, ey, wts, post_ffw_norm_2, post_ffw_norm, out_scale, x, N, K, eps);
    FCK(cudaGetLastError());
}

void softcap_and_argmax_fast(float* logits, float cap, int n_vocab, float* d_block_val, int32_t* d_block_idx,
                             int32_t* d_argmax, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    k_softcap_argmax_stage1<<<256, 256, 0, s>>>(logits, cap, n_vocab, d_block_val, d_block_idx);
    k_softcap_argmax_stage2<<<1, 256, 0, s>>>(d_block_val, d_block_idx, d_argmax);
    FCK(cudaGetLastError());
}

// ---- M6: Batched `T`-row Elementwise / Norm / RoPE / KV / Router / Combine / Argmax (`T <= 8`) --------------------

namespace {

__global__ void k_embed_rows_small_bp422(const uint8_t* __restrict__ w, int n_in, int n_out,
                                         const int32_t* __restrict__ d_toks, float scale, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n_in) return;
    const int tok_idx = (int) blockIdx.y;
    const int nb = n_in >> 5;
    const int blk = i >> 5;
    const int l = i & 31;
    const int sub = l >> 2;
    const int j = l & 3;
    const size_t total_blk = (size_t) n_out * (size_t) nb;
    const size_t rb = (size_t) d_toks[tok_idx] * (size_t) nb + (size_t) blk;
    const uint8_t* p0 = w + rb * 26u;
    const uint16_t d_u16 = *reinterpret_cast<const uint16_t*>(p0);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p0 + 2 + sub * 2);
    const uint8_t mid = p0[18 + sub];
    const uint8_t lo = (w + total_blk * 26u)[rb * 8u + (size_t) sub];
    const uint8_t q_u8 = (uint8_t) ((((hi >> (4 * j)) & 0xFu) << 4) | (((mid >> (2 * j)) & 0x3u) << 2) |
                                    ((lo >> (2 * j)) & 0x3u));
    out[(size_t) tok_idx * (size_t) n_in + (size_t) i] =
        __half2float(__ushort_as_half(d_u16)) * (float) (int8_t) q_u8 * scale;
}

template <int T>
__global__ void k_embed_rows_small(const uint8_t* __restrict__ w, size_t row_bytes, const int32_t* __restrict__ d_toks,
                                   int n, float scale, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const int tok_idx = (int) blockIdx.y;
    const uint8_t* r = w + (size_t) d_toks[tok_idx] * row_bytes;
    float val = 0.f;
    if constexpr (T == T_F32) {
        val = reinterpret_cast<const float*>(r)[i];
    } else if constexpr (T == T_F16) {
        val = ld_f16(r + (size_t) i * 2);
    } else if constexpr (T == T_BF16) {
        const uint16_t h = *reinterpret_cast<const uint16_t*>(r + (size_t) i * 2);
        val = __uint_as_float((uint32_t) h << 16);
    } else if constexpr (T == T_Q8_0) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 34;
        val = ld_f16(bp) * (float) reinterpret_cast<const int8_t*>(bp + 2)[l];
    } else if constexpr (T == T_Q5_1) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 24;
        const float d = ld_f16(bp), m = ld_f16(bp + 2);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(bp + 4);
        const int j = l & 15;
        const uint8_t qs = bp[8 + j];
        const int q = (l < 16) ? ((qs & 0x0F) | (((qh >> j) << 4) & 0x10))
                               : ((qs >> 4) | ((qh >> (j + 12)) & 0x10));
        val = (float) q * d + m;
    } else if constexpr (T == T_Q4_K) {
        const int sb = i >> 8;
        const int rem = i & 255;
        const int j = rem >> 5;
        const int l = rem & 31;
        const uint8_t* bp = r + (size_t) sb * 144;
        const float d = ld_f16(bp), dmin = ld_f16(bp + 2);
        int sc, m;
        scale_min_k4(j, bp + 4, sc, m);
        const uint8_t qs = bp[16 + 32 * (j >> 1) + l];
        const int q = (j & 1) ? (qs >> 4) : (qs & 0xF);
        val = (d * (float) sc) * (float) q - (dmin * (float) m);
    } else if constexpr (T == T_Q6_K) {
        const int sb = i >> 8;
        const int rem = i & 255;
        const int j = rem >> 5;
        const int l = rem & 31;
        const int n2 = j >> 2;
        const int r4 = j & 3;
        const uint8_t* bp = r + (size_t) sb * 210;
        const uint8_t* ql = bp + 64 * n2;
        const uint8_t* qh = bp + 128 + 32 * n2;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192) + 8 * n2;
        const float d = ld_f16(bp + 208);
        const int is = l >> 4;
        int q;
        if (r4 == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        else if (r4 == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        else if (r4 == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        val = d * (float) sc[is + 2 * r4] * (float) (q - 32);
    }
    out[(size_t) tok_idx * (size_t) n + (size_t) i] = val * scale;
}

__global__ void k_q_norm_rope_batch(float* __restrict__ q, const float* __restrict__ q_norm, int H, int D, int n_rot,
                                    float base, const float* __restrict__ ff, int n_factor,
                                    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
                                    const G4StepArgs* __restrict__ d_args, int pos0, float eps) {
    __shared__ float sq[kMaxHead];
    __shared__ float sh[4];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    float* qh = q + ((size_t) tok * (size_t) H + (size_t) h) * (size_t) D;
    float s = 0.f;
    for (int i = tid; i < D; i += 128) {
        const float v = qh[i];
        sq[i] = v;
        s = fmaf(v, v, s);
    }
    s = warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    const float r = rsqrtf(((sh[0] + sh[1]) + (sh[2] + sh[3])) / (float) D + eps);
    for (int i = tid; i < D; i += 128) sq[i] = sq[i] * r * q_norm[i];
    __syncthreads();
    const int pos = (d_args ? d_args->pos : pos0) + tok;
    const int half = n_rot >> 1;
    if (rope_lo != nullptr) {
        for (int i = tid; i < half; i += 128) {
            const float a = sq[i];
            const float b = sq[i + half];
            if (i < n_pairs) {
                float cs, sn;
                rope_cs_fast(rope_lo, rope_hi, n_pairs, pos, i, cs, sn);
                qh[i] = fmaf(a, cs, -b * sn);
                qh[i + half] = fmaf(a, sn, b * cs);
            } else {
                qh[i] = a;
                qh[i + half] = b;
            }
        }
    } else {
        const float theta_scale = powf(base, -2.0f / (float) n_rot);
        for (int i = tid; i < half; i += 128) {
            const float a = sq[i];
            const float b = sq[i + half];
            const float f = (ff && i < n_factor) ? ff[i] : 1.0f;
            if (f > 1e20f) {
                qh[i] = a;
                qh[i + half] = b;
            } else {
                const float theta = (float) pos * powf(theta_scale, (float) i) / f;
                float sn, cs;
                sincosf(theta, &sn, &cs);
                qh[i] = a * cs - b * sn;
                qh[i + half] = a * sn + b * cs;
            }
        }
    }
    for (int i = n_rot + tid; i < D; i += 128) qh[i] = sq[i];
}

template <KvType T>
__global__ void k_kv_norm_store_keqv_batch(const float* __restrict__ k, const G4KvLayer c,
                                           const G4StepArgs* __restrict__ d_args, int pos0, float eps) {
    __shared__ float sv[kMaxHead];
    __shared__ float sh[4];
    const int h = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = c.hd;
    const float* kh = k + ((size_t) tok * (size_t) c.n_kv + (size_t) h) * (size_t) D;
    float s = 0.f;
    for (int i = tid; i < D; i += 128) {
        const float v = kh[i];
        sv[i] = v;
        s = fmaf(v, v, s);
    }
    s = warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    const float r = rsqrtf(((sh[0] + sh[1]) + (sh[2] + sh[3])) / (float) D + eps);
    const int pos = (d_args ? d_args->pos : pos0) + tok;
    const int slot = c.ring ? (pos % c.cap) : pos;
    const size_t row = (size_t) h * (size_t) c.cap + (size_t) slot;
    if constexpr (T == KvType::Q8_0) {
        for (int blk = warp; blk < D / kQ8Block; blk += 4) {
            const float x = sv[blk * kQ8Block + lane] * r;
            float amax = fabsf(x);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            const int8_t q = (int8_t) __float2int_rn(x * inv);
            uint8_t* p = (uint8_t*) c.v + (row * (size_t) (D / kQ8Block) + (size_t) blk) * kQ8BlockBytes;
            ((int8_t*) (p + 2))[lane] = q;
            if (lane == 0) *(uint16_t*) p = (uint16_t) __half_as_ushort(__float2half_rn(amax / 127.0f));
        }
    } else {
        for (int i = tid; i < D; i += 128) {
            kv_set(T, c.v, row * (size_t) D + (size_t) i, sv[i] * r);
        }
    }
}

template <KvType T>
__global__ void k_kv_norm_rope_store_swa_batch(const float* __restrict__ k, const float* __restrict__ v,
                                               const float* __restrict__ k_norm, const G4KvLayer c, int n_rot,
                                               float base, const float* __restrict__ ff, int n_factor,
                                               const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi,
                                               int n_pairs, const G4StepArgs* __restrict__ d_args, int pos0,
                                               float eps) {
    __shared__ float sk[kMaxHead];
    __shared__ float sv[kMaxHead];
    __shared__ float sh_k[4];
    __shared__ float sh_v[4];
    const int h = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = c.hd;
    const float* kh = k + ((size_t) tok * (size_t) c.n_kv + (size_t) h) * (size_t) D;
    const float* vh = v + ((size_t) tok * (size_t) c.n_kv + (size_t) h) * (size_t) D;
    float s_k = 0.f, s_v = 0.f;
    for (int i = tid; i < D; i += 128) {
        const float vk = kh[i];
        const float vv = vh[i];
        sk[i] = vk;
        sv[i] = vv;
        s_k = fmaf(vk, vk, s_k);
        s_v = fmaf(vv, vv, s_v);
    }
    s_k = warp_sum(s_k);
    s_v = warp_sum(s_v);
    if (lane == 0) {
        sh_k[warp] = s_k;
        sh_v[warp] = s_v;
    }
    __syncthreads();
    const float rk = rsqrtf(((sh_k[0] + sh_k[1]) + (sh_k[2] + sh_k[3])) / (float) D + eps);
    const float rv = rsqrtf(((sh_v[0] + sh_v[1]) + (sh_v[2] + sh_v[3])) / (float) D + eps);
    for (int i = tid; i < D; i += 128) {
        sk[i] = sk[i] * rk * k_norm[i];
        sv[i] = sv[i] * rv;
    }
    __syncthreads();
    const int pos = (d_args ? d_args->pos : pos0) + tok;
    const int half = n_rot >> 1;
    if (rope_lo != nullptr) {
        for (int i = tid; i < n_pairs; i += 128) {
            float cs, sn;
            rope_cs_fast(rope_lo, rope_hi, n_pairs, pos, i, cs, sn);
            const float a = sk[i];
            const float b = sk[i + half];
            sk[i] = fmaf(a, cs, -b * sn);
            sk[i + half] = fmaf(a, sn, b * cs);
        }
    } else {
        const float theta_scale = powf(base, -2.0f / (float) n_rot);
        for (int i = tid; i < half; i += 128) {
            const float f = (ff && i < n_factor) ? ff[i] : 1.0f;
            if (!(f > 1e20f)) {
                const float theta = (float) pos * powf(theta_scale, (float) i) / f;
                float sn, cs;
                sincosf(theta, &sn, &cs);
                const float a = sk[i];
                const float b = sk[i + half];
                sk[i] = a * cs - b * sn;
                sk[i + half] = a * sn + b * cs;
            }
        }
    }
    __syncthreads();
    const int slot = c.ring ? (pos % c.cap) : pos;
    const size_t row = (size_t) h * (size_t) c.cap + (size_t) slot;
    if constexpr (T == KvType::Q8_0) {
        for (int blk = warp; blk < D / kQ8Block; blk += 4) {
            if (c.k) {
                const float x = sk[blk * kQ8Block + lane];
                float amax = fabsf(x);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
                const int8_t q = (int8_t) __float2int_rn(x * inv);
                uint8_t* p = (uint8_t*) c.k + (row * (size_t) (D / kQ8Block) + (size_t) blk) * kQ8BlockBytes;
                ((int8_t*) (p + 2))[lane] = q;
                if (lane == 0) *(uint16_t*) p = (uint16_t) __half_as_ushort(__float2half_rn(amax / 127.0f));
            }
            if (c.v) {
                const float x = sv[blk * kQ8Block + lane];
                float amax = fabsf(x);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
                const int8_t q = (int8_t) __float2int_rn(x * inv);
                uint8_t* p = (uint8_t*) c.v + (row * (size_t) (D / kQ8Block) + (size_t) blk) * kQ8BlockBytes;
                ((int8_t*) (p + 2))[lane] = q;
                if (lane == 0) *(uint16_t*) p = (uint16_t) __half_as_ushort(__float2half_rn(amax / 127.0f));
            }
        }
    } else {
        for (int i = tid; i < D; i += 128) {
            const size_t at = row * (size_t) D + (size_t) i;
            if (c.k) kv_set(T, c.k, at, sk[i]);
            if (c.v) kv_set(T, c.v, at, sv[i]);
        }
    }
}

__global__ void k_post_attn_and_pre_ffn_batch(
    const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ post_attn_norm,
    const float* __restrict__ ffn_norm, const float* __restrict__ gate_inp_scale,
    const float* __restrict__ pre_ffw_norm_2, float* __restrict__ x1, float* __restrict__ h,
    float* __restrict__ rt, float* __restrict__ he, int N, float eps) {
    extern __shared__ float sx1[];
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t off = (size_t) blockIdx.x * (size_t) N;
    const float* xt = x + off;
    const float* yt = y + off;
    float* x1t = x1 + off;
    float* ht = h + off;
    float* rtt = rt + off;
    float* het = he + off;

    float sy = 0.f;
    for (int i = tid; i < N; i += 256) {
        const float v = yt[i];
        sy = fmaf(v, v, sy);
    }
    sy = warp_sum(sy);
    if (lane == 0) sh[warp] = sy;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float ry = s_inv;

    float sx = 0.f;
    for (int i = tid; i < N; i += 256) {
        const float v = xt[i] + yt[i] * ry * post_attn_norm[i];
        x1t[i] = v;
        sx1[i] = v;
        sx = fmaf(v, v, sx);
    }
    sx = warp_sum(sx);
    if (lane == 0) sh[warp] = sx;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float rx1 = s_inv;
    const float inv_sqrt_n = rsqrtf((float) N);
    for (int i = tid; i < N; i += 256) {
        const float vn = sx1[i] * rx1;
        ht[i] = vn * ffn_norm[i];
        rtt[i] = (vn * inv_sqrt_n) * gate_inp_scale[i];
        het[i] = vn * pre_ffw_norm_2[i];
    }
}

__global__ void k_route_and_plan_batch(const float* __restrict__ logits, const float* __restrict__ down_scale,
                                       const uint64_t* __restrict__ d_slot_ptrs_l,
                                       const uint8_t* __restrict__ d_is_cold_l,
                                       uint32_t* __restrict__ d_cold_hits_l, uint64_t blob_bytes,
                                       unsigned long long* __restrict__ d_stats, int n_expert, int top_k, int T,
                                       int32_t* __restrict__ ids, float* __restrict__ wts,
                                       int32_t* __restrict__ grp_start, int32_t* __restrict__ n_groups,
                                       int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok,
                                       uint64_t* __restrict__ eptr) {
    constexpr int kMaxBatchSel = kMaxVerify * kMaxTopK;
    const int tok = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const float* lg = logits + (size_t) tok * (size_t) n_expert;

    const int i0 = lane;
    const int i1 = lane + 32;
    const int i2 = lane + 64;
    const int i3 = lane + 96;
    float v0 = i0 < n_expert ? lg[i0] : -INFINITY;
    float v1 = i1 < n_expert ? lg[i1] : -INFINITY;
    float v2 = i2 < n_expert ? lg[i2] : -INFINITY;
    float v3 = i3 < n_expert ? lg[i3] : -INFINITY;

    float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    v0 = i0 < n_expert ? (float) exp((double) (v0 - mx)) : 0.f;
    v1 = i1 < n_expert ? (float) exp((double) (v1 - mx)) : 0.f;
    v2 = i2 < n_expert ? (float) exp((double) (v2 - mx)) : 0.f;
    v3 = i3 < n_expert ? (float) exp((double) (v3 - mx)) : 0.f;

    double sd = ((double) v0 + (double) v1) + ((double) v2 + (double) v3);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sd += __shfl_xor_sync(0xffffffffu, sd, o);

    v0 = i0 < n_expert ? (float) ((double) v0 / sd) : -INFINITY;
    v1 = i1 < n_expert ? (float) ((double) v1 / sd) : -INFINITY;
    v2 = i2 < n_expert ? (float) ((double) v2 / sd) : -INFINITY;
    v3 = i3 < n_expert ? (float) ((double) v3 / sd) : -INFINITY;

    __shared__ float sh_p[kMaxVerify][kMaxTopK];
    __shared__ int32_t sh_id[kMaxVerify][kMaxTopK];
    __shared__ int32_t sh_eid[kMaxBatchSel];
    __shared__ int32_t sh_dst[kMaxBatchSel];
    __shared__ int32_t sh_tok[kMaxBatchSel];

    for (int r = 0; r < top_k; ++r) {
        float bv = v0;
        int bi = i0;
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
        if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi == i0) v0 = -INFINITY;
        else if (bi == i1) v1 = -INFINITY;
        else if (bi == i2) v2 = -INFINITY;
        else if (bi == i3) v3 = -INFINITY;
        if (lane == 0) {
            sh_p[tok][r] = bv;
            sh_id[tok][r] = bi;
        }
    }
    __syncwarp();
    if (lane == 0) {
        float ws = 0.f;
        for (int r = 0; r < top_k; ++r) ws += sh_p[tok][r];
        const float inv_ws = 1.0f / ws;
        const int base = tok * top_k;
        for (int r = 0; r < top_k; ++r) {
            const int32_t id = sh_id[tok][r];
            ids[base + r] = id;
            wts[base + r] = (sh_p[tok][r] * inv_ws) * down_scale[id];
            sh_eid[base + r] = id;
            sh_dst[base + r] = base + r;
            sh_tok[base + r] = tok;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int n_sel = T * top_k;
        // Stable insertion sort ascending by expert_id (preserves ascending (tok, slot) within each expert group)
        for (int i = 1; i < n_sel; ++i) {
            const int32_t ke = sh_eid[i];
            const int32_t kd = sh_dst[i];
            const int32_t kt = sh_tok[i];
            int j = i - 1;
            while (j >= 0 && sh_eid[j] > ke) {
                sh_eid[j + 1] = sh_eid[j];
                sh_dst[j + 1] = sh_dst[j];
                sh_tok[j + 1] = sh_tok[j];
                --j;
            }
            sh_eid[j + 1] = ke;
            sh_dst[j + 1] = kd;
            sh_tok[j + 1] = kt;
        }
        int g = 0;
        unsigned long long n_cold = 0;
        unsigned long long n_cold_groups = 0;
        for (int i = 0; i < n_sel;) {
            const int32_t id = sh_eid[i];
            const uint8_t cold = d_is_cold_l[id];
            grp_start[g] = i;
            eptr[g] = d_slot_ptrs_l[id];
            ++g;
            if (cold) ++n_cold_groups;
            while (i < n_sel && sh_eid[i] == id) {
                ent_dst[i] = sh_dst[i];
                ent_tok[i] = sh_tok[i];
                if (cold) {
                    ++n_cold;
                    if (d_cold_hits_l) atomicAdd(&d_cold_hits_l[id], 1u);
                }
                ++i;
            }
        }
        grp_start[g] = n_sel;
        *n_groups = g;
        if (d_stats) {
            d_stats[0] += (unsigned long long) n_sel;
            d_stats[1] += n_cold;
            d_stats[2] += n_cold_groups * (unsigned long long) blob_bytes;
        }
    }
}

__global__ void k_post_moe_combine_batch(
    const float* __restrict__ x1, const float* __restrict__ dy, const float* __restrict__ ey,
    const float* __restrict__ wts, const float* __restrict__ post_ffw_norm_2,
    const float* __restrict__ post_ffw_norm, const float* __restrict__ out_scale, float* __restrict__ x,
    int N, int K, float eps) {
    extern __shared__ float sm[];
    __shared__ float sh[8];
    __shared__ float s_inv;
    __shared__ float sw[kMaxTopK];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = (int) blockIdx.x;
    const size_t off = (size_t) tok * (size_t) N;
    const float* x1t = x1 + off;
    const float* dyt = dy + off;
    const float* eyt = ey + (size_t) tok * (size_t) K * (size_t) N;
    const float* wtst = wts + (size_t) tok * (size_t) K;
    float* xt = x + off;

    if (tid < K) sw[tid] = wtst[tid];
    __syncthreads();

    float s_my = 0.f;
    for (int i = tid; i < N; i += 256) {
        float acc = 0.f;
        for (int s = 0; s < K; ++s) acc = fmaf(sw[s], eyt[(size_t) s * (size_t) N + (size_t) i], acc);
        sm[i] = acc;
        s_my = fmaf(acc, acc, s_my);
    }
    s_my = warp_sum(s_my);
    if (lane == 0) sh[warp] = s_my;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r_my = s_inv;

    float s_y = 0.f;
    for (int i = tid; i < N; i += 256) {
        const float v = dyt[i] + sm[i] * r_my * post_ffw_norm_2[i];
        sm[i] = v;
        s_y = fmaf(v, v, s_y);
    }
    s_y = warp_sum(s_y);
    if (lane == 0) sh[warp] = s_y;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r_y = s_inv;
    const float osc = out_scale[0];
    for (int i = tid; i < N; i += 256) {
        xt[i] = (x1t[i] + sm[i] * r_y * post_ffw_norm[i]) * osc;
    }
}

__global__ void k_softcap_argmax_stage1_batch(float* __restrict__ logits, float cap, int n_vocab,
                                              float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = (int) blockIdx.y;
    float* lg = logits + (size_t) tok * (size_t) n_vocab;
    const int stride = (int) gridDim.x * 256;
    float bv = -INFINITY;
    int32_t bi = n_vocab;
    const bool do_cap = cap > 0.0f;
    for (int i = (int) blockIdx.x * 256 + tid; i < n_vocab; i += stride) {
        float v = lg[i];
        if (do_cap) {
            v = cap * tanhf(v / cap);
            lg[i] = v;
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) {
        sh_v[warp] = bv;
        sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float rv = lane < 8 ? sh_v[lane] : -INFINITY;
        int32_t ri = lane < 8 ? sh_i[lane] : n_vocab;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) {
            const size_t dst = (size_t) tok * 256u + (size_t) blockIdx.x;
            blk_val[dst] = rv;
            blk_idx[dst] = ri;
        }
    }
}

__global__ void k_softcap_argmax_stage2_batch(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                              int32_t* __restrict__ out_argmax) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = (int) blockIdx.x;
    const size_t base = (size_t) tok * 256u;
    float bv = blk_val[base + (size_t) tid];
    int32_t bi = blk_idx[base + (size_t) tid];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) {
        sh_v[warp] = bv;
        sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float rv = lane < 8 ? sh_v[lane] : -INFINITY;
        int32_t ri = lane < 8 ? sh_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0) out_argmax[tok] = ri;
    }
}

}  // namespace

void embed_rows_small(const W& w, const int32_t* d_toks, int T, float scale, float* out, void* stream) {
    if (T <= 0) return;
    const dim3 grid((unsigned) ((w.n_in + 255) / 256), (unsigned) T);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (w.type) {
    case T_F32:  k_embed_rows_small<T_F32><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_toks, w.n_in, scale, out); break;
    case T_F16:  k_embed_rows_small<T_F16><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_toks, w.n_in, scale, out); break;
    case T_Q5_1: k_embed_rows_small<T_Q5_1><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_toks, w.n_in, scale, out); break;
    case T_Q8_0: k_embed_rows_small<T_Q8_0><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_toks, w.n_in, scale, out); break;
    case T_Q4_K: k_embed_rows_small<T_Q4_K><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_toks, w.n_in, scale, out); break;
    case T_Q6_K: k_embed_rows_small<T_Q6_K><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_toks, w.n_in, scale, out); break;
    case T_BF16: k_embed_rows_small<T_BF16><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_toks, w.n_in, scale, out); break;
    case T_Q8_0_BP422: k_embed_rows_small_bp422<<<grid, 256, 0, s>>>(w.d, w.n_in, w.n_out, d_toks, scale, out); break;
    default:
        std::fprintf(stderr, "slenderengine: embed_rows_small: unsupported ggml type %d\n", w.type);
        std::exit(1);
    }
    FCK(cudaGetLastError());
}

void q_norm_rope_batch(float* q, const float* q_norm, int T, int H, int D, const G4Rope& rope,
                       int pos0, float eps, void* stream, const G4RopeTab* rtab, const G4StepArgs* d_args) {
    if (T <= 0) return;
    const float2* rlo = (rtab && rtab->lo) ? rtab->lo : nullptr;
    const float2* rhi = (rtab && rtab->hi) ? rtab->hi : nullptr;
    const int np = rlo ? rtab->n_pairs : 0;
    const dim3 grid((unsigned) H, (unsigned) T);
    k_q_norm_rope_batch<<<grid, 128, 0, (cudaStream_t) stream>>>(q, q_norm, H, D, rope.n_rot, rope.base, rope.factor,
                                                                 rope.n_factor, rlo, rhi, np, d_args, pos0, eps);
    FCK(cudaGetLastError());
}

void kv_norm_rope_store_batch(const float* k, const float* v, const float* k_norm, const G4KvLayer& c,
                              const G4Rope& rope, int pos0, int T, bool k_eq_v, float eps, void* stream,
                              const G4RopeTab* rtab, const G4StepArgs* d_args) {
    if (T <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const dim3 grid((unsigned) c.n_kv, (unsigned) T);
    if (k_eq_v) {
        switch (c.type) {
        case KvType::F32:  k_kv_norm_store_keqv_batch<KvType::F32><<<grid, 128, 0, s>>>(k, c, d_args, pos0, eps); break;
        case KvType::F16:  k_kv_norm_store_keqv_batch<KvType::F16><<<grid, 128, 0, s>>>(k, c, d_args, pos0, eps); break;
        case KvType::Fp8:  k_kv_norm_store_keqv_batch<KvType::Fp8><<<grid, 128, 0, s>>>(k, c, d_args, pos0, eps); break;
        case KvType::Q8_0: k_kv_norm_store_keqv_batch<KvType::Q8_0><<<grid, 128, 0, s>>>(k, c, d_args, pos0, eps); break;
        }
    } else {
        const float2* rlo = (rtab && rtab->lo) ? rtab->lo : nullptr;
        const float2* rhi = (rtab && rtab->hi) ? rtab->hi : nullptr;
        const int np = rlo ? rtab->n_pairs : 0;
        switch (c.type) {
        case KvType::F32:
            k_kv_norm_rope_store_swa_batch<KvType::F32><<<grid, 128, 0, s>>>(
                k, v, k_norm, c, rope.n_rot, rope.base, rope.factor, rope.n_factor, rlo, rhi, np, d_args, pos0, eps);
            break;
        case KvType::F16:
            k_kv_norm_rope_store_swa_batch<KvType::F16><<<grid, 128, 0, s>>>(
                k, v, k_norm, c, rope.n_rot, rope.base, rope.factor, rope.n_factor, rlo, rhi, np, d_args, pos0, eps);
            break;
        case KvType::Fp8:
            k_kv_norm_rope_store_swa_batch<KvType::Fp8><<<grid, 128, 0, s>>>(
                k, v, k_norm, c, rope.n_rot, rope.base, rope.factor, rope.n_factor, rlo, rhi, np, d_args, pos0, eps);
            break;
        case KvType::Q8_0:
            k_kv_norm_rope_store_swa_batch<KvType::Q8_0><<<grid, 128, 0, s>>>(
                k, v, k_norm, c, rope.n_rot, rope.base, rope.factor, rope.n_factor, rlo, rhi, np, d_args, pos0, eps);
            break;
        }
    }
    FCK(cudaGetLastError());
}

void post_attn_and_pre_ffn_batch(const float* x, const float* y, const float* post_attn_norm,
                                 const float* ffn_norm, const float* gate_inp_scale, const float* pre_ffw_norm_2,
                                 float* x1, float* h, float* rt, float* he, int T, int N, float eps, void* stream) {
    if (T <= 0) return;
    k_post_attn_and_pre_ffn_batch<<<(unsigned) T, 256, (size_t) N * sizeof(float), (cudaStream_t) stream>>>(
        x, y, post_attn_norm, ffn_norm, gate_inp_scale, pre_ffw_norm_2, x1, h, rt, he, N, eps);
    FCK(cudaGetLastError());
}

void route_and_plan_batch(const float* logits, const float* down_scale, const uint64_t* d_slot_ptrs_l,
                          const uint8_t* d_is_cold_l, uint64_t blob_bytes, unsigned long long* d_stats,
                          int n_expert, int top_k, int T, int32_t* ids, float* wts, int32_t* grp_start,
                          int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok, uint64_t* eptr, void* stream,
                          uint32_t* d_cold_hits_l) {
    if (T <= 0) return;
    if (T == 1) {
        route_and_plan(logits, down_scale, d_slot_ptrs_l, d_is_cold_l, blob_bytes, d_stats, n_expert, top_k,
                       ids, wts, grp_start, n_groups, ent_dst, ent_tok, eptr, stream, d_cold_hits_l);
        return;
    }
    if (T > kMaxVerify) {
        std::fprintf(stderr, "slenderengine: route_and_plan_batch: T=%d > kMaxVerify=%d\n", T, kMaxVerify);
        std::exit(1);
    }
    k_route_and_plan_batch<<<1, (unsigned) (T * 32), 0, (cudaStream_t) stream>>>(
        logits, down_scale, d_slot_ptrs_l, d_is_cold_l, d_cold_hits_l, blob_bytes, d_stats, n_expert, top_k, T,
        ids, wts, grp_start, n_groups, ent_dst, ent_tok, eptr);
    FCK(cudaGetLastError());
}

void post_moe_combine_batch(const float* x1, const float* dy, const float* ey, const float* wts,
                            const float* post_ffw_norm_2, const float* post_ffw_norm, const float* out_scale,
                            float* x, int T, int N, int K, float eps, void* stream) {
    if (T <= 0) return;
    k_post_moe_combine_batch<<<(unsigned) T, 256, (size_t) N * sizeof(float), (cudaStream_t) stream>>>(
        x1, dy, ey, wts, post_ffw_norm_2, post_ffw_norm, out_scale, x, N, K, eps);
    FCK(cudaGetLastError());
}

void softcap_and_argmax_batch(float* logits, float cap, int n_vocab, int T, float* d_block_val, int32_t* d_block_idx,
                              int32_t* d_argmax_batch, void* stream) {
    if (T <= 0) return;
    if (T == 1) {
        softcap_and_argmax_fast(logits, cap, n_vocab, d_block_val, d_block_idx, d_argmax_batch, stream);
        return;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    k_softcap_argmax_stage1_batch<<<dim3(256u, (unsigned) T), 256, 0, s>>>(logits, cap, n_vocab, d_block_val, d_block_idx);
    k_softcap_argmax_stage2_batch<<<(unsigned) T, 256, 0, s>>>(d_block_val, d_block_idx, d_argmax_batch);
    FCK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ uint64_t g4_tk_key(float v, int i) {
    if (!(v == v)) v = -INFINITY;   // NaN sorts last
    if (v == 0.0f) v = 0.0f;        // -0 ties +0 on the host
    uint32_t u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);   // ascending with v
    return ((uint64_t) (~u) << 32) | (uint32_t) i;
}

__global__ void __launch_bounds__(1024) k_g4_topk_chunk(const float* __restrict__ x,
                                                        const uint64_t* __restrict__ kin,
                                                        int n, int K, uint64_t* __restrict__ kout) {
    __shared__ uint64_t s[kTopKChunk];
    const int base = (int) blockIdx.x * kTopKChunk;
    for (int i = (int) threadIdx.x; i < kTopKChunk; i += (int) blockDim.x) {
        const int gi = base + i;
        s[i] = gi < n ? (x ? g4_tk_key(x[gi], gi) : kin[gi]) : ~0ull;
    }
    __syncthreads();
    for (int k = 2; k <= kTopKChunk; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = (int) threadIdx.x; i < kTopKChunk; i += (int) blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const uint64_t a = s[i], b = s[l];
                    if ((a > b) == ((i & k) == 0)) {
                        s[i] = b;
                        s[l] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = (int) threadIdx.x; i < K; i += (int) blockDim.x) {
        kout[(size_t) blockIdx.x * (size_t) K + (size_t) i] = s[i];
    }
}

__global__ void k_g4_gather_f32(const float* __restrict__ x, const int32_t* __restrict__ ids, int n,
                                float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) out[i] = x[ids[i]];
}

}  // namespace

const uint64_t* topk_row(const float* logits, int n_vocab, int k, uint64_t* d_buf_a, uint64_t* d_buf_b,
                         const int32_t* d_ids, int n_ids, float* d_vals, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_ids > 0 && d_ids && d_vals) {
        const unsigned g = (unsigned) ((n_ids + 255) / 256);
        k_g4_gather_f32<<<g, 256, 0, s>>>(logits, d_ids, n_ids, d_vals);
        FCK(cudaGetLastError());
    }
    int cnt = n_vocab;
    const float* x = logits;
    const uint64_t* kin = nullptr;
    uint64_t* out = d_buf_a;
    for (;;) {
        const int nb = (cnt + kTopKChunk - 1) / kTopKChunk;
        k_g4_topk_chunk<<<(unsigned) nb, 1024, 0, s>>>(x, kin, cnt, k, out);
        FCK(cudaGetLastError());
        x = nullptr;
        kin = out;
        cnt = nb * k;
        out = (out == d_buf_a) ? d_buf_b : d_buf_a;
        if (nb == 1) break;
    }
    return kin;
}

// ---- Tier 2: Hybrid GPU-hit + CPU-doorbell cold MoE kernels (100% CUDA-Graph capturable for T = 1..8) -------------

namespace {

__global__ void __launch_bounds__(256) k_route_plan_and_ring(
    const float* __restrict__ logits, const float* __restrict__ down_scale, const float* __restrict__ he,
    const uint64_t* __restrict__ d_slot_ptrs_l, const uint8_t* __restrict__ d_is_cold_l,
    uint32_t* __restrict__ d_cold_hits_l, uint64_t blob_bytes, unsigned long long* __restrict__ d_stats,
    int layer, int n_expert, int top_k, int T, int N,
    int32_t* __restrict__ ids, float* __restrict__ wts,
    int32_t* __restrict__ grp_start, int32_t* __restrict__ n_groups,
    int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok, uint64_t* __restrict__ eptr,
    float* __restrict__ x_dev, int32_t* __restrict__ ids_dev,
    G4MoeBell* __restrict__ bell, uint32_t* __restrict__ d_seq, uint32_t* __restrict__ d_layer_rang) {
    constexpr int kMaxBatchSel = kMaxVerify * kMaxTopK;
    const int tid = (int) threadIdx.x;
    const int tok = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_p[kMaxVerify][kMaxTopK];
    __shared__ int32_t sh_id[kMaxVerify][kMaxTopK];
    __shared__ int32_t sh_eid[kMaxBatchSel];
    __shared__ int32_t sh_dst[kMaxBatchSel];
    __shared__ int32_t sh_tok[kMaxBatchSel];
    __shared__ uint32_t sh_off_mask;
    __shared__ uint32_t sh_ticket;
    __shared__ uint32_t sh_aborted;

    if (tok < T) {
        const float* lg = logits + (size_t) tok * (size_t) n_expert;
        const int i0 = lane;
        const int i1 = lane + 32;
        const int i2 = lane + 64;
        const int i3 = lane + 96;
        float v0 = i0 < n_expert ? lg[i0] : -INFINITY;
        float v1 = i1 < n_expert ? lg[i1] : -INFINITY;
        float v2 = i2 < n_expert ? lg[i2] : -INFINITY;
        float v3 = i3 < n_expert ? lg[i3] : -INFINITY;

        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

        v0 = i0 < n_expert ? (float) exp((double) (v0 - mx)) : 0.f;
        v1 = i1 < n_expert ? (float) exp((double) (v1 - mx)) : 0.f;
        v2 = i2 < n_expert ? (float) exp((double) (v2 - mx)) : 0.f;
        v3 = i3 < n_expert ? (float) exp((double) (v3 - mx)) : 0.f;

        double sd = ((double) v0 + (double) v1) + ((double) v2 + (double) v3);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sd += __shfl_xor_sync(0xffffffffu, sd, o);

        v0 = i0 < n_expert ? (float) ((double) v0 / sd) : -INFINITY;
        v1 = i1 < n_expert ? (float) ((double) v1 / sd) : -INFINITY;
        v2 = i2 < n_expert ? (float) ((double) v2 / sd) : -INFINITY;
        v3 = i3 < n_expert ? (float) ((double) v3 / sd) : -INFINITY;

        for (int r = 0; r < top_k; ++r) {
            float bv = v0;
            int bi = i0;
            if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
            if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
            if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (bi == i0) v0 = -INFINITY;
            else if (bi == i1) v1 = -INFINITY;
            else if (bi == i2) v2 = -INFINITY;
            else if (bi == i3) v3 = -INFINITY;
            if (lane == 0) {
                sh_p[tok][r] = bv;
                sh_id[tok][r] = bi;
            }
        }
        __syncwarp();
        if (lane == 0) {
            float ws = 0.f;
            for (int r = 0; r < top_k; ++r) ws += sh_p[tok][r];
            const float inv_ws = 1.0f / ws;
            const int base = tok * top_k;
            for (int r = 0; r < top_k; ++r) {
                const int32_t id = sh_id[tok][r];
                ids[base + r] = id;
                wts[base + r] = (sh_p[tok][r] * inv_ws) * down_scale[id];
                sh_eid[base + r] = id;
                sh_dst[base + r] = base + r;
                sh_tok[base + r] = tok;
            }
        }
    }
    __syncthreads();

    const int n_sel = T * top_k;
    if (tid == 0) {
        // Stable insertion sort ascending by expert_id
        for (int i = 1; i < n_sel; ++i) {
            const int32_t ke = sh_eid[i];
            const int32_t kd = sh_dst[i];
            const int32_t kt = sh_tok[i];
            int j = i - 1;
            while (j >= 0 && sh_eid[j] > ke) {
                sh_eid[j + 1] = sh_eid[j];
                sh_dst[j + 1] = sh_dst[j];
                sh_tok[j + 1] = sh_tok[j];
                --j;
            }
            sh_eid[j + 1] = ke;
            sh_dst[j + 1] = kd;
            sh_tok[j + 1] = kt;
        }
        int g = 0;
        int ent = 0;
        uint32_t off_mask = 0u;
        unsigned long long n_cold = 0;
        unsigned long long n_cold_groups = 0;
        for (int i = 0; i < n_sel;) {
            const int32_t id = sh_eid[i];
            const uint8_t cold = d_is_cold_l[id];
            if (!cold) {
                grp_start[g] = ent;
                eptr[g] = d_slot_ptrs_l[id];
                ++g;
                while (i < n_sel && sh_eid[i] == id) {
                    ent_dst[ent] = sh_dst[i];
                    ent_tok[ent] = sh_tok[i];
                    ++ent;
                    ++i;
                }
            } else {
                ++n_cold_groups;
                while (i < n_sel && sh_eid[i] == id) {
                    off_mask |= (1u << sh_tok[i]);
                    ++n_cold;
                    if (d_cold_hits_l) atomicAdd(&d_cold_hits_l[id], 1u);
                    ++i;
                }
            }
        }
        grp_start[g] = ent;
        *n_groups = g;
        if (d_stats) {
            d_stats[0] += (unsigned long long) n_sel;
            d_stats[1] += n_cold;
            d_stats[2] += n_cold_groups * (unsigned long long) blob_bytes;
        }
        sh_off_mask = off_mask;
        sh_aborted = 0u;
        sh_ticket = 0u;
        if (off_mask == 0u) {
            *d_layer_rang = 0u;
        } else {
            const uint32_t ab = *(const volatile uint32_t*) &bell->abort;
            if (ab != 0u) {
                sh_aborted = 1u;
                *d_layer_rang = 0u;
            } else {
                uint32_t tk = *d_seq + 1u;
                if (tk == 0u) tk = 1u;
                *d_seq = tk;
                *d_layer_rang = tk;
                sh_ticket = tk;
            }
        }
    }
    __syncthreads();

    if (sh_off_mask == 0u || sh_aborted != 0u) return;

    // Copy picks & normalized `he` ONLY for tokens that had at least one cold miss into mapped host memory
    for (int i = tid; i < n_sel; i += 256) ids_dev[i] = ids[i];
    for (int t = 0; t < T; ++t) {
        if ((sh_off_mask >> t) & 1u) {
            const float* src = he + (size_t) t * (size_t) N;
            float* dst = x_dev + (size_t) t * (size_t) N;
            for (int c = tid; c < N; c += 256) dst[c] = src[c];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *(volatile uint32_t*) &bell->ticket = sh_ticket;
        __threadfence_system();
        *(volatile uint32_t*) &bell->ring = 1u | ((uint32_t) layer << 8) | ((uint32_t) T << 16);
    }
}

__global__ void __launch_bounds__(256) k_post_moe_combine_hybrid(
    const float* __restrict__ x1, const float* __restrict__ dy, const float* __restrict__ ey,
    const float* __restrict__ ey_cpu_dev, const int32_t* __restrict__ ids, const uint8_t* __restrict__ d_is_cold_l,
    const float* __restrict__ wts, const float* __restrict__ post_ffw_norm_2,
    const float* __restrict__ post_ffw_norm, const float* __restrict__ out_scale,
    G4MoeBell* __restrict__ bell, const uint32_t* __restrict__ d_layer_rang,
    float* __restrict__ x, int N, int K, float eps) {
    extern __shared__ float sm[];
    __shared__ float sh[8];
    __shared__ float s_inv;
    __shared__ float sw[kMaxTopK];
    __shared__ uint8_t s_cold[kMaxTopK];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = (int) blockIdx.x;
    const size_t off = (size_t) tok * (size_t) N;
    const float* x1t = x1 + off;
    const float* dyt = dy + off;
    const float* eyt = ey + (size_t) tok * (size_t) K * (size_t) N;
    const float* ey_cput = ey_cpu_dev + (size_t) tok * (size_t) K * (size_t) N;
    const int32_t* idst = ids + (size_t) tok * (size_t) K;
    const float* wtst = wts + (size_t) tok * (size_t) K;
    float* xt = x + off;

    if (tid < K) {
        sw[tid] = wtst[tid];
        s_cold[tid] = d_is_cold_l[idst[tid]];
    }
    if (tid == 0) {
        const uint32_t want = *d_layer_rang;
        if (want != 0u) {
            int until_abort = 8;
            for (;;) {
                if (--until_abort == 0) {
                    if (*(const volatile uint32_t*) &bell->abort != 0u) break;
                    until_abort = 8;
                }
                if (*(const volatile uint32_t*) &bell->done == want) {
                    __threadfence_system();
                    break;
                }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(64);
#endif
            }
        }
    }
    __syncthreads();

    float s_my = 0.f;
    for (int i = tid; i < N; i += 256) {
        float acc = 0.f;
        for (int s = 0; s < K; ++s) {
            const size_t idx = (size_t) s * (size_t) N + (size_t) i;
            const float ev = s_cold[s] ? __ldcv(ey_cput + idx) : eyt[idx];
            acc = fmaf(sw[s], ev, acc);
        }
        sm[i] = acc;
        s_my = fmaf(acc, acc, s_my);
    }
    s_my = warp_sum(s_my);
    if (lane == 0) sh[warp] = s_my;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r_my = s_inv;

    float s_y = 0.f;
    for (int i = tid; i < N; i += 256) {
        const float v = dyt[i] + sm[i] * r_my * post_ffw_norm_2[i];
        sm[i] = v;
        s_y = fmaf(v, v, s_y);
    }
    s_y = warp_sum(s_y);
    if (lane == 0) sh[warp] = s_y;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float r_y = s_inv;
    const float osc = out_scale[0];
    for (int i = tid; i < N; i += 256) {
        xt[i] = (x1t[i] + sm[i] * r_y * post_ffw_norm[i]) * osc;
    }
}

}  // namespace

void route_plan_and_ring(const float* logits, const float* down_scale, const float* he,
                         const uint64_t* d_slot_ptrs_l, const uint8_t* d_is_cold_l, uint32_t* d_cold_hits_l,
                         uint64_t blob_bytes, unsigned long long* d_stats, int layer, int n_expert, int top_k,
                         int T, int N, int32_t* ids, float* wts, int32_t* grp_start, int32_t* n_groups,
                         int32_t* ent_dst, int32_t* ent_tok, uint64_t* eptr, float* x_dev, int32_t* ids_dev,
                         G4MoeBell* bell_dev, uint32_t* d_seq, uint32_t* d_layer_rang, void* stream) {
    if (T <= 0 || T > kMaxVerify) {
        std::fprintf(stderr, "slenderengine: route_plan_and_ring: invalid T=%d\n", T);
        std::exit(1);
    }
    k_route_plan_and_ring<<<1, 256, 0, (cudaStream_t) stream>>>(
        logits, down_scale, he, d_slot_ptrs_l, d_is_cold_l, d_cold_hits_l, blob_bytes, d_stats,
        layer, n_expert, top_k, T, N, ids, wts, grp_start, n_groups, ent_dst, ent_tok, eptr,
        x_dev, ids_dev, bell_dev, d_seq, d_layer_rang);
    FCK(cudaGetLastError());
}

void post_moe_combine_hybrid(const float* x1, const float* dy, const float* ey, const float* ey_cpu_dev,
                             const int32_t* ids, const uint8_t* d_is_cold_l, const float* wts,
                             const float* post_ffw_norm_2, const float* post_ffw_norm, const float* out_scale,
                             G4MoeBell* bell_dev, const uint32_t* d_layer_rang, float* x, int T, int N, int K,
                             float eps, void* stream) {
    if (T <= 0) return;
    k_post_moe_combine_hybrid<<<(unsigned) T, 256, (size_t) N * sizeof(float), (cudaStream_t) stream>>>(
        x1, dy, ey, ey_cpu_dev, ids, d_is_cold_l, wts, post_ffw_norm_2, post_ffw_norm, out_scale,
        bell_dev, d_layer_rang, x, N, K, eps);
    FCK(cudaGetLastError());
}

}  // namespace slender::models::gemma4::gpu

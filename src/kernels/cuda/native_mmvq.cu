// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/dense_i8_tc.hpp"
#include "slender/kernels/dp4a.hpp"
#include "slender/kernels/q8_1_finite.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/gfx_arch.hpp"
#include "slender/core/sm75_series.hpp"
#include "slender/core/sm120_series.hpp"
#include "slender/core/dispatch_stats.hpp"
#include "slender/core/defaults_026.hpp"
#include "s26_tsum.cuh"
#if !defined(__HIPCC__)
#include "q8_1_il.cuh"
#elif !defined(SLENDER_HIP_GFX906)
#include "slender/kernels/hip_dense_gemv.hpp"
#endif
#include "slender/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <unordered_map>
#include <cstdio>
#include <vector>

namespace slender::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q2KBlock {
    uint8_t scales[16];
    uint8_t qs[64];
    half2 dm;
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q2KBlock) == 84 && alignof(Q2KBlock) == 4 && offsetof(Q2KBlock, qs) == 16 &&
              offsetof(Q2KBlock, dm) == 80);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* x_, Q81Block* y_, int n_in) {
    const float* SLENDER_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    Q81Block* SLENDER_PDL_RESTRICT y = y_;
    pdl_trigger();   // PDL (pdl.hpp): the projection after this one may start loading its weights
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_swiglu_quantize_q8_1_kernel(const float* gate_,
                                                   const float* up_,
                                                   Q81Block* y_, int n_in) {
    const float* SLENDER_PDL_RESTRICT gate = gate_;
    const float* SLENDER_PDL_RESTRICT up = up_;
    Q81Block* SLENDER_PDL_RESTRICT y = y_;
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    pdl_wait();
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606, as native_quantize_q8_1_kernel: finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
    pdl_trigger();
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = SLENDER_DP4A(v0i, u[2 * i], SLENDER_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = SLENDER_DP4A(0x01010101, u[2 * i], SLENDER_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = SLENDER_DP4A(u, qx, sumi);
        sumi = SLENDER_DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q2_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
// 16 sub-blocks of 16 elements; each 4-bit scale (low nibble) and 4-bit min (high nibble) multiplies dm.x / dm.y.
__device__ __forceinline__ float q2_k_q8_dot_impl(int v, const int* __restrict__ u,
                                                  const uint8_t* __restrict__ scales,
                                                  int scale_offset, const half2& dm2,
                                                  const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t sc = scales[scale_offset + 2 * i];
        const int dl = sc & 0x0f;
        const int ml = sc >> 4;
        const int vi = (v >> (2 * i)) & 0x03030303;
        const int dot1 = SLENDER_DP4A(vi, u[i], 0);
        const int dot2 = SLENDER_DP4A(0x01010101, u[i], 0);
        sumf_d += d8[i] * (dot1 * dl);
        sumf_m += d8[i] * (dot2 * ml);
    }
    const float2 dm2f = __half22float2(dm2);
    return dm2f.x * sumf_d - dm2f.y * sumf_m;
}

__device__ __forceinline__ float q2_k_q8_dot(const Q2KBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const int v = reinterpret_cast<const int*>(w->qs)[iqs];
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q2_k_q8_dot_impl(v, u, w->scales, scale_offset, w->dm, d8);
}

template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_k_mmvq_kernel(const Q2KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_k_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (SLENDER_DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
#if defined(SLENDER_HIP_GFX906)
    // AMD: llama.cpp's HIP lookup (see iq_kernels.cu get_int_from_table_16): 4 v_perm_b32 per 8 values
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
#else
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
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

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = SLENDER_DP4A(v.x, u0, sumi);
        sumi = SLENDER_DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = SLENDER_DP4A(v1i, u[2 * i + 1], SLENDER_DP4A(v0i, u[2 * i], 0));
        const int dot2 = SLENDER_DP4A(0x01010101, u[2 * i + 1], SLENDER_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (SLENDER_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}
#if !defined(__HIPCC__)   // CUDA only: the native_mmvq_il_pf_kernel family below (itself CUDA only) is the only user
// q6_q8_dot_impl with the two scales already in registers (the interleaved kernels' hoisted loads, P1): the same
// expression in the same order
__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                            const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scs[i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (SLENDER_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

// P1: loads the compiler may not sink into a later branch (it moved the Q6_K scale and d loads of the hoisted group
// into the dot sections, where each one is a dependent L1 round trip); the same ld.global.nc the __restrict__ loads use
__device__ __forceinline__ int ldg_nc_u16(const void* p) { unsigned v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s8(const void* p) { int v; asm volatile("ld.global.nc.s8 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_u8(const void* p) { unsigned v; asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s32(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_b2(const void* p, int i32) {   // load_int_b2 pinned: two u16, little-endian
    const auto* x = static_cast<const uint16_t*>(p) + 2 * i32;
    return ldg_nc_u16(x) | (ldg_nc_u16(x + 1) << 16);
}
// P1: base + k * stride as one IMAD.WIDE.U32 (an asm so the front end does not share k * stride between pointers and
// turn each into a 64-bit add pair)
__device__ __forceinline__ const void* madw(const void* base, int k, int stride) {
    const void* r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(k), "r"(stride), "l"(base));
    return r;
}
// P2: (float) p for |p| < 2^22 as an add on the FMA pipe instead of the quarter-rate I2F: p + 1.5 * 2^23
// as float bits is exactly 1.5 * 2^23 + p (unit ulp), and the subtraction is exact (Sterbenz), so the value is the
// conversion's, +0 included
__device__ __forceinline__ float i2f_small(int p_plus_magic) { return __int_as_float(p_plus_magic) - 12582912.0f; }
constexpr int kI2fMagic = 0x4B400000;
// P2: __vsubss4(x, 0x20202020) for bytes of x in [0, 63] (Q6_K's codes, so nothing saturates): x | 0x80 is x + 0x80 per
// byte, minus 0x20 never borrows (0x60..0x9f), and the xor takes the 0x80 back: the same int8 bytes, 2 instructions
// instead of ptxas's 8 for the saturating subtract sm_80 lacks
__device__ __forceinline__ int sub32_bytes(int x) { return (x + 0x60606060) ^ 0x80808080; }
// q6_q8_dot_sc with P2's integer forms: the dp4a inputs are the same 32-bit values, (dp * sc) the same int, and
// i2f_small its exact float (|dp * sc| <= 4 * 32 * 127 * 128 = 2.1M < 2^22), so every FFMA sees the bits q6_q8_dot_impl's does
__device__ __forceinline__ float q6_q8_dot_fast(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = sub32_bytes(vil | vih);
        sumf += d8[i] * i2f_small(SLENDER_DP4A(vi, u[i], 0) * scs[i] + kI2fMagic);
    }
    return d * sumf;
}
#endif  // !__HIPCC__

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = SLENDER_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = SLENDER_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = SLENDER_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = SLENDER_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = SLENDER_DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = SLENDER_DP4A(v.x, q8[i], sumi);
        sumi = SLENDER_DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
// Columns one launch takes: 8, the 0.2.7 limit, or 16 where windows are wide (window_limits.hpp: the cases 9..16 are
// compiled only then, so an engine built with SLENDER_WINDOW_MAX_T=8 has exactly the kernels it had).  A window has one
// column per row.  The wide launches read every weight once for all their columns; running 16 columns as two 8-column
// passes (native_mmvq below does it for more than MAX_NCOLS) reads the dense weights twice and measured slower than 8 rows.
constexpr int MAX_NCOLS = SLENDER_VERIFY_MAX_T > 16 ? 16 : (SLENDER_VERIFY_MAX_T > 8 ? SLENDER_VERIFY_MAX_T : 8);

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    [[maybe_unused]] static constexpr int TYPE = 13;   // ggml type
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    [[maybe_unused]] static constexpr int TYPE = 12;   // ggml type
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = SLENDER_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = SLENDER_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q2KTraits {
    using Block = Q2KBlock;
    [[maybe_unused]] static constexpr int TYPE = 10;   // ggml type
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int v; half2 dm; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.v = reinterpret_cast<const int*>(w->qs)[iqs];
        r.dm = w->dm;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q2_k_q8_dot_impl(r.v, u, r.scales, r.scale_offset, r.dm, d8);
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    [[maybe_unused]] static constexpr int TYPE = 11;   // ggml type
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    [[maybe_unused]] static constexpr int TYPE = 14;   // ggml type
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    [[maybe_unused]] static constexpr int TYPE = 23;   // ggml type
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = SLENDER_DP4A(r.v[j].x, u0, sumi);
            sumi = SLENDER_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` decodes the two 32-bit weight chunks and block scale once per (row, block),
// and `apply` runs the exact same SLENDER_DP4A and scale arithmetic per activation column as `small_q8_dot`.
template<typename Weight, int Qi>
struct SmallTraits;

template<>
struct SmallTraits<Q40Block, 4> {
    using Block = Q40Block;
    [[maybe_unused]] static constexpr int TYPE = 2;   // ggml type
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = (v >> 0) & 0x0f0f0f0f;
            r.vi1[i] = (v >> 4) & 0x0f0f0f0f;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = SLENDER_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = SLENDER_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 4 * ds.y);
    }
};

template<>
struct SmallTraits<Q50Block, 4> {
    using Block = Q50Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        const int qh = load_int_b2(w->qh, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl = load_int_b2(w->qs, iqs + i);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0f0f0f0f;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi0[i] = vi0;
            int vi1 = (vl >> 4) & 0x0f0f0f0f;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi1[i] = vi1;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = SLENDER_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = SLENDER_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 8 * ds.y);
    }
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    [[maybe_unused]] static constexpr int TYPE = 8;   // ggml type
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = SLENDER_DP4A(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};

template<>
struct SmallTraits<IQ4NLBlock, 4> {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int2 v[2]; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = SLENDER_DP4A(r.v[i].x, q8[i], sumi);
            sumi = SLENDER_DP4A(r.v[i].y, q8[i + 4], sumi);
        }
        const float d = r.dw * __low2float(x->ds);
        return d * sumi;
    }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // until the upstream layout is timed on an idle GPU (plan rule: default only what is measured)
// B6 SLENDER_B6_MMVQ_ROWS (lab, default 0 = off): see native_mmvq_set_b6_rows
// read at first use (not at load): a per-architecture default set at start (nv_defaults.hpp) must be seen
int g_b6_rows = -1;
int b6_rows_mode() { if (g_b6_rows < 0) { const char* v = std::getenv("SLENDER_B6_MMVQ_ROWS"); g_b6_rows = v ? std::atoi(v) : 0; } return g_b6_rows; }

// S26 SLENDER_TSUM=1 (TS): warp 0's NCOLS x ROWS sums as one transposed butterfly (s26_tsum.cuh), bitwise the same
static bool s26_tsum_on() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_TSUM"); return v && v[0] == '1'; }();
    return on;
}

// S26 SLENDER_LFUSE (PAIR): blocks n_out.. compute the same rows of w2 into y2 (two matrices of one shape on one
// input in one launch; each output's code is the single matrix's)
template<typename F, int NCOLS, int NW, int ROWS, bool TS = false, bool PAIR = false>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w, const Q81Block* x_, float* y_,
                                         int n_in, int n_out,
                                         const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    const Q81Block* SLENDER_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* SLENDER_PDL_RESTRICT y = y_;
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        if (bxi >= n_out / ROWS) { bxi -= n_out / ROWS; w = w2; y = y2; }
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    int kbx = tid / F::T;
    if constexpr (kPdlPrefetch) {
        // PDL (pdl.hpp): the first block's weights are loaded before waiting for the activations, then that block
        // is applied exactly as the loop below would apply it (the same rows, columns and order)
        typename F::W w0[ROWS];
        const int kqs = F::kqs(tid);
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (row0 + i < n_out) w0[i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
        }
        pdl_trigger();
        pdl_wait();
        if (kbx < blocks_per_row) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if (row0 + i < n_out) {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        tmp[j][i] += F::apply(w0[i], x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
        kbx += BPI;
    }
    for (; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    if constexpr (TS) {
        constexpr int V = NCOLS * ROWS, P = s26ts::pow2_ceil(V);
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
                v[j * ROWS + i] = tmp[j][i];
            }
#pragma unroll
        for (int k = V; k < P; ++k) v[k] = 0.0f;
        const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
        const int k = s26ts::tsum_token<P>(int(threadIdx.x));
        const int j = k / ROWS, i = k % ROWS;
        if (int(threadIdx.x) == s26ts::tsum_lane<P>(k) && k < V && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        return;
    } else {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
                tmp[j][i] = warp_sum(tmp[j][i]);
                if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
            }
        }
    }
}

// SLENDER_MMVQ_WIDE_COLS (default ON = 1): single-pass ncols = 9..16 kernels (0-ULP bit-exact, 0-spill),
// eliminating the 2x dense weight re-read on T = 9..16 batch windows (C=8 +MTP). Set =0 to revert to 8-col chunking.
bool mmvq_wide_cols_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MMVQ_WIDE_COLS");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

// Single-pass ncols = 9..MAX_NC (1 row/CTA, NW=WARPS=4) exact multi-column MMVQ:
// loads each quantized weight block ONCE and streams activations per column so register count stays low (0 spills)
// across sm_70..sm_120 and HIP while matching ncols = 1 bit-for-bit (0-ULP).
template<typename F, int MAX_NC>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_mmvq_multi_wide_kernel(const typename F::Block* __restrict__ w, const Q81Block* x_, float* y_,
                                              int n_in, int n_out, int ncols) {
    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT y = y_;
    constexpr int BPI = F::BPI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = int(blockIdx.x);
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    float tmp[MAX_NC] = {};
    int kbx = tid / F::T;
    if constexpr (kPdlPrefetch) {
        typename F::W w0{};
        const int kqs = F::kqs(tid);
        if (kbx < blocks_per_row) {
            w0 = F::load(w + std::size_t(row0) * blocks_per_row + kbx, kqs);
        }
        pdl_trigger();
        pdl_wait();
        if (kbx < blocks_per_row) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int j = 0; j < MAX_NC; ++j) {
                if (j < ncols) tmp[j] += F::apply(w0, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
        kbx += BPI;
    }
    for (; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
        const std::size_t block = std::size_t(row0) * blocks_per_row + kbx;
        const typename F::W wv = F::load(w + block, kqs);
#pragma unroll
        for (int j = 0; j < MAX_NC; ++j) {
            if (j < ncols) tmp[j] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
        }
    }
    __shared__ float partial[WARPS - 1][MAX_NC][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < MAX_NC; ++j) {
            if (j < ncols) partial[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < MAX_NC; ++j) {
        if (j < ncols) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[l][j][threadIdx.x];
            tmp[j] = warp_sum(tmp[j]);
            if (threadIdx.x == 0) y[std::size_t(j) * n_out + row0] = tmp[j];
        }
    }
}

// MODEL-UPDATE: the dense Q8_0 projections of Unsloth's files (all of attention, SSM and the shared expert are Q8_0
// there) take one row per block where that was measured faster - the same per-row sums and reduction as two rows per
// block (each row its own partials), so every output is the same bits.  q8_gemv_bench, 2-4 columns:
//   gfx1201 (R9700): n_in <= 4096 with n_out >= 4096 (qkv 2560->10240 73-79% -> 83-84% of the 644 GB/s, gate 2560->6144
//     51-68% -> 76-78%, q 2560->12288 74-80% -> 85-86%); 6144->2560 is slower there (79% -> 55-59%) and keeps two rows.
//   sm_80+/sm_86 (RTX A4000 / 3090): every n_out >= 2048 (+1-4% at 2-4 columns, 6144->2560 at 6 columns 70% -> 76%).
//   sm_89 / sm_120 (Ada / Blackwell): every shape the one-row kernel exists for (n_in / 32 >= BPI) by default unless
//     SLENDER_Q80_ROWS1=0, giving higher SM fill on smaller Q8_0 GDN/QSA/shared-expert projections (n_out < 2048).
// SLENDER_Q80_ROWS1=1 forces one-row Q8_0 on any device; SLENDER_NO_MMVQ_ROWS2=1 forces one row everywhere; =0 keeps two.
int dev_class() {   // 1 = gfx12, 2 = sm_80+ (non-89/120), 3 = sm_89 / sm_120, 0 = the rest; per device
    static int cls[64];   // 0 unknown, else class + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (cls[dev] == 0) {
        int c = 0;
#if defined(__HIPCC__)
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && slender::kernels::gfx_arch_is_gfx12(p.gcnArchName)) c = 1;
#else
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            major = slender::cc_major_of(major);
            minor = slender::cc_minor_of(minor);
            if ((major == 8 && minor == 9) || (major == 12 && minor == 0)) c = 3;
            else if (major >= 8) c = 2;
        }
#endif
        (void) cudaGetLastError();
        cls[dev] = c + 1;
    }
    return cls[dev] - 1;
}
template<typename F>
bool q8_0_rows1(int n_in, int n_out) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        (void) n_in; (void) n_out;
        return false;
    } else {
        static const int env = [] {
            const char* v = std::getenv("SLENDER_NO_MMVQ_ROWS2");
            return v == nullptr || v[0] == '\0' ? -1 : v[0] != '0';
        }();
        if (env == 0) return false;
        static const int q80_env = [] {
            const char* v = std::getenv("SLENDER_Q80_ROWS1");
            return v == nullptr || v[0] == '\0' ? -1 : (v[0] != '0' ? 1 : 0);
        }();
        if (q80_env == 1) return true;
        const int c = dev_class();
        if (c == 3) return q80_env != 0;   // sm_89 and sm_120: default ON unless SLENDER_Q80_ROWS1=0
        return (c == 1 && n_in <= 4096 && n_out >= 4096) || (c == 2 && n_out >= 2048);
    }
}

// ---- B6 SLENDER_B6_MMVQ_ROWS (lab, opt-in): the exact multi-column layout with each column's activation fragment
// loaded ONCE per weight block and reused across ROWS rows of the block (the default kernel reloads it for every row
// it applies it to, and the K-quant scales once per column).  A thread keeps the same blocks (kbx = tid / T, stride
// BPI with WARPS warps), each (row, column) sum adds the same per-block values in the same order, and the cross-warp
// and warp reductions are the default kernel's: every output is bitwise the default exact layout's, so bitwise a
// single-column call.  Only the formats with a B6X below; the others keep the default kernel.
template<typename F> struct B6X { static constexpr bool ok = false; };
template<> struct B6X<Q6KTraits> {
    static constexpr bool ok = true;
    struct X { int u[2]; float d8[2]; };
    struct W { int vl, vh, sc[2]; float d; };
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
        const int off = 4 * (iqs / 16) + (iqs % 16) / 8;   // Q6KTraits::load's bq8_offset
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.u[i] = reinterpret_cast<const int*>(x[off + 2 * i].qs)[iqs % 8];
            r.d8[i] = __low2float(x[off + 2 * i].ds);
        }
        return r;
    }
    __device__ static W wload(const Q6KBlock* __restrict__ w, int iqs) {
        const Q6KTraits::W t = Q6KTraits::load(w, iqs);
        W r;
        r.vl = t.vl;
        r.vh = t.vh;
        r.sc[0] = t.scales[0];
        r.sc[1] = t.scales[4];
        r.d = t.d;
        return r;
    }
    __device__ static float dot(const W& w, const X& x) {   // q6_q8_dot_impl, the scales already in registers
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vil = (w.vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((w.vh >> (4 * i)) << 4) & 0x30303030;
            const int vi = __vsubss4(vil | vih, 0x20202020);
            sumf += x.d8[i] * (SLENDER_DP4A(vi, x.u[i], 0) * w.sc[i]);
        }
        return w.d * sumf;
    }
};
template<typename T, int KIND> struct B6XK {   // Q4_K (KIND 4) and Q5_K (KIND 5): the same activation fragment
    static constexpr bool ok = true;
    struct X { int u[4]; float d8[2]; };
    using W = typename T::W;
    __device__ static X xload(const Q81Block* bq8, int iqs) {
        X r;
        const int off = 2 * ((iqs / 2) / 4);   // the traits' bq8_offset
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + off + i;
            r.d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            r.u[2 * i] = q8[0];
            r.u[2 * i + 1] = q8[4];
        }
        return r;
    }
    __device__ static W wload(const typename T::Block* __restrict__ w, int iqs) { return T::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(w.aux);
        if constexpr (KIND == 4) return q4_q8_dot_impl(w.v, x.u, sc, sc + 2, w.dm, x.d8);
        else return q5_q8_dot_impl(w.vl, w.vh, x.u, sc, sc + 2, w.dm, x.d8);
    }
};
template<> struct B6X<Q4KTraits> : B6XK<Q4KTraits, 4> {};
template<> struct B6X<Q5KTraits> : B6XK<Q5KTraits, 5> {};
template<> struct B6X<IQ4XSTraits> {
    static constexpr bool ok = true;
    struct X { int u0[4], u1[4]; float dx; };
    using W = IQ4XSTraits::W;
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.u0[j] = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            r.u1[j] = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        }
        r.dx = __low2float(x[iqs / 4].ds);
        return r;
    }
    __device__ static W wload(const IQ4XSBlock* __restrict__ w, int iqs) { return IQ4XSTraits::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {   // IQ4XSTraits::apply
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = SLENDER_DP4A(w.v[j].x, x.u0[j], sumi);
            sumi = SLENDER_DP4A(w.v[j].y, x.u1[j], sumi);
        }
        sumi *= w.ls - 32;
        const float d = w.dw * x.dx;
        return d * sumi;
    }
};

template<typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void b6_mmvq_rows_kernel(const typename F::Block* __restrict__ w, const Q81Block* x_,
                                    float* y_, int n_in, int n_out) {
    using XB = B6X<F>;
    const Q81Block* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT y = y_;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    float tmp[NCOLS][ROWS] = {};
    int kbx = tid / F::T;
    if constexpr (kPdlPrefetch) {
        typename XB::W w0[ROWS];
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (row0 + i < n_out) w0[i] = XB::wload(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
        }
        pdl_wait();
        if (kbx < blocks_per_row) {
            const int kby = kbx * F::KBY;
            typename XB::X xv[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) xv[j] = XB::xload(x + std::size_t(j) * x_stride + kby, kqs);
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if (row0 + i < n_out) {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) tmp[j][i] += XB::dot(w0[i], xv[j]);
                }
            }
        }
        kbx += F::BPI;
    } else {
        pdl_wait();
    }
    for (; kbx < blocks_per_row; kbx += F::BPI) {
        const int kby = kbx * F::KBY;
        typename XB::X xv[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) xv[j] = XB::xload(x + std::size_t(j) * x_stride + kby, kqs);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const typename XB::W wv = XB::wload(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += XB::dot(wv, xv[j]);
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
    pdl_trigger();
}

// the B6 launch for a format that has a B6X: true when it ran.  g_b6_rows: 1 = 2 rows per block (the fastest on both
// cards in b6_mmvq_bench), else 2 / 4 / 8 rows.
template<typename F, int NCOLS>
bool b6_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (!B6X<F>::ok) {
        return false;
    } else {
        if (b6_rows_mode() <= 0 || !g_multi_exact || s26_tsum_on() || n_in / F::DIV < 1) return false;
        const int rows = b6_rows_mode() == 1 ? 2 : b6_rows_mode();
        const dim3 threads(WARP, WARPS);
        if (rows == 2)
            launch_pdl(b6_mmvq_rows_kernel<F, NCOLS, 2>, dim3(unsigned((n_out + 1) / 2)), threads, 0, s, w, x, y, n_in, n_out);
        else if (rows == 8)
            launch_pdl(b6_mmvq_rows_kernel<F, NCOLS, 8>, dim3(unsigned((n_out + 7) / 8)), threads, 0, s, w, x, y, n_in, n_out);
        else
            launch_pdl(b6_mmvq_rows_kernel<F, NCOLS, 4>, dim3(unsigned((n_out + 3) / 4)), threads, 0, s, w, x, y, n_in, n_out);
        return true;
    }
}

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (b6_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // SLENDER_B6_MMVQ_ROWS
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2, false, false>, dim3(blocks), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out,
                   (const typename F::Block*) nullptr, (float*) nullptr);
        return;
    }
    const dim3 threads(WARP, WARPS);
    // the PAIR arguments, unused here (launch_pdl passes every parameter)
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    // #783 PR-h (stuchapin909): two rows per block for every K, not only small K - each row keeps its own partial sums and
    // reduction, so a row's result does not depend on its neighbour; SLENDER_NO_MMVQ_ROWS2=1 keeps one row for large K
    static const bool rows1 = [] {
        const char* v = std::getenv("SLENDER_NO_MMVQ_ROWS2");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if ((rows1 || q8_0_rows1<F>(n_in, n_out)) && n_in / F::DIV >= F::BPI) {
        if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        return;
    }
    constexpr int ROWS = 2;
    const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
    if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, true, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
    else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, false, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols > 8) {
        if (g_multi_exact && mmvq_wide_cols_on() && ncols <= 16) {
            const auto* w = static_cast<const typename F::Block*>(weights);
            const auto* x = static_cast<const Q81Block*>(x_q8_1);
            const dim3 threads(WARP, WARPS);
            launch_pdl(native_mmvq_multi_wide_kernel<F, 16>, dim3(unsigned(n_out)), threads, 0, s,
                       w, x, y, n_in, n_out, ncols);
            return;
        }
        const int max_chunk = (g_multi_exact && mmvq_wide_cols_on()) ? 16 : 8;
        const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
        const auto* xb = static_cast<const uint8_t*>(x_q8_1);
        int c0 = 0;
        while (c0 < ncols) {
            int rem = ncols - c0;
            int chunk = rem > max_chunk ? (rem == max_chunk + 1 ? max_chunk - 3 : max_chunk) : rem;
            launch_multi<F>(weights, xb + std::size_t(c0) * x_col_bytes, y + std::size_t(c0) * std::size_t(n_out),
                            n_in, n_out, chunk, stream);
            c0 += chunk;
        }
        return;
    }
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= MAX_NCOLS");
    }
}

#if !defined(__HIPCC__)   // CUDA only: the HIP paths keep native_mmvq's kernels
// ============================ ncols = 2..4 from interleaved activations (fork F4, Eddoursul) ============================
//
// `native_quantize_q8_1_il` also writes the columns interleaved (native_mmvq.hpp), so one load reads the same int of
// every column. A warp takes R rows and walks their blocks in the chunks of the exact layout above - its lane l's chunk
// m is what thread 32 (m % 4) + l does in iteration m / 4 - with a sum per virtual warp, added in warp order before the
// xor tree; each weight block is decoded once (the traits' `load`) and every column takes the single-column dot's own
// expression (the same *_q8_dot_impl calls), so each value is bitwise the multi-column kernel's. K-quants read the
// block-major copy; IQ4_XS, whose lanes read the same int of consecutive blocks, the position-major one.
struct IlIQ4XS {
    using F = IQ4XSTraits;
    static constexpr bool PM = true;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        const int b = kby + iqs / 4;
        int u0[4][NC], u1[4][NC];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x.u(b, j, u0[j]);
            x.u(b, j + 4, u1[j]);
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = SLENDER_DP4A(r.v[j].x, u0[j][c], sumi);
                sumi = SLENDER_DP4A(r.v[j].y, u1[j][c], sumi);
            }
            sumi *= r.ls - 32;
            const float d = r.dw * d8[c];
            out[c] = d * sumi;
        }
    }
    // P1 (native_mmvq_il_pf_kernel): the block's bytes as loaded, the table lookup and the scale decode deferred to
    // applyr so the loads of a whole group issue before any of them is consumed; the same integers and floats as apply
    static constexpr bool HAS_PF = true;
    struct RP { const uint8_t *qs, *sl, *blk; };   // a row's blocks for this lane: its qs ints, its scales_l byte, the block
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        return {b + 8 + 4 * iqs, b + 4 + iqs / 8, b};
    }
    struct WR { int q[4]; int sl, sh, d; };
    // the pointers of block kbx (RP::at), and the loads of block kbx + dv from them (dv a compile-time offset, so the
    // group's loads share one pointer set and differ by an immediate)
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sl, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* qs = reinterpret_cast<const int*>(rp.qs + dv * S);
        WR r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.q[j] = ldg_nc_s32(qs + j);
        r.sl = ldg_nc_u8(rp.sl + dv * S);
        r.sh = ldg_nc_u16(rp.blk + dv * S + 2);
        r.d = ldg_nc_u16(rp.blk + dv * S);
        return r;
    }
    // the activations: position-major (every int of the 8 at a stride of nb), so the kernel's block pointers are not used
    __device__ static int xb(int) { return 0; }
    __device__ static int xp(int) { return 0; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& rr, const X& x, const int*, const float*, int kby, int iqs, float (&out)[NC]) {
        F::W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(rr.q[j]);
        r.ls = ((rr.sl >> (iqs & 0x04)) & 0x0f) | (((rr.sh >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(__ushort_as_half((unsigned short) rr.d));
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            // P2: sumi (|sumi| <= 32 * 127 * 127 = 516K < 2^22) through i2f_small, then times (float)(ls - 32): the product
            // |sumi * (ls - 32)| < 2^24 is exact in fp32, so it is the float of the int apply() converts; the same d * sumi
            const int b = kby + iqs / 4;
            int u0[4][NC], u1[4][NC];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x.u(b, j, u0[j]);
                x.u(b, j + 4, u1[j]);
            }
            float d8[NC];
            x.scales(b, d8);
            const float fls = float(r.ls - 32);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = SLENDER_DP4A(r.v[j].x, u0[j][c], sumi);
                    sumi = SLENDER_DP4A(r.v[j].y, u1[j][c], sumi);
                }
                const float fsumi = i2f_small(sumi + kI2fMagic) * fls;
                const float d = r.dw * d8[c];
                out[c] = d * fsumi;
            }
        }
    }
};
struct IlQ4K {
    using F = Q4KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = true;   // P1: F::W holds every byte of the block already (no pointer into it)
    struct RP { const uint8_t *qs, *sc, *blk; int iqs; };   // this lane's ql ints, its scale words, the block (dm)
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sc, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // F::load's bytes and aux arithmetic, block dv past rp's
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.v[0] = ldg_nc_s32(ql);
        r.v[1] = ldg_nc_s32(ql + 4);
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }   // the lane's q8_1 block and int within a 256-chunk
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {   // P2: q4_q8_dot_impl with (dot1 * sc), (dot2 * m) through i2f_small (|dot1 * sc| <= 15240 * 63, |dot2 * m| <= 1016 * 63)
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm4f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int v0i = (r.v[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int v1i = (r.v[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int dot1 = SLENDER_DP4A(v1i, u[2 * i + 1][c], SLENDER_DP4A(v0i, u[2 * i][c], 0));
                    const int dot2 = SLENDER_DP4A(0x01010101, u[2 * i + 1][c], SLENDER_DP4A(0x01010101, u[2 * i][c], 0));
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm4f.x * sumf_d - dm4f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q4_q8_dot_impl(r.v, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
struct IlQ5K {
    using F = Q5KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = true;   // P1: as IlQ4K
    struct RP { const uint8_t *qs, *qh, *sc, *blk; int iqs; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 48 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 16 + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // F::load's bytes and aux arithmetic, block dv past rp's
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* qh = reinterpret_cast<const int*>(rp.qh + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.vl[0] = ldg_nc_s32(ql);
        r.vl[1] = ldg_nc_s32(ql + 4);
        r.vh[0] = ldg_nc_s32(qh) >> r.bq8_offset;
        r.vh[1] = ldg_nc_s32(qh + 4) >> r.bq8_offset;
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {   // P2: q5_q8_dot_impl with (dot1 * sc), (dot2 * m) through i2f_small (|dot1 * sc| <= 31496 * 63 < 2^22)
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm5f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int vl0i = (r.vl[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int vl1i = (r.vl[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int vh0i = ((r.vh[0] >> i) << 4) & 0x10101010;
                    const int vh1i = ((r.vh[1] >> i) << 4) & 0x10101010;
                    const int v0i = vl0i | vh0i;
                    const int v1i = vl1i | vh1i;
                    const int dot1 = SLENDER_DP4A(v0i, u[2 * i][c], SLENDER_DP4A(v1i, u[2 * i + 1][c], 0));
                    const int dot2 = SLENDER_DP4A(0x01010101, u[2 * i][c], SLENDER_DP4A(0x01010101, u[2 * i + 1][c], 0));
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm5f.x * sumf_d - dm5f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q5_q8_dot_impl(r.vl, r.vh, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
// Q3_K (143-dense): the Q2_0 pack's dense projections are mostly Q3_K, which only had the exact layout's kernel. The
// dot is q3_q8_dot_impl, the multi-column kernel's own call, on the same four blocks' ints and scales.
struct IlQ3K {
    using F = Q3KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = false;   // the Q2_0 pack's type: keeps native_mmvq_il_kernel (F::W points into the block)
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[4][NC];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, iqs % 8, u[i]);
            x.scales(b, d8[i]);
        }
        // q3_q8_dot_impl's arithmetic with the column-independent part done once: the four scales, and the four sets of
        // signed values (vil - vih, vih = 4 where the high bit is set, is vil | 0xFC in that byte: vil is 0..3, so nothing
        // saturates and it is __vsubss4's result)
        int vi[4], sc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int isc = r.scale_offset + 2 * i;
            const int isc_low = isc % 8;
            const int sc_shift_low = 4 * (isc / 8);
            const int sc_low = (r.scales[isc_low] >> sc_shift_low) & 0xf;
            const int isc_high = isc % 4;
            const int sc_shift_high = 2 * (isc / 4);
            const int sc_high = ((r.scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
            sc[i] = (sc_low | sc_high) - 32;
            vi[i] = ((r.vl >> (2 * i)) & 0x03030303) | (((r.vh >> i) & 0x01010101) * 252);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sumf += d8[i][c] * (SLENDER_DP4A(vi[i], u[i][c], 0) * sc[i]);
            out[c] = r.d * sumf;
        }
    }
};
struct IlQ6K {
    using F = Q6KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u(kby + r.bq8_offset + 2 * i, iqs % 8, u[i]);
            x.scales(kby + r.bq8_offset + 2 * i, d8[i]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q6_q8_dot_impl(r.vl, r.vh, uc, r.scales, r.d, dc);
        }
    }
    // P1: the two scale bytes loaded with the rest (F::W keeps a pointer into the block, which would put their loads
    // in the compute phase); q6_q8_dot_sc is q6_q8_dot_impl's expression
    static constexpr bool HAS_PF = true;
    // a row's four lane-adjusted byte pointers (ql, qh, scales, d): a block's loads are then one IMAD.WIDE each from kbx
    struct RP { const uint8_t *ql, *qh, *sc, *d; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        return {b + 4 * iqs, b + 128 + 4 * (8 * (iqs / 16) + iqs % 8), b + 192 + scale_offset, b + 208};   // load_int_b2's int iqs
    }
    struct WR { int vl, vh, sc0, sc1, d; };
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.ql, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.d, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // block dv past rp's: immediates off its four pointers
        constexpr int S = int(sizeof(F::Block));
        WR r;
        r.vl = ldg_nc_b2(rp.ql + dv * S, 0);
        r.vh = ldg_nc_b2(rp.qh + dv * S, 0);
        r.sc0 = ldg_nc_s8(rp.sc + dv * S);
        r.sc1 = ldg_nc_s8(rp.sc + dv * S + 4);
        r.d = ldg_nc_u16(rp.d + dv * S);
        return r;
    }
    __device__ static int xb(int iqs) { return 4 * (iqs / 16) + (iqs % 16) / 8; }
    __device__ static int xp(int iqs) { return iqs % 8; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        const int vh = r.vh >> (2 * ((iqs % 16) / 8));
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.qat(qb + 2 * i * X::QB, u[i]);
            x.dat(db + 2 * i * X::DB, d8[i]);
        }
        const float d = __half2float(__ushort_as_half((unsigned short) r.d));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = FAST ? q6_q8_dot_fast(r.vl, vh, uc, r.sc0, r.sc1, d, dc) : q6_q8_dot_sc(r.vl, vh, uc, r.sc0, r.sc1, d, dc);
        }
    }
};
// W5-C: Direct aligned 32-bit __ldg + 2-shuffle warp decode for Q8_0 (8 blocks = 272 B = 68 u32) and
// Q4_0 (16 blocks = 288 B = 72 u32). Every lane loads its own aligned 32-bit pair (64 words) plus 4/8 lanes load
// the remaining 4/8 words, then ONLY 2 __shfl_sync instructions assemble exact (v0, v1, d0) with ZERO LDG.U16s!
bool q80_coalesced_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_Q80_COALESCED");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

bool il_q40_on() {
    static const bool on = [] {
        const char* no = std::getenv("SLENDER_NO_MMVQ_IL_Q40");
        if (no != nullptr && no[0] != '\0' && no[0] != '0') return false;
        const char* v = std::getenv("SLENDER_MMVQ_IL_Q40");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

int il_sms();

struct Q80ChunkRaw {
    uint32_t wa, wb, w_tail;
};

#if !defined(__HIPCC__)
__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ld_cs_v2(const uint2* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld_cs_v4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint16_t ld_cs_u16(const uint16_t* p) {
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned long long q8s_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ int4 q8s_ldg_evict_i4(const int4* p, unsigned long long policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int4 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
__device__ __forceinline__ int2 q8s_ldg_evict_i2(const int2* p, unsigned long long policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int2 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.s32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint16_t q8s_ldg_evict_u16(const uint16_t* p, unsigned long long policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(p);
#endif
}
#else
__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) { return __ldg(p); }
__device__ __forceinline__ uint2 ld_cs_v2(const uint2* p) { return __ldg(p); }
__device__ __forceinline__ uint4 ld_cs_v4(const uint4* p) { return __ldg(p); }
__device__ __forceinline__ uint16_t ld_cs_u16(const uint16_t* p) { return __ldg(p); }
__device__ __forceinline__ unsigned long long q8s_l2_evict_first_policy() { return 0ull; }
__device__ __forceinline__ int4 q8s_ldg_evict_i4(const int4* p, unsigned long long) { return __ldg(p); }
__device__ __forceinline__ int2 q8s_ldg_evict_i2(const int2* p, unsigned long long) { return __ldg(p); }
__device__ __forceinline__ uint16_t q8s_ldg_evict_u16(const uint16_t* p, unsigned long long) { return __ldg(p); }
#endif

__device__ __forceinline__ Q80ChunkRaw q80_load_chunk_raw(const Q80Block* __restrict__ chunk_ptr, int lane) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(chunk_ptr);
    const int b = lane >> 2;
    const int p = lane & 3;
    const int qs_w = (34 * b + 2 + 8 * p) >> 2;
    Q80ChunkRaw r;
    r.wa = ld_cs_u32(p32 + qs_w);
    r.wb = ld_cs_u32(p32 + qs_w + 1);
    r.w_tail = ((lane & 7) == 3) ? ld_cs_u32(p32 + qs_w + 2) : 0u;
    return r;
}

// P07: 100%-coalesced 64-bit streaming (ld.global.cs.v2.u32) 8-block Q8_0 chunk loader (272 B = 34 uint2 =
// 2 full 128B cache lines + 16 B tail, zero L2 pollution) + 0-ULP register-shuffle decoder.
struct Q80ChunkCs8 {
    uint2 a;
    uint2 t;
};

__device__ __forceinline__ Q80ChunkCs8 q80_load_chunk_cs8(const Q80Block* __restrict__ chunk_ptr, int lane) {
    const uint2* p8 = reinterpret_cast<const uint2*>(chunk_ptr);
    Q80ChunkCs8 r;
    r.a = ld_cs_v2(p8 + lane);
    r.t = (lane < 2) ? ld_cs_v2(p8 + 32 + lane) : make_uint2(0u, 0u);
    return r;
}

__device__ __forceinline__ uint32_t funnelshift_r16(uint32_t lo, uint32_t hi) {
#if defined(__HIPCC__)
    return (lo >> 16) | (hi << 16);
#else
    return __funnelshift_r(lo, hi, 16);
#endif
}

__device__ __forceinline__ void q80_warp_decode_chunk_cs8(
    const Q80ChunkCs8& raw, int lane, int& v0, int& v1, float& d0) {
    const int b = lane >> 2;
    const int p = lane & 3;
    const int dw_idx = (17 * b) >> 1;
    const uint32_t dw_x = __shfl_sync(0xffffffffu, raw.a.x, dw_idx >> 1);
    const uint32_t dw_y = __shfl_sync(0xffffffffu, raw.a.y, dw_idx >> 1);
    const uint32_t dw = (dw_idx & 1) ? dw_y : dw_x;
    const uint16_t d_bits = (b & 1) ? uint16_t(dw >> 16) : uint16_t(dw & 0xffffu);
    d0 = __half2float(__ushort_as_half(d_bits));

    const int qs_w = (34 * b + 2 + 8 * p) >> 2;
    const int k_x = (qs_w + 1) >> 1;
    const int k_y = qs_w >> 1;
    const uint32_t rx = __shfl_sync(0xffffffffu, raw.a.x, k_x & 31);
    const uint32_t ry = __shfl_sync(0xffffffffu, raw.a.y, k_y & 31);
    const uint32_t tx = __shfl_sync(0xffffffffu, raw.t.x, k_x & 1);
    const uint32_t ty = __shfl_sync(0xffffffffu, raw.t.y, k_y & 1);
    const uint32_t wa = (qs_w >= 64) ? tx : ((qs_w & 1) ? ry : rx);
    const uint32_t wb = (qs_w >= 64) ? ty : ((qs_w & 1) ? rx : ry);
    const uint32_t wc_src = (p == 0 && (b & 1) != 0) ? dw : wa;
    const uint32_t wc = __shfl_down_sync(0xffffffffu, wc_src, 1);
    if ((b & 1) == 0) {
        v0 = int(funnelshift_r16(wa, wb));
        v1 = int(funnelshift_r16(wb, wc));
    } else {
        v0 = int(wa);
        v1 = int(wb);
    }
}

__device__ __forceinline__ void q80_warp_decode_chunk(
    const Q80ChunkRaw& raw, int lane, int& v0, int& v1, float& d0) {
    const int b = lane >> 2;
    const int p = lane & 3;
    const uint32_t wa_next = __shfl_down_sync(0xffffffffu, raw.wa, 1);
    const uint32_t wc = (p == 3) ? raw.w_tail : wa_next;
    const uint32_t d_src = (p == 0) ? raw.wa : raw.w_tail;
    const uint32_t wd = __shfl_sync(0xffffffffu, d_src, 4 * b - (b & 1));
    const uint16_t d_bits = (b & 1) ? uint16_t(wd >> 16) : uint16_t(wd & 0xffffu);
    d0 = __half2float(__ushort_as_half(d_bits));
    if ((b & 1) == 0) {
        v0 = int(funnelshift_r16(raw.wa, raw.wb));
        v1 = int(funnelshift_r16(raw.wb, wc));
    } else {
        v0 = int(raw.wa);
        v1 = int(raw.wb);
    }
}

struct Q40ChunkRaw {
    uint32_t wa, wb, w_tail;
};

__device__ __forceinline__ Q40ChunkRaw q40_load_chunk_raw(const Q40Block* __restrict__ chunk_ptr, int lane) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(chunk_ptr);
    const int b = lane >> 1;
    const int p = lane & 1;
    const int qs_w = (18 * b + 2 + 8 * p) >> 2;
    Q40ChunkRaw r;
    r.wa = __ldg(p32 + qs_w);
    r.wb = __ldg(p32 + qs_w + 1);
    r.w_tail = ((lane & 3) == 1) ? __ldg(p32 + qs_w + 2) : 0u;
    return r;
}

__device__ __forceinline__ void q40_warp_decode_chunk(
    const Q40ChunkRaw& raw, int lane, int (&vi0)[2], int (&vi1)[2], float& d0) {
    const int b = lane >> 1;
    const int p = lane & 1;
    const uint32_t wa_next = __shfl_down_sync(0xffffffffu, raw.wa, 1);
    const uint32_t wc = (p == 1) ? raw.w_tail : wa_next;
    const uint32_t d_src = (p == 0) ? raw.wa : raw.w_tail;
    const uint32_t wd = __shfl_sync(0xffffffffu, d_src, 2 * b - (b & 1));
    const uint16_t d_bits = (b & 1) ? uint16_t(wd >> 16) : uint16_t(wd & 0xffffu);
    d0 = __half2float(__ushort_as_half(d_bits));
    const uint32_t v0 = ((b & 1) == 0) ? funnelshift_r16(raw.wa, raw.wb) : raw.wa;
    const uint32_t v1 = ((b & 1) == 0) ? funnelshift_r16(raw.wb, wc) : raw.wb;
    vi0[0] = (int(v0) >> 0) & 0x0f0f0f0f;
    vi1[0] = (int(v0) >> 4) & 0x0f0f0f0f;
    vi0[1] = (int(v1) >> 0) & 0x0f0f0f0f;
    vi1[1] = (int(v1) >> 4) & 0x0f0f0f0f;
}

// Q8_0 (type 8): block_q8_0 = 34 B / 32 vals (half d + int8_t qs[32]).
// Block-major interleaved activations (PM = false) give coalesced int2/int4 __ldg loads across the 32 lanes
// (sub = lane / 4 covers 8 consecutive blocks, kqs = 2 * (lane % 4) covers ints 0,2,4,6 then 1,3,5,7).
// HAS_PF = true enables software-pipelined direct 32-bit __ldg + 2-shuffle decode (0-ULP bit-exact across M = 1..8).
struct IlQ80 {
    using F = SmallTraits<Q80Block, 8>;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = true;
    struct RP {
        const Q80Block* base;
        int lane;
        int kbx;
        int chunk0;
        bool aligned4;
        bool full_chunk;
    };
    struct WR {
        uint32_t wa, wb, w_tail;
        bool raw_chunk;
    };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int /*iqs*/) {
        const int lane = int(threadIdx.x) & 31;
        const bool a4 = ((reinterpret_cast<std::uintptr_t>(row) & 3u) == 0);
        return {row, lane, 0, 0, a4, false};
    }
    __device__ static RP at(const RP& rp, int kbx) {
        const int sub = rp.lane >> 2;
        const int c0 = kbx - sub;
        const int c0_lane0 = __shfl_sync(0xffffffffu, c0, 0);
        const bool full = rp.aligned4 && (__ballot_sync(0xffffffffu, c0 == c0_lane0) == 0xffffffffu);
        return {rp.base, rp.lane, kbx, c0_lane0, rp.aligned4, full};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        WR r;
        if (rp.full_chunk) {
            const Q80ChunkRaw c = q80_load_chunk_raw(rp.base + rp.chunk0 + dv, rp.lane);
            r.wa = c.wa;
            r.wb = c.wb;
            r.w_tail = c.w_tail;
            r.raw_chunk = true;
        } else {
            const Q80Block* blk = rp.base + rp.kbx + dv;
            const int iqs = 2 * (rp.lane & 3);
            r.wa = uint32_t(ldg_nc_b2(blk->qs, iqs));
            r.wb = uint32_t(ldg_nc_b2(blk->qs, iqs + 1));
            r.w_tail = uint32_t(ldg_nc_u16(&blk->d));
            r.raw_chunk = false;
        }
        return r;
    }
    __device__ static int xb(int /*iqs*/) { return 0; }
    __device__ static int xp(int iqs) { return iqs; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int /*kby*/, int /*iqs*/, float (&out)[NC]) {
        int v0, v1;
        float d0;
        if (r.raw_chunk) {
            q80_warp_decode_chunk({r.wa, r.wb, r.w_tail}, int(threadIdx.x) & 31, v0, v1, d0);
        } else {
            v0 = int(r.wa);
            v1 = int(r.wb);
            d0 = __half2float(__ushort_as_half(uint16_t(r.w_tail)));
        }
        int u0[NC], u1[NC];
        float d8[NC];
        x.qat(qb, u0);
        x.qat(qb + x.qp(1), u1);
        x.dat(db, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = SLENDER_DP4A(v0, u0[c], 0);
            sumi = SLENDER_DP4A(v1, u1[c], sumi);
            const float fsumi = FAST ? i2f_small(sumi + kI2fMagic) : float(sumi);
            out[c] = d0 * d8[c] * fsumi;
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u0[NC], u1[NC];
        float d8[NC];
        x.qat(x.qbase(kby, iqs), u0);
        x.qat(x.qbase(kby, iqs + 1), u1);
        x.dat(x.dbase(kby), d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = SLENDER_DP4A(r.v[0], u0[c], 0);
            sumi = SLENDER_DP4A(r.v[1], u1[c], sumi);
            out[c] = r.d0 * d8[c] * float(sumi);
        }
    }
};

// P07: Zero-spill streaming Q8_0 warp kernel (0-__syncthreads(), 0-ULP bit-exact with small_q8_dot):
// - Linear K-walk with compile-time sv[4] buckets for NC <= 2 (sequential DRAM prefetch, zero 1088B stride jumps!).
// - 100%-coalesced 64-bit ld.global.cs.v2.u32 streaming weight loads (zero L2 cache thrashing, activations stay hot!).
// - High-occupancy launch bounds (8 CTAs/SM for NC<=2 -> single-wave out-proj on 5060 Ti & 4070 Ti) + PDL.
template <int NC, int R, bool USE_IL>
__launch_bounds__(4 * WARP, (NC == 1 && R == 1) ? 4 : ((NC <= 2 || R == 1) ? 3 : 2))
__global__ void native_q8_0_warp_kernel(const Q80Block* __restrict__ w, const Q81Block* xq8_,
                                        const int* xq_il_, const float* xd_il_, float* y_,
                                        int n_in, int n_out,
                                        const Q80Block* __restrict__ w2 = nullptr, float* y2_ = nullptr) {
    const Q81Block* SLENDER_PDL_RESTRICT xq8 = xq8_;
    const int* SLENDER_PDL_RESTRICT xq_il = xq_il_;
    const float* SLENDER_PDL_RESTRICT xd_il = xd_il_;
    float* SLENDER_PDL_RESTRICT y = y_;
    float* SLENDER_PDL_RESTRICT y2 = y2_;
    constexpr int SUB = 8;
    constexpr int CP = NC <= 2 ? 2 : NC <= 4 ? 4 : 8;
    const int lane = int(threadIdx.x) & 31;
    const int sub = lane >> 2;
    const int iqs = 2 * (lane & 3);
    const int bpr = n_in / 32;
    const int groups_per_mat = (n_out + R - 1) / R;
    const bool is_pair = (w2 != nullptr);
    const int total_groups = is_pair ? (2 * groups_per_mat) : groups_per_mat;
    bool pdl_waited = false;

    auto load_il_word = [&](int kbx, int pos, int (&o)[NC]) {
        const int* s = xq_il + (std::size_t(kbx) * 8 + pos) * CP;
        if constexpr (CP == 2) {
            const int2 a = __ldg(reinterpret_cast<const int2*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
        } else {
            const int4 a = __ldg(reinterpret_cast<const int4*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const int4 e = __ldg(reinterpret_cast<const int4*>(s + 4));
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    };

    auto load_il_scales = [&](int kbx, float (&o)[NC]) {
        const float* s = xd_il + std::size_t(kbx) * CP;
        if constexpr (CP == 2) {
            const float2 a = __ldg(reinterpret_cast<const float2*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
        } else {
            const float4 a = __ldg(reinterpret_cast<const float4*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const float4 e = __ldg(reinterpret_cast<const float4*>(s + 4));
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    };

    auto load_act = [&](int kbx, int (&u0)[NC], int (&u1)[NC], float (&d8)[NC]) {
        if constexpr (USE_IL && NC > 1) {
            load_il_word(kbx, iqs, u0);
            load_il_word(kbx, iqs + 1, u1);
            load_il_scales(kbx, d8);
        } else {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Block* xb = xq8 + std::size_t(c) * bpr + kbx;
                const int* q8 = reinterpret_cast<const int*>(xb->qs);
                u0[c] = __ldg(q8 + iqs);
                u1[c] = __ldg(q8 + iqs + 1);
                d8[c] = __low2float(__ldg(&xb->ds));
            }
        }
    };

    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp < total_groups; grp += int(gridDim.x) * 4) {
        const bool second = is_pair && (grp >= groups_per_mat);
        const int lgrp = second ? (grp - groups_per_mat) : grp;
        const Q80Block* wm = second ? w2 : w;
        float* ym = second ? y2 : y;
        const int row0 = lgrp * R;
        const Q80Block* row_ptr[R];
        bool all_aligned8 = true;
        bool all_aligned4 = true;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            row_ptr[i] = wm + std::size_t(min(row0 + i, n_out - 1)) * bpr;
            const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(row_ptr[i]);
            all_aligned8 = all_aligned8 && ((addr & 7u) == 0);
            all_aligned4 = all_aligned4 && ((addr & 3u) == 0);
        }

        float out[R][NC];
        if (bpr == 16 && all_aligned8) {
            // Dedicated 0-dead-warp, 0-branch fast path for n_in == 512 (shared_expert down 512->2048):
            // preload both 8-block chunks via 64-bit streaming ld.global.cs.v2.u32 before PDL wait.
            Q80ChunkCs8 raw0[R], raw1[R];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                raw0[i] = q80_load_chunk_cs8(row_ptr[i], lane);
                raw1[i] = q80_load_chunk_cs8(row_ptr[i] + 8, lane);
            }
            if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
            int u0[NC], u1[NC];
            float d8[NC];
            load_act(sub, u0, u1, d8);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                int v0, v1;
                float d0;
                q80_warp_decode_chunk_cs8(raw0[i], lane, v0, v1, d0);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int sumi = SLENDER_DP4A(v0, u0[c], 0);
                    sumi = SLENDER_DP4A(v1, u1[c], sumi);
                    out[i][c] = d0 * d8[c] * float(sumi);
                }
            }
            load_act(8 + sub, u0, u1, d8);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                int v0, v1;
                float d0;
                q80_warp_decode_chunk_cs8(raw1[i], lane, v0, v1, d0);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int sumi = SLENDER_DP4A(v0, u0[c], 0);
                    sumi = SLENDER_DP4A(v1, u1[c], sumi);
                    const float p1 = __fmul_rn(d0 * d8[c], float(sumi));
                    out[i][c] = __fadd_rn(out[i][c], p1);
                }
            }
        } else if constexpr (NC <= 2) {
            // Linear K-walk with 4 compile-time register buckets sv[0..3] (0-ULP bit-exact, zero DRAM stride jumps!)
            // and 2-stage software-pipelined 64-bit ld.global.cs.v2.u32 streaming weight loads.
            float sv[4][R][NC];
#pragma unroll
            for (int v = 0; v < 4; ++v)
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) sv[v][i][c] = 0.0f;

            if (all_aligned8 && (bpr & 7) == 0 && bpr >= 8) {
                Q80ChunkCs8 cur[R];
#pragma unroll
                for (int i = 0; i < R; ++i) cur[i] = q80_load_chunk_cs8(row_ptr[i], lane);
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

                const int full_4 = bpr & ~31;
#pragma unroll 1
                for (int kbx_grp = 0; kbx_grp < full_4; kbx_grp += 4 * SUB) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int kbx0 = kbx_grp + SUB * v;
                        const int nxt_kbx0 = kbx0 + SUB;
                        Q80ChunkCs8 nxt[R];
                        if (nxt_kbx0 < bpr) {
#pragma unroll
                            for (int i = 0; i < R; ++i) nxt[i] = q80_load_chunk_cs8(row_ptr[i] + nxt_kbx0, lane);
                        }
                        int u0[NC], u1[NC];
                        float d8[NC];
                        load_act(kbx0 + sub, u0, u1, d8);
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            int v0, v1;
                            float d0;
                            q80_warp_decode_chunk_cs8(cur[i], lane, v0, v1, d0);
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                int sumi = SLENDER_DP4A(v0, u0[c], 0);
                                sumi = SLENDER_DP4A(v1, u1[c], sumi);
                                sv[v][i][c] += d0 * d8[c] * float(sumi);
                            }
                        }
                        if (nxt_kbx0 < bpr) {
#pragma unroll
                            for (int i = 0; i < R; ++i) cur[i] = nxt[i];
                        }
                    }
                }
                if (full_4 < bpr) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int kbx0 = full_4 + SUB * v;
                        if (kbx0 < bpr) {
                            const int nxt_kbx0 = kbx0 + SUB;
                            Q80ChunkCs8 nxt[R];
                            if (nxt_kbx0 < bpr) {
#pragma unroll
                                for (int i = 0; i < R; ++i) nxt[i] = q80_load_chunk_cs8(row_ptr[i] + nxt_kbx0, lane);
                            }
                            int u0[NC], u1[NC];
                            float d8[NC];
                            load_act(kbx0 + sub, u0, u1, d8);
#pragma unroll
                            for (int i = 0; i < R; ++i) {
                                int v0, v1;
                                float d0;
                                q80_warp_decode_chunk_cs8(cur[i], lane, v0, v1, d0);
#pragma unroll
                                for (int c = 0; c < NC; ++c) {
                                    int sumi = SLENDER_DP4A(v0, u0[c], 0);
                                    sumi = SLENDER_DP4A(v1, u1[c], sumi);
                                    sv[v][i][c] += d0 * d8[c] * float(sumi);
                                }
                            }
                            if (nxt_kbx0 < bpr) {
#pragma unroll
                                for (int i = 0; i < R; ++i) cur[i] = nxt[i];
                            }
                        }
                    }
                }
            } else {
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
                for (int kbx_grp = 0; kbx_grp < bpr; kbx_grp += 4 * SUB) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int kbx0 = kbx_grp + SUB * v;
                        const int kbx = kbx0 + sub;
                        if (kbx0 + SUB <= bpr && all_aligned4) {
                            int u0[NC], u1[NC];
                            float d8[NC];
                            load_act(kbx, u0, u1, d8);
#pragma unroll
                            for (int i = 0; i < R; ++i) {
                                const Q80ChunkRaw raw = q80_load_chunk_raw(row_ptr[i] + kbx0, lane);
                                int v0, v1;
                                float d0;
                                q80_warp_decode_chunk(raw, lane, v0, v1, d0);
#pragma unroll
                                for (int c = 0; c < NC; ++c) {
                                    int sumi = SLENDER_DP4A(v0, u0[c], 0);
                                    sumi = SLENDER_DP4A(v1, u1[c], sumi);
                                    sv[v][i][c] += d0 * d8[c] * float(sumi);
                                }
                            }
                        } else if (kbx < bpr) {
                            int u0[NC], u1[NC];
                            float d8[NC];
                            load_act(kbx, u0, u1, d8);
#pragma unroll
                            for (int i = 0; i < R; ++i) {
                                const Q80Block* blk = row_ptr[i] + kbx;
                                const int v0 = ldg_nc_b2(blk->qs, iqs);
                                const int v1 = ldg_nc_b2(blk->qs, iqs + 1);
                                const float d0 = __half2float(__ushort_as_half(uint16_t(ldg_nc_u16(&blk->d))));
#pragma unroll
                                for (int c = 0; c < NC; ++c) {
                                    int sumi = SLENDER_DP4A(v0, u0[c], 0);
                                    sumi = SLENDER_DP4A(v1, u1[c], sumi);
                                    sv[v][i][c] += d0 * d8[c] * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float s = sv[0][i][c];
                    s += sv[1][i][c];
                    s += sv[2][i][c];
                    s += sv[3][i][c];
                    out[i][c] = s;
                }
        } else {
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) out[i][c] = 0.0f;

#pragma unroll
            for (int v = 0; v < 4; ++v) {
                int kbx0 = SUB * v;
                if (kbx0 >= bpr) continue;
                float sv[R][NC];
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) sv[i][c] = 0.0f;

                Q80ChunkRaw cur[R];
                if (kbx0 + SUB <= bpr && all_aligned4) {
#pragma unroll
                    for (int i = 0; i < R; ++i) cur[i] = q80_load_chunk_raw(row_ptr[i] + kbx0, lane);
                }
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

                for (; kbx0 < bpr; kbx0 += 4 * SUB) {
                    const bool cur_full = (kbx0 + SUB <= bpr) && all_aligned4;
                    const int nxt_kbx0 = kbx0 + 4 * SUB;
                    const bool nxt_full = (nxt_kbx0 + SUB <= bpr) && all_aligned4;
                    Q80ChunkRaw nxt[R];
                    if (nxt_full) {
#pragma unroll
                        for (int i = 0; i < R; ++i) nxt[i] = q80_load_chunk_raw(row_ptr[i] + nxt_kbx0, lane);
                    }
                    const int kbx = kbx0 + sub;
                    if (cur_full) {
                        int u0[NC], u1[NC];
                        float d8[NC];
                        load_act(kbx, u0, u1, d8);
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            int v0, v1;
                            float d0;
                            q80_warp_decode_chunk(cur[i], lane, v0, v1, d0);
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                int sumi = SLENDER_DP4A(v0, u0[c], 0);
                                sumi = SLENDER_DP4A(v1, u1[c], sumi);
                                sv[i][c] += d0 * d8[c] * float(sumi);
                            }
                        }
                    } else if (kbx < bpr) {
                        int u0[NC], u1[NC];
                        float d8[NC];
                        load_act(kbx, u0, u1, d8);
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            const Q80Block* blk = row_ptr[i] + kbx;
                            const int v0 = ldg_nc_b2(blk->qs, iqs);
                            const int v1 = ldg_nc_b2(blk->qs, iqs + 1);
                            const float d0 = __half2float(__ushort_as_half(uint16_t(ldg_nc_u16(&blk->d))));
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                int sumi = SLENDER_DP4A(v0, u0[c], 0);
                                sumi = SLENDER_DP4A(v1, u1[c], sumi);
                                sv[i][c] += d0 * d8[c] * float(sumi);
                            }
                        }
                    }
                    if (nxt_full) {
#pragma unroll
                        for (int i = 0; i < R; ++i) cur[i] = nxt[i];
                    }
                }
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) out[i][c] = (v == 0) ? sv[i][c] : (out[i][c] + sv[i][c]);
            }
        }

#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) out[i][c] = warp_sum(out[i][c]);
        if (grp + int(gridDim.x) * 4 >= total_groups) pdl_trigger();
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (row0 + i < n_out) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) ym[std::size_t(c) * n_out + row0 + i] = out[i][c];
                }
        }
    }
    if (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5) >= total_groups) pdl_trigger();
}

// S05: Zero-spill universal sm_80+ 16B L2::evict_first k_q8s kernel (ported from split/src/dense.cuh).
// Supports 1..3 fused segments (Q8Segs), dynamic warps-per-row WPR in {1, 2, 4} for SM saturation on N=2048
// out_proj across 36-SM 5060 Ti and 60-SM 4070 Ti, and 0-ULP bitwise parity across NC=1..16.
constexpr int Q8S_MAX_SEGS = 3;
struct Q8Segs {
    const int8_t* q[Q8S_MAX_SEGS];
    const uint16_t* d[Q8S_MAX_SEGS];
    float* out[Q8S_MAX_SEGS];
    int end[Q8S_MAX_SEGS];
    int stride[Q8S_MAX_SEGS];
};
__device__ __forceinline__ int q8s_seg_of(const Q8Segs& g, int row) {
    return row < g.end[0] ? 0 : row < g.end[1] ? 1 : 2;
}
template <typename F>
__device__ __forceinline__ F q8s_pick3(int s, F a, F b, F c) {
    return s == 0 ? a : (s == 1 ? b : c);
}

// WPR == 1: 4 warps/CTA, R rows/warp (0 __syncthreads()), 16B int4 L2::evict_first loads,
// 0-ULP bitwise identical to AOS native_q8_0_warp_kernel across all NC=1..8 and SEG={false,true}.
template <int NC, int R, bool SEG>
__launch_bounds__(4 * WARP, (NC == 1 && R == 1) ? 6 : ((NC <= 2 || R == 1) ? 4 : 2))
__global__ void k_q8s_wpr1_kernel(const Q8Segs g, int rows, int cols, const Q81Block* xq8_) {
    const Q81Block* SLENDER_PDL_RESTRICT xq8 = xq8_;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int sub = lane >> 2;
    const int iqs = 2 * (lane & 3);
    const int nb = cols >> 5;
    const int total_groups = (rows + R - 1) / R;
    const unsigned long long l2_ef = q8s_l2_evict_first_policy();
    bool pdl_waited = false;

    const int s0 = lane >> 1;
    const int s1 = 16 + (lane >> 1);
    const bool odd = (lane & 1) != 0;

    for (int grp = int(blockIdx.x) * 4 + warp; grp < total_groups; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        const int8_t* qr[R];
        const uint16_t* dr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = min(row0 + r, rows - 1);
            if constexpr (SEG) {
                const int s = q8s_seg_of(g, rr);
                const int lr = rr - q8s_pick3(s, 0, g.end[0], g.end[1]);
                qr[r] = q8s_pick3(s, g.q[0], g.q[1], g.q[2]) + std::size_t(lr) * cols;
                dr[r] = q8s_pick3(s, g.d[0], g.d[1], g.d[2]) + std::size_t(lr) * nb;
            } else {
                qr[r] = g.q[0] + std::size_t(rr) * cols;
                dr[r] = g.d[0] + std::size_t(rr) * nb;
            }
        }

        float out[R][NC];
        if constexpr (NC <= 2) {
            float sv[4][R][NC];
#pragma unroll
            for (int v = 0; v < 4; ++v)
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int t = 0; t < NC; ++t) sv[v][r][t] = 0.0f;

            if ((nb & 15) == 0 && nb >= 16) {
                int4 cur_q[R];
                uint16_t cur_d0[R], cur_d1[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    cur_q[r] = q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qr[r]) + lane, l2_ef);
                    cur_d0[r] = q8s_ldg_evict_u16(dr[r] + sub, l2_ef);
                    cur_d1[r] = q8s_ldg_evict_u16(dr[r] + 8 + sub, l2_ef);
                }
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

                const int full_32 = nb & ~31;
                auto dot_pair = [&](int kbx0, int vb0, const int4 (&wq)[R],
                                    const uint16_t (&wd0)[R], const uint16_t (&wd1)[R]) {
                    int u0a[NC], u1a[NC], u0b[NC], u1b[NC];
                    float d8a[NC], d8b[NC];
#pragma unroll
                    for (int t = 0; t < NC; ++t) {
                        const Q81Block* xba = xq8 + std::size_t(t) * nb + (kbx0 + sub);
                        const int* qa = reinterpret_cast<const int*>(xba->qs);
                        u0a[t] = __ldg(qa + iqs);
                        u1a[t] = __ldg(qa + iqs + 1);
                        d8a[t] = __low2float(__ldg(&xba->ds));
                        const Q81Block* xbb = xba + 8;
                        const int* qb = reinterpret_cast<const int*>(xbb->qs);
                        u0b[t] = __ldg(qb + iqs);
                        u1b[t] = __ldg(qb + iqs + 1);
                        d8b[t] = __low2float(__ldg(&xbb->ds));
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int ax = __shfl_sync(0xffffffffu, wq[r].x, s0);
                        const int ay = __shfl_sync(0xffffffffu, wq[r].y, s0);
                        const int az = __shfl_sync(0xffffffffu, wq[r].z, s0);
                        const int aw = __shfl_sync(0xffffffffu, wq[r].w, s0);
                        const int v0a = odd ? az : ax;
                        const int v1a = odd ? aw : ay;
                        const float d0a = __half2float(__ushort_as_half(wd0[r]));
                        const int bx = __shfl_sync(0xffffffffu, wq[r].x, s1);
                        const int by = __shfl_sync(0xffffffffu, wq[r].y, s1);
                        const int bz = __shfl_sync(0xffffffffu, wq[r].z, s1);
                        const int bw = __shfl_sync(0xffffffffu, wq[r].w, s1);
                        const int v0b = odd ? bz : bx;
                        const int v1b = odd ? bw : by;
                        const float d0b = __half2float(__ushort_as_half(wd1[r]));
#pragma unroll
                        for (int t = 0; t < NC; ++t) {
                            int sa = SLENDER_DP4A(v0a, u0a[t], 0);
                            sa = SLENDER_DP4A(v1a, u1a[t], sa);
                            int sb = SLENDER_DP4A(v0b, u0b[t], 0);
                            sb = SLENDER_DP4A(v1b, u1b[t], sb);
                            if (vb0 == 0) {
                                sv[0][r][t] += d0a * d8a[t] * float(sa);
                                sv[1][r][t] += d0b * d8b[t] * float(sb);
                            } else {
                                sv[2][r][t] += d0a * d8a[t] * float(sa);
                                sv[3][r][t] += d0b * d8b[t] * float(sb);
                            }
                        }
                    }
                };

#pragma unroll 1
                for (int kbx_grp = 0; kbx_grp < full_32; kbx_grp += 32) {
                    int4 nxt_q[R];
                    uint16_t nxt_d0[R], nxt_d1[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        nxt_q[r] = q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qr[r] + std::size_t(kbx_grp + 16) * 32) + lane, l2_ef);
                        nxt_d0[r] = q8s_ldg_evict_u16(dr[r] + kbx_grp + 16 + sub, l2_ef);
                        nxt_d1[r] = q8s_ldg_evict_u16(dr[r] + kbx_grp + 24 + sub, l2_ef);
                    }
                    dot_pair(kbx_grp, 0, cur_q, cur_d0, cur_d1);
                    if (kbx_grp + 32 < nb) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            cur_q[r] = q8s_ldg_evict_i4(reinterpret_cast<const int4*>(qr[r] + std::size_t(kbx_grp + 32) * 32) + lane, l2_ef);
                            cur_d0[r] = q8s_ldg_evict_u16(dr[r] + kbx_grp + 32 + sub, l2_ef);
                            cur_d1[r] = q8s_ldg_evict_u16(dr[r] + kbx_grp + 40 + sub, l2_ef);
                        }
                    }
                    dot_pair(kbx_grp + 16, 2, nxt_q, nxt_d0, nxt_d1);
                }
                if (full_32 < nb) {
                    dot_pair(full_32, 0, cur_q, cur_d0, cur_d1);
                }
            } else {
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
                for (int kbx_grp = 0; kbx_grp < nb; kbx_grp += 32) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int kbx = kbx_grp + 8 * v + sub;
                        if (kbx < nb) {
                            int u0[NC], u1[NC];
                            float d8[NC];
#pragma unroll
                            for (int t = 0; t < NC; ++t) {
                                const Q81Block* xb = xq8 + std::size_t(t) * nb + kbx;
                                const int* qa = reinterpret_cast<const int*>(xb->qs);
                                u0[t] = __ldg(qa + iqs);
                                u1[t] = __ldg(qa + iqs + 1);
                                d8[t] = __low2float(__ldg(&xb->ds));
                            }
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const int2 qv = q8s_ldg_evict_i2(reinterpret_cast<const int2*>(qr[r] + std::size_t(kbx) * 32 + iqs * 4), l2_ef);
                                const float d0 = __half2float(__ushort_as_half(q8s_ldg_evict_u16(dr[r] + kbx, l2_ef)));
#pragma unroll
                                for (int t = 0; t < NC; ++t) {
                                    int sumi = SLENDER_DP4A(qv.x, u0[t], 0);
                                    sumi = SLENDER_DP4A(qv.y, u1[t], sumi);
                                    sv[v][r][t] += d0 * d8[t] * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < NC; ++t) {
                    float s = sv[0][r][t];
                    s += sv[1][r][t];
                    s += sv[2][r][t];
                    s += sv[3][r][t];
                    out[r][t] = s;
                }
        } else {
            if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < NC; ++t) out[r][t] = 0.0f;

            // NC = 3..8: v = 0..3 with 100%-coalesced 8B int2 L2::evict_first (lane*8 = 256B = 2 cache lines, 0 shuffles!)
            // 0-ULP bitwise identical to native_q8_0_warp_kernel, zero stack spills across all NC=3..8.
#pragma unroll 1
            for (int v = 0; v < 4; ++v) {
                float sv[R][NC];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int t = 0; t < NC; ++t) sv[r][t] = 0.0f;
#pragma unroll 1
                for (int kbx0 = 8 * v; kbx0 < nb; kbx0 += 32) {
                    const int kbx = kbx0 + sub;
                    if (kbx < nb) {
                        if constexpr (NC > 4) {
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const int2 qv = q8s_ldg_evict_i2(reinterpret_cast<const int2*>(qr[r] + std::size_t(kbx0) * 32) + lane, l2_ef);
                                const float d0 = __half2float(__ushort_as_half(q8s_ldg_evict_u16(dr[r] + kbx, l2_ef)));
#pragma unroll
                                for (int t = 0; t < NC; ++t) {
                                    const Q81Block* xb = xq8 + std::size_t(t) * nb + kbx;
                                    const int* qa = reinterpret_cast<const int*>(xb->qs);
                                    const float d8 = __low2float(__ldg(&xb->ds));
                                    int sumi = SLENDER_DP4A(qv.x, __ldg(qa + iqs), 0);
                                    sumi = SLENDER_DP4A(qv.y, __ldg(qa + iqs + 1), sumi);
                                    sv[r][t] += d0 * d8 * float(sumi);
                                }
                            }
                        } else {
                            int u0[NC], u1[NC];
                            float d8[NC];
#pragma unroll
                            for (int t = 0; t < NC; ++t) {
                                const Q81Block* xb = xq8 + std::size_t(t) * nb + kbx;
                                const int* qa = reinterpret_cast<const int*>(xb->qs);
                                u0[t] = __ldg(qa + iqs);
                                u1[t] = __ldg(qa + iqs + 1);
                                d8[t] = __low2float(__ldg(&xb->ds));
                            }
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const int2 qv = q8s_ldg_evict_i2(reinterpret_cast<const int2*>(qr[r] + std::size_t(kbx0) * 32) + lane, l2_ef);
                                const float d0 = __half2float(__ushort_as_half(q8s_ldg_evict_u16(dr[r] + kbx, l2_ef)));
#pragma unroll
                                for (int t = 0; t < NC; ++t) {
                                    int sumi = SLENDER_DP4A(qv.x, u0[t], 0);
                                    sumi = SLENDER_DP4A(qv.y, u1[t], sumi);
                                    sv[r][t] += d0 * d8[t] * float(sumi);
                                }
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int t = 0; t < NC; ++t) {
                        out[r][t] = (v == 0) ? sv[r][t] : (out[r][t] + sv[r][t]);
                    }
            }
        }

        if (grp + int(gridDim.x) * 4 >= total_groups) pdl_trigger();
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                float v = out[r][t];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0 && row0 + r < rows) {
                    const int rr = row0 + r;
                    if constexpr (SEG) {
                        const int s = q8s_seg_of(g, rr);
                        const int lr = rr - q8s_pick3(s, 0, g.end[0], g.end[1]);
                        q8s_pick3(s, g.out[0], g.out[1], g.out[2])[std::size_t(t) * q8s_pick3(s, g.stride[0], g.stride[1], g.stride[2]) + lr] = v;
                    } else {
                        g.out[0][std::size_t(t) * g.stride[0] + rr] = v;
                    }
                }
            }
        }
    }
    if (int(blockIdx.x) * 4 + warp >= total_groups) pdl_trigger();
}

// WPR == 2 or 4: K-split across WPR warps/row (2 or 1 rows/CTA = 4 warps = 128 threads) to saturate SMs on
// smaller-N projections like N=2048 out_proj (1024 CTAs on 36-SM 5060 Ti, 2048 CTAs on 60-SM 4070 Ti!).
// Lane-exact sv[0..3] reduction via SMEM -> 100% 0-ULP bitwise identical to WPR=1 and AOS Q8_0 across NC=1..8!
template <int NC, int WPR>
__launch_bounds__(4 * WARP, (NC <= 2) ? 6 : 4)
__global__ void k_q8s_wpr_split_kernel(const int8_t* __restrict__ qs, const uint16_t* __restrict__ dpl,
                                       const Q81Block* xq8_, float* y_, int cols, int rows) {
    static_assert(WPR == 2 || WPR == 4, "k_q8s_wpr_split_kernel expects WPR in {2, 4}");
    constexpr int RPC = 4 / WPR;
    const Q81Block* SLENDER_PDL_RESTRICT xq8 = xq8_;
    float* SLENDER_PDL_RESTRICT y = y_;
    // WPR=2: warp 1 writes sv[2], sv[3] (2 slots/row); WPR=4: warps 1..3 write sv[1..3] (3 slots/row).
    constexpr int SLOTS = (WPR == 2) ? 2 : 3;
    __shared__ float smem_sv[RPC][SLOTS][NC][WARP];

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int sub = lane >> 2;
    const int iqs = 2 * (lane & 3);
    const int r_loc = warp / WPR;
    const int w_in = warp - r_loc * WPR;
    const int row = int(blockIdx.x) * RPC + r_loc;
    if (row >= rows) {
        pdl_trigger();
        return;
    }
    const int nb = cols >> 5;
    const int8_t* wq = qs + std::size_t(row) * cols;
    const uint16_t* wd = dpl + std::size_t(row) * nb;
    const unsigned long long l2_ef = q8s_l2_evict_first_policy();

    if constexpr (WPR == 2) {
        // w_in == 0 owns sv[0], sv[1] (kbx_grp = 0, 32, 64, ...); w_in == 1 owns sv[2], sv[3] (16, 48, 80, ...).
        const int s0 = lane >> 1;
        const int s1 = 16 + (lane >> 1);
        const bool odd = (lane & 1) != 0;
        float sv0[NC], sv1[NC];
#pragma unroll
        for (int t = 0; t < NC; ++t) { sv0[t] = 0.0f; sv1[t] = 0.0f; }

        const int k0_start = w_in * 16;
        int4 cur_q = make_int4(0, 0, 0, 0);
        uint16_t cur_d0 = 0, cur_d1 = 0;
        if (k0_start < nb) {
            cur_q = q8s_ldg_evict_i4(reinterpret_cast<const int4*>(wq + std::size_t(k0_start) * 32) + lane, l2_ef);
            cur_d0 = q8s_ldg_evict_u16(wd + k0_start + sub, l2_ef);
            cur_d1 = q8s_ldg_evict_u16(wd + k0_start + 8 + sub, l2_ef);
        }
        pdl_wait();

#pragma unroll 1
        for (int k0 = k0_start; k0 < nb; k0 += 32) {
            int4 nxt_q = make_int4(0, 0, 0, 0);
            uint16_t nxt_d0 = 0, nxt_d1 = 0;
            if (k0 + 32 < nb) {
                nxt_q = q8s_ldg_evict_i4(reinterpret_cast<const int4*>(wq + std::size_t(k0 + 32) * 32) + lane, l2_ef);
                nxt_d0 = q8s_ldg_evict_u16(wd + k0 + 32 + sub, l2_ef);
                nxt_d1 = q8s_ldg_evict_u16(wd + k0 + 40 + sub, l2_ef);
            }
            const int ax = __shfl_sync(0xffffffffu, cur_q.x, s0);
            const int ay = __shfl_sync(0xffffffffu, cur_q.y, s0);
            const int az = __shfl_sync(0xffffffffu, cur_q.z, s0);
            const int aw = __shfl_sync(0xffffffffu, cur_q.w, s0);
            const int v0a = odd ? az : ax;
            const int v1a = odd ? aw : ay;
            const float d0a = __half2float(__ushort_as_half(cur_d0));
            const int bx = __shfl_sync(0xffffffffu, cur_q.x, s1);
            const int by = __shfl_sync(0xffffffffu, cur_q.y, s1);
            const int bz = __shfl_sync(0xffffffffu, cur_q.z, s1);
            const int bw = __shfl_sync(0xffffffffu, cur_q.w, s1);
            const int v0b = odd ? bz : bx;
            const int v1b = odd ? bw : by;
            const float d0b = __half2float(__ushort_as_half(cur_d1));
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                const Q81Block* xba = xq8 + std::size_t(t) * nb + (k0 + sub);
                const int* qa = reinterpret_cast<const int*>(xba->qs);
                const float d8a = __low2float(__ldg(&xba->ds));
                int sa = SLENDER_DP4A(v0a, __ldg(qa + iqs), 0);
                sa = SLENDER_DP4A(v1a, __ldg(qa + iqs + 1), sa);
                sv0[t] += d0a * d8a * float(sa);

                const Q81Block* xbb = xba + 8;
                const int* qb = reinterpret_cast<const int*>(xbb->qs);
                const float d8b = __low2float(__ldg(&xbb->ds));
                int sb = SLENDER_DP4A(v0b, __ldg(qb + iqs), 0);
                sb = SLENDER_DP4A(v1b, __ldg(qb + iqs + 1), sb);
                sv1[t] += d0b * d8b * float(sb);
            }
            if (k0 + 32 < nb) { cur_q = nxt_q; cur_d0 = nxt_d0; cur_d1 = nxt_d1; }
        }

        if (w_in == 1) {
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                smem_sv[r_loc][0][t][lane] = sv0[t];
                smem_sv[r_loc][1][t][lane] = sv1[t];
            }
        }
        __syncthreads();
        pdl_trigger();
        if (w_in == 0) {
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                float v = sv0[t];
                v += sv1[t];
                v += smem_sv[r_loc][0][t][lane];
                v += smem_sv[r_loc][1][t][lane];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) y[std::size_t(t) * rows + row] = v;
            }
        }
    } else {
        // WPR == 4: warp w_in in {0..3} owns sv[w_in] via 100%-coalesced 8B int2 L2::evict_first (lane*8 = 256B, 0 shuffles!).
        float sv[NC];
#pragma unroll
        for (int t = 0; t < NC; ++t) sv[t] = 0.0f;

        const int k0_start = w_in * 8;
        int2 cur_q = make_int2(0, 0);
        uint16_t cur_d = 0;
        if (k0_start < nb) {
            cur_q = q8s_ldg_evict_i2(reinterpret_cast<const int2*>(wq + std::size_t(k0_start) * 32) + lane, l2_ef);
            cur_d = q8s_ldg_evict_u16(wd + k0_start + sub, l2_ef);
        }
        pdl_wait();

#pragma unroll 1
        for (int k0 = k0_start; k0 < nb; k0 += 32) {
            int2 nxt_q = make_int2(0, 0);
            uint16_t nxt_d = 0;
            if (k0 + 32 < nb) {
                nxt_q = q8s_ldg_evict_i2(reinterpret_cast<const int2*>(wq + std::size_t(k0 + 32) * 32) + lane, l2_ef);
                nxt_d = q8s_ldg_evict_u16(wd + k0 + 32 + sub, l2_ef);
            }
            const float d0 = __half2float(__ushort_as_half(cur_d));
            const int kbx = k0 + sub;
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                const Q81Block* xb = xq8 + std::size_t(t) * nb + kbx;
                const int* qa = reinterpret_cast<const int*>(xb->qs);
                const float d8 = __low2float(__ldg(&xb->ds));
                int sumi = SLENDER_DP4A(cur_q.x, __ldg(qa + iqs), 0);
                sumi = SLENDER_DP4A(cur_q.y, __ldg(qa + iqs + 1), sumi);
                sv[t] += d0 * d8 * float(sumi);
            }
            if (k0 + 32 < nb) { cur_q = nxt_q; cur_d = nxt_d; }
        }

        if (w_in > 0) {
#pragma unroll
            for (int t = 0; t < NC; ++t) smem_sv[0][w_in - 1][t][lane] = sv[t];
        }
        __syncthreads();
        pdl_trigger();
        if (w_in == 0) {
#pragma unroll
            for (int t = 0; t < NC; ++t) {
                float v = sv[t];
                v += smem_sv[0][0][t][lane];
                v += smem_sv[0][1][t][lane];
                v += smem_sv[0][2][t][lane];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) y[std::size_t(t) * rows + row] = v;
            }
        }
    }
}

// Wide NC = 9..16 single-pass SoA Q8S kernel (R=1, WPR=1, 0-ULP bit-exact, STACK:0).
template <int MAX_NC, bool SEG>
__launch_bounds__(4 * WARP, 3)
__global__ void k_q8s_wide_kernel(const Q8Segs g, int rows, int cols, const Q81Block* xq8_, int nc) {
    const Q81Block* SLENDER_PDL_RESTRICT xq8 = xq8_;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int sub = lane >> 2;
    const int iqs = 2 * (lane & 3);
    const int nb = cols >> 5;
    const unsigned long long l2_ef = q8s_l2_evict_first_policy();
    pdl_wait();
    for (int row = int(blockIdx.x) * 4 + warp; row < rows; row += int(gridDim.x) * 4) {
        const int s_id = SEG ? q8s_seg_of(g, row) : 0;
        const int lr = SEG ? (row - q8s_pick3(s_id, 0, g.end[0], g.end[1])) : row;
        const int8_t* wq = (SEG ? q8s_pick3(s_id, g.q[0], g.q[1], g.q[2]) : g.q[0]) + std::size_t(lr) * cols;
        const uint16_t* wd = (SEG ? q8s_pick3(s_id, g.d[0], g.d[1], g.d[2]) : g.d[0]) + std::size_t(lr) * nb;
        float* yo = SEG ? q8s_pick3(s_id, g.out[0], g.out[1], g.out[2]) : g.out[0];
        const int st = SEG ? q8s_pick3(s_id, g.stride[0], g.stride[1], g.stride[2]) : g.stride[0];
        float out[MAX_NC];
#pragma unroll
        for (int t = 0; t < MAX_NC; ++t) out[t] = 0.0f;
#pragma unroll 1
        for (int v = 0; v < 4; ++v) {
            float sv[MAX_NC];
#pragma unroll
            for (int t = 0; t < MAX_NC; ++t) sv[t] = 0.0f;
#pragma unroll 1
            for (int kbx0 = 8 * v; kbx0 < nb; kbx0 += 32) {
                const int kbx = kbx0 + sub;
                if (kbx < nb) {
                    const int2 qv = q8s_ldg_evict_i2(reinterpret_cast<const int2*>(wq + std::size_t(kbx0) * 32) + lane, l2_ef);
                    const float d0 = __half2float(__ushort_as_half(q8s_ldg_evict_u16(wd + kbx, l2_ef)));
#pragma unroll
                    for (int t = 0; t < MAX_NC; ++t) {
                        if (t >= nc) break;
                        const Q81Block* xb = xq8 + std::size_t(t) * nb + kbx;
                        const int* qa = reinterpret_cast<const int*>(xb->qs);
                        const float d8 = __low2float(__ldg(&xb->ds));
                        int sumi = SLENDER_DP4A(qv.x, __ldg(qa + iqs), 0);
                        sumi = SLENDER_DP4A(qv.y, __ldg(qa + iqs + 1), sumi);
                        sv[t] += d0 * d8 * float(sumi);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < MAX_NC; ++t) {
                if (t >= nc) break;
                out[t] = (v == 0) ? sv[t] : (out[t] + sv[t]);
            }
        }
        if (row + int(gridDim.x) * 4 >= rows) pdl_trigger();
#pragma unroll
        for (int t = 0; t < MAX_NC; ++t) {
            if (t >= nc) break;
            float v = out[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) yo[std::size_t(t) * st + lr] = v;
        }
    }
    if (int(blockIdx.x) * 4 + warp >= rows) pdl_trigger();
}

// P07: Legacy SoA Q8_0 warp kernel retained as fallback for non-16B-aligned or HIP paths.
template <int NC, int R>
__launch_bounds__(4 * WARP, (NC == 1 && R == 1) ? 4 : ((NC <= 2 || R == 1) ? 3 : 2))
__global__ void native_q8_0_soa_warp_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                            const Q81Block* xq8_, float* y_, int n_in, int n_out,
                                            const int8_t* __restrict__ qs2 = nullptr,
                                            const half* __restrict__ dpl2 = nullptr, float* y2_ = nullptr) {
    const Q81Block* SLENDER_PDL_RESTRICT xq8 = xq8_;
    float* SLENDER_PDL_RESTRICT y = y_;
    float* SLENDER_PDL_RESTRICT y2 = y2_;
    constexpr int SUB = 8;
    const int lane = int(threadIdx.x) & 31;
    const int sub = lane >> 2;
    const int iqs = 2 * (lane & 3);
    const int bpr = n_in / 32;
    const int groups_per_mat = (n_out + R - 1) / R;
    const bool is_pair = (qs2 != nullptr);
    const int total_groups = is_pair ? (2 * groups_per_mat) : groups_per_mat;
    bool pdl_waited = false;

    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp < total_groups; grp += int(gridDim.x) * 4) {
        const bool second = is_pair && (grp >= groups_per_mat);
        const int lgrp = second ? (grp - groups_per_mat) : grp;
        const int8_t* qsm = second ? qs2 : qs;
        const half* dm = second ? dpl2 : dpl;
        float* ym = second ? y2 : y;
        const int row0 = lgrp * R;
        const int8_t* q_row[R];
        const half* d_row[R];
        bool all_aligned16 = true;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int rr = min(row0 + i, n_out - 1);
            q_row[i] = qsm + std::size_t(rr) * n_in;
            d_row[i] = dm + std::size_t(rr) * bpr;
            all_aligned16 = all_aligned16 && ((reinterpret_cast<std::uintptr_t>(q_row[i]) & 15u) == 0);
        }

        float out[R][NC];
        if constexpr (NC <= 2) {
            float sv[4][R][NC];
#pragma unroll
            for (int v = 0; v < 4; ++v)
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) sv[v][i][c] = 0.0f;

            if (all_aligned16 && (bpr & 15) == 0 && bpr >= 16) {
                // 128-bit ld.global.cs.v4.u32 streaming: 16 blocks = 512 B = 32 x uint4 per warp, 2-stage ping-pong!
                uint4 cur_q[R];
                uint16_t cur_d0[R], cur_d1[R];
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    cur_q[i] = ld_cs_v4(reinterpret_cast<const uint4*>(q_row[i]) + lane);
                    cur_d0[i] = ld_cs_u16(reinterpret_cast<const uint16_t*>(d_row[i]) + sub);
                    cur_d1[i] = ld_cs_u16(reinterpret_cast<const uint16_t*>(d_row[i]) + 8 + sub);
                }
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

                const int s0 = lane >> 1;
                const int s1 = 16 + (lane >> 1);
                const bool odd = (lane & 1) != 0;
                const int full_32 = bpr & ~31;

                auto dot_pair = [&](int kbx0, int vb0, int vb1, const uint4 (&wq)[R],
                                    const uint16_t (&wd0)[R], const uint16_t (&wd1)[R]) {
                    int u0a[NC], u1a[NC], u0b[NC], u1b[NC];
                    float d8a[NC], d8b[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const Q81Block* xba = xq8 + std::size_t(c) * bpr + (kbx0 + sub);
                        const int* qa = reinterpret_cast<const int*>(xba->qs);
                        u0a[c] = __ldg(qa + iqs);
                        u1a[c] = __ldg(qa + iqs + 1);
                        d8a[c] = __low2float(__ldg(&xba->ds));
                        const Q81Block* xbb = xba + 8;
                        const int* qb = reinterpret_cast<const int*>(xbb->qs);
                        u0b[c] = __ldg(qb + iqs);
                        u1b[c] = __ldg(qb + iqs + 1);
                        d8b[c] = __low2float(__ldg(&xbb->ds));
                    }
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const uint32_t ax = __shfl_sync(0xffffffffu, wq[i].x, s0);
                        const uint32_t ay = __shfl_sync(0xffffffffu, wq[i].y, s0);
                        const uint32_t az = __shfl_sync(0xffffffffu, wq[i].z, s0);
                        const uint32_t aw = __shfl_sync(0xffffffffu, wq[i].w, s0);
                        const int v0a = int(odd ? az : ax);
                        const int v1a = int(odd ? aw : ay);
                        const float d0a = __half2float(__ushort_as_half(wd0[i]));
                        const uint32_t bx = __shfl_sync(0xffffffffu, wq[i].x, s1);
                        const uint32_t by = __shfl_sync(0xffffffffu, wq[i].y, s1);
                        const uint32_t bz = __shfl_sync(0xffffffffu, wq[i].z, s1);
                        const uint32_t bw = __shfl_sync(0xffffffffu, wq[i].w, s1);
                        const int v0b = int(odd ? bz : bx);
                        const int v1b = int(odd ? bw : by);
                        const float d0b = __half2float(__ushort_as_half(wd1[i]));
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            int sa = SLENDER_DP4A(v0a, u0a[c], 0);
                            sa = SLENDER_DP4A(v1a, u1a[c], sa);
                            int sb = SLENDER_DP4A(v0b, u0b[c], 0);
                            sb = SLENDER_DP4A(v1b, u1b[c], sb);
                            if (vb0 == 0) {
                                sv[0][i][c] += d0a * d8a[c] * float(sa);
                                sv[1][i][c] += d0b * d8b[c] * float(sb);
                            } else {
                                sv[2][i][c] += d0a * d8a[c] * float(sa);
                                sv[3][i][c] += d0b * d8b[c] * float(sb);
                            }
                        }
                    }
                };

#pragma unroll 1
                for (int kbx_grp = 0; kbx_grp < full_32; kbx_grp += 32) {
                    uint4 nxt_q[R];
                    uint16_t nxt_d0[R], nxt_d1[R];
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        nxt_q[i] = ld_cs_v4(reinterpret_cast<const uint4*>(q_row[i] + std::size_t(kbx_grp + 16) * 32) + lane);
                        nxt_d0[i] = ld_cs_u16(reinterpret_cast<const uint16_t*>(d_row[i] + kbx_grp + 16) + sub);
                        nxt_d1[i] = ld_cs_u16(reinterpret_cast<const uint16_t*>(d_row[i] + kbx_grp + 24) + sub);
                    }
                    dot_pair(kbx_grp, 0, 1, cur_q, cur_d0, cur_d1);
                    if (kbx_grp + 32 < bpr) {
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            cur_q[i] = ld_cs_v4(reinterpret_cast<const uint4*>(q_row[i] + std::size_t(kbx_grp + 32) * 32) + lane);
                            cur_d0[i] = ld_cs_u16(reinterpret_cast<const uint16_t*>(d_row[i] + kbx_grp + 32) + sub);
                            cur_d1[i] = ld_cs_u16(reinterpret_cast<const uint16_t*>(d_row[i] + kbx_grp + 40) + sub);
                        }
                    }
                    dot_pair(kbx_grp + 16, 2, 3, nxt_q, nxt_d0, nxt_d1);
                }
                if (full_32 < bpr) {
                    dot_pair(full_32, 0, 1, cur_q, cur_d0, cur_d1);
                }
            } else {
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
                for (int kbx_grp = 0; kbx_grp < bpr; kbx_grp += 4 * SUB) {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int kbx = kbx_grp + SUB * v + sub;
                        if (kbx < bpr) {
                            int u0[NC], u1[NC];
                            float d8[NC];
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                const Q81Block* xb = xq8 + std::size_t(c) * bpr + kbx;
                                const int* qa = reinterpret_cast<const int*>(xb->qs);
                                u0[c] = __ldg(qa + iqs);
                                u1[c] = __ldg(qa + iqs + 1);
                                d8[c] = __low2float(__ldg(&xb->ds));
                            }
#pragma unroll
                            for (int i = 0; i < R; ++i) {
                                const uint2 qv = ld_cs_v2(reinterpret_cast<const uint2*>(q_row[i] + std::size_t(kbx) * 32 + iqs * 4));
                                const float d0 = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint16_t*>(d_row[i] + kbx))));
#pragma unroll
                                for (int c = 0; c < NC; ++c) {
                                    int sumi = SLENDER_DP4A(int(qv.x), u0[c], 0);
                                    sumi = SLENDER_DP4A(int(qv.y), u1[c], sumi);
                                    sv[v][i][c] += d0 * d8[c] * float(sumi);
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float s = sv[0][i][c];
                    s += sv[1][i][c];
                    s += sv[2][i][c];
                    s += sv[3][i][c];
                    out[i][c] = s;
                }
        } else {
            if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) out[i][c] = 0.0f;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                float sv[R][NC];
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) sv[i][c] = 0.0f;
                for (int kbx0 = SUB * v; kbx0 < bpr; kbx0 += 4 * SUB) {
                    const int kbx = kbx0 + sub;
                    if (kbx < bpr) {
                        int u0[NC], u1[NC];
                        float d8[NC];
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const Q81Block* xb = xq8 + std::size_t(c) * bpr + kbx;
                            const int* qa = reinterpret_cast<const int*>(xb->qs);
                            u0[c] = __ldg(qa + iqs);
                            u1[c] = __ldg(qa + iqs + 1);
                            d8[c] = __low2float(__ldg(&xb->ds));
                        }
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            const uint2 qv = ld_cs_v2(reinterpret_cast<const uint2*>(q_row[i] + std::size_t(kbx) * 32 + iqs * 4));
                            const float d0 = __half2float(__ushort_as_half(ld_cs_u16(reinterpret_cast<const uint16_t*>(d_row[i] + kbx))));
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                int sumi = SLENDER_DP4A(int(qv.x), u0[c], 0);
                                sumi = SLENDER_DP4A(int(qv.y), u1[c], sumi);
                                sv[i][c] += d0 * d8[c] * float(sumi);
                            }
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) out[i][c] = (v == 0) ? sv[i][c] : (out[i][c] + sv[i][c]);
            }
        }

#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) out[i][c] = warp_sum(out[i][c]);
        if (grp + int(gridDim.x) * 4 >= total_groups) pdl_trigger();
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (row0 + i < n_out) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) ym[std::size_t(c) * n_out + row0 + i] = out[i][c];
                }
        }
    }
    if (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5) >= total_groups) pdl_trigger();
}

// Single-pass ncols = 9..MAX_NC (R=1 row/warp, 0 __syncthreads()) coalesced Q8_0 warp kernel:
// streams activations from L1 per column so registers stay ~60/thread (0 spills on sm_75..sm_120, 4 CTAs/SM),
// reading weights ONCE while matching small_q8_dot bit-for-bit (0-ULP). Supports w2/y2 pair mode too.
template <int MAX_NC>
__launch_bounds__(4 * WARP, 4)
__global__ void native_q8_0_warp_wide_kernel(const Q80Block* __restrict__ w, const Q81Block* xq8_,
                                             float* y_, int n_in, int n_out, int nc,
                                             const Q80Block* __restrict__ w2 = nullptr, float* y2_ = nullptr) {
    const Q81Block* SLENDER_PDL_RESTRICT xq8 = xq8_;
    float* SLENDER_PDL_RESTRICT y = y_;
    float* SLENDER_PDL_RESTRICT y2 = y2_;
    constexpr int SUB = 8;
    const int lane = int(threadIdx.x) & 31;
    const int sub = lane >> 2;
    const int iqs = 2 * (lane & 3);
    const int bpr = n_in / 32;
    const bool is_pair = (w2 != nullptr);
    const int total_rows = is_pair ? (2 * n_out) : n_out;
    bool pdl_waited = false;

    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp < total_rows; grp += int(gridDim.x) * 4) {
        const bool second = is_pair && (grp >= n_out);
        const int row = second ? (grp - n_out) : grp;
        const Q80Block* wm = second ? w2 : w;
        float* ym = second ? y2 : y;
        const Q80Block* row_ptr = wm + std::size_t(row) * bpr;
        const bool aligned4 = (reinterpret_cast<std::uintptr_t>(row_ptr) & 3u) == 0;

        float out[MAX_NC];
        if (bpr == 16 && aligned4) {
            const Q80ChunkRaw raw0 = q80_load_chunk_raw(row_ptr, lane);
            const Q80ChunkRaw raw1 = q80_load_chunk_raw(row_ptr + 8, lane);
            if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
            int v0, v1;
            float d0;
            q80_warp_decode_chunk(raw0, lane, v0, v1, d0);
#pragma unroll
            for (int c = 0; c < MAX_NC; ++c) {
                if (c < nc) {
                    const Q81Block* xb = xq8 + std::size_t(c) * bpr + sub;
                    const int* q8 = reinterpret_cast<const int*>(xb->qs);
                    int sumi = SLENDER_DP4A(v0, __ldg(q8 + iqs), 0);
                    sumi = SLENDER_DP4A(v1, __ldg(q8 + iqs + 1), sumi);
                    out[c] = d0 * __low2float(__ldg(&xb->ds)) * float(sumi);
                }
            }
            q80_warp_decode_chunk(raw1, lane, v0, v1, d0);
#pragma unroll
            for (int c = 0; c < MAX_NC; ++c) {
                if (c < nc) {
                    const Q81Block* xb = xq8 + std::size_t(c) * bpr + (8 + sub);
                    const int* q8 = reinterpret_cast<const int*>(xb->qs);
                    int sumi = SLENDER_DP4A(v0, __ldg(q8 + iqs), 0);
                    sumi = SLENDER_DP4A(v1, __ldg(q8 + iqs + 1), sumi);
                    const float p1 = __fmul_rn(d0 * __low2float(__ldg(&xb->ds)), float(sumi));
                    out[c] = __fadd_rn(out[c], p1);
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < MAX_NC; ++c) out[c] = 0.0f;

#pragma unroll
            for (int v = 0; v < 4; ++v) {
                int kbx0 = SUB * v;
                if (kbx0 >= bpr) continue;
                float sv[MAX_NC];
#pragma unroll
                for (int c = 0; c < MAX_NC; ++c) sv[c] = 0.0f;

                Q80ChunkRaw cur{};
                if (kbx0 + SUB <= bpr && aligned4) {
                    cur = q80_load_chunk_raw(row_ptr + kbx0, lane);
                }
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

                for (; kbx0 < bpr; kbx0 += 4 * SUB) {
                    const bool cur_full = (kbx0 + SUB <= bpr) && aligned4;
                    const int nxt_kbx0 = kbx0 + 4 * SUB;
                    const bool nxt_full = (nxt_kbx0 + SUB <= bpr) && aligned4;
                    Q80ChunkRaw nxt{};
                    if (nxt_full) {
                        nxt = q80_load_chunk_raw(row_ptr + nxt_kbx0, lane);
                    }
                    const int kbx = kbx0 + sub;
                    if (cur_full) {
                        int v0, v1;
                        float d0;
                        q80_warp_decode_chunk(cur, lane, v0, v1, d0);
#pragma unroll
                        for (int c = 0; c < MAX_NC; ++c) {
                            if (c < nc) {
                                const Q81Block* xb = xq8 + std::size_t(c) * bpr + kbx;
                                const int* q8 = reinterpret_cast<const int*>(xb->qs);
                                int sumi = SLENDER_DP4A(v0, __ldg(q8 + iqs), 0);
                                sumi = SLENDER_DP4A(v1, __ldg(q8 + iqs + 1), sumi);
                                sv[c] += d0 * __low2float(__ldg(&xb->ds)) * float(sumi);
                            }
                        }
                    } else if (kbx < bpr) {
                        const Q80Block* blk = row_ptr + kbx;
                        const int v0 = ldg_nc_b2(blk->qs, iqs);
                        const int v1 = ldg_nc_b2(blk->qs, iqs + 1);
                        const float d0 = __half2float(__ushort_as_half(uint16_t(ldg_nc_u16(&blk->d))));
#pragma unroll
                        for (int c = 0; c < MAX_NC; ++c) {
                            if (c < nc) {
                                const Q81Block* xb = xq8 + std::size_t(c) * bpr + kbx;
                                const int* q8 = reinterpret_cast<const int*>(xb->qs);
                                int sumi = SLENDER_DP4A(v0, __ldg(q8 + iqs), 0);
                                sumi = SLENDER_DP4A(v1, __ldg(q8 + iqs + 1), sumi);
                                sv[c] += d0 * __low2float(__ldg(&xb->ds)) * float(sumi);
                            }
                        }
                    }
                    if (nxt_full) cur = nxt;
                }
#pragma unroll
                for (int c = 0; c < MAX_NC; ++c) {
                    if (c < nc) out[c] = (v == 0) ? sv[c] : (out[c] + sv[c]);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < MAX_NC; ++c) {
            if (c < nc) {
                const float s = warp_sum(out[c]);
                if (lane == 0) ym[std::size_t(c) * n_out + row] = s;
            }
        }
    }
    pdl_trigger();
}

// W5-C: Zero-spill coalesced warp-per-row 0-__syncthreads() Q4_0 kernel (type 2) serving BOTH native_mmvq_il
// (USE_IL=true for NC>=2, USE_IL=false for NC==1) and native_q4_0_mmvq / native_mmvq_pair (USE_IL=false, w2 != nullptr).
// Uses v=0..3 outer + iter inner with 2-stage software-pipelined preload, direct 32-bit __ldg + 2-shuffle decode
// (ZERO LDG.U16s!), exact d * (sumi * ds.x - 4 * ds.y) arithmetic from Q8_1 half2 ds, and PDL on sm_90+ (0-ULP bit-exact).
template <int NC, int R, bool USE_IL>
__launch_bounds__(4 * WARP, (NC <= 4 || R == 1) ? 4 : 2)
__global__ void native_q4_0_warp_kernel(const Q40Block* __restrict__ w, const Q81Block* xq8_,
                                        const int* xq_il_, float* y_, int n_in, int n_out,
                                        const Q40Block* __restrict__ w2 = nullptr, float* y2_ = nullptr) {
    const Q81Block* SLENDER_PDL_RESTRICT xq8 = xq8_;
    const int* SLENDER_PDL_RESTRICT xq_il = xq_il_;
    float* SLENDER_PDL_RESTRICT y = y_;
    float* SLENDER_PDL_RESTRICT y2 = y2_;
    constexpr int SUB = 16;
    constexpr int CP = NC <= 2 ? 2 : NC <= 4 ? 4 : 8;
    const int lane = int(threadIdx.x) & 31;
    const int sub = lane >> 1;
    const int iqs = 2 * (lane & 1);
    const int bpr = n_in / 32;
    const int groups_per_mat = (n_out + R - 1) / R;
    const bool is_pair = (w2 != nullptr);
    const int total_groups = is_pair ? (2 * groups_per_mat) : groups_per_mat;
    bool pdl_waited = false;

    auto load_il_word = [&](int kbx, int pos, int (&o)[NC]) {
        const int* s = xq_il + (std::size_t(kbx) * 8 + pos) * CP;
        if constexpr (CP == 2) {
            const int2 a = __ldg(reinterpret_cast<const int2*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
        } else {
            const int4 a = __ldg(reinterpret_cast<const int4*>(s));
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const int4 e = __ldg(reinterpret_cast<const int4*>(s + 4));
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
        }
    };

    auto load_act = [&](int kbx, int (&u00)[NC], int (&u01)[NC], int (&u10)[NC], int (&u11)[NC], float2 (&ds)[NC]) {
        if constexpr (USE_IL && NC > 1) {
            load_il_word(kbx, iqs, u00);
            load_il_word(kbx, iqs + 1, u01);
            load_il_word(kbx, iqs + 4, u10);
            load_il_word(kbx, iqs + 5, u11);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                ds[c] = __half22float2(__ldg(&xq8[std::size_t(c) * bpr + kbx].ds));
            }
        } else {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Block* xb = xq8 + std::size_t(c) * bpr + kbx;
                const int* q8 = reinterpret_cast<const int*>(xb->qs);
                u00[c] = __ldg(q8 + iqs);
                u01[c] = __ldg(q8 + iqs + 1);
                u10[c] = __ldg(q8 + iqs + 4);
                u11[c] = __ldg(q8 + iqs + 5);
                ds[c] = __half22float2(__ldg(&xb->ds));
            }
        }
    };

    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp < total_groups; grp += int(gridDim.x) * 4) {
        const bool second = is_pair && (grp >= groups_per_mat);
        const int lgrp = second ? (grp - groups_per_mat) : grp;
        const Q40Block* wm = second ? w2 : w;
        float* ym = second ? y2 : y;
        const int row0 = lgrp * R;
        const Q40Block* row_ptr[R];
        bool all_aligned4 = true;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            row_ptr[i] = wm + std::size_t(min(row0 + i, n_out - 1)) * bpr;
            all_aligned4 = all_aligned4 && ((reinterpret_cast<std::uintptr_t>(row_ptr[i]) & 3u) == 0);
        }

        float out[R][NC];
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) out[i][c] = 0.0f;

#pragma unroll
        for (int v = 0; v < 4; ++v) {
            int kbx0 = SUB * v;
            if (kbx0 >= bpr) continue;
            float sv[R][NC];
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) sv[i][c] = 0.0f;

            Q40ChunkRaw cur[R];
            if (kbx0 + SUB <= bpr && all_aligned4) {
#pragma unroll
                for (int i = 0; i < R; ++i) cur[i] = q40_load_chunk_raw(row_ptr[i] + kbx0, lane);
            }
            if (!pdl_waited) { pdl_wait(); pdl_waited = true; }

            for (; kbx0 < bpr; kbx0 += 4 * SUB) {
                const bool cur_full = (kbx0 + SUB <= bpr) && all_aligned4;
                const int nxt_kbx0 = kbx0 + 4 * SUB;
                const bool nxt_full = (nxt_kbx0 + SUB <= bpr) && all_aligned4;
                Q40ChunkRaw nxt[R];
                if (nxt_full) {
#pragma unroll
                    for (int i = 0; i < R; ++i) nxt[i] = q40_load_chunk_raw(row_ptr[i] + nxt_kbx0, lane);
                }
                const int kbx = kbx0 + sub;
                if (cur_full) {
                    int u00[NC], u01[NC], u10[NC], u11[NC];
                    float2 ds[NC];
                    load_act(kbx, u00, u01, u10, u11, ds);
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        int vi0[2], vi1[2];
                        float d0;
                        q40_warp_decode_chunk(cur[i], lane, vi0, vi1, d0);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            int sumi = 0;
                            sumi = SLENDER_DP4A(vi0[0], u00[c], sumi);
                            sumi = SLENDER_DP4A(vi1[0], u10[c], sumi);
                            sumi = SLENDER_DP4A(vi0[1], u01[c], sumi);
                            sumi = SLENDER_DP4A(vi1[1], u11[c], sumi);
                            sv[i][c] += d0 * (sumi * ds[c].x - 4 * ds[c].y);
                        }
                    }
                } else if (kbx < bpr) {
                    int u00[NC], u01[NC], u10[NC], u11[NC];
                    float2 ds[NC];
                    load_act(kbx, u00, u01, u10, u11, ds);
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const Q40Block* blk = row_ptr[i] + kbx;
                        const int wv0 = ldg_nc_b2(blk->qs, iqs);
                        const int wv1 = ldg_nc_b2(blk->qs, iqs + 1);
                        const float d0 = __half2float(__ushort_as_half(uint16_t(ldg_nc_u16(&blk->d))));
                        const int vi00 = (wv0 >> 0) & 0x0f0f0f0f;
                        const int vi10 = (wv0 >> 4) & 0x0f0f0f0f;
                        const int vi01 = (wv1 >> 0) & 0x0f0f0f0f;
                        const int vi11 = (wv1 >> 4) & 0x0f0f0f0f;
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            int sumi = 0;
                            sumi = SLENDER_DP4A(vi00, u00[c], sumi);
                            sumi = SLENDER_DP4A(vi10, u10[c], sumi);
                            sumi = SLENDER_DP4A(vi01, u01[c], sumi);
                            sumi = SLENDER_DP4A(vi11, u11[c], sumi);
                            sv[i][c] += d0 * (sumi * ds[c].x - 4 * ds[c].y);
                        }
                    }
                }
                if (nxt_full) {
#pragma unroll
                    for (int i = 0; i < R; ++i) cur[i] = nxt[i];
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) out[i][c] = (v == 0) ? sv[i][c] : (out[i][c] + sv[i][c]);
        }

#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) out[i][c] = warp_sum(out[i][c]);
        if (grp + int(gridDim.x) * 4 >= total_groups) pdl_trigger();
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (row0 + i < n_out) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) ym[std::size_t(c) * n_out + row0 + i] = out[i][c];
                }
        }
    }
    if (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5) >= total_groups) pdl_trigger();
}

template <int NC, int R, bool USE_IL>
void launch_q4_0_warp_one(const Q40Block* w, const Q81Block* xq8, const int* xq_il, float* y,
                          int n_in, int n_out, cudaStream_t s,
                          const Q40Block* w2 = nullptr, float* y2 = nullptr) {
    const int groups_per_mat = (n_out + R - 1) / R;
    const int total_groups = (w2 != nullptr) ? (2 * groups_per_mat) : groups_per_mat;
    const unsigned blocks = unsigned((total_groups + 3) / 4);
    launch_pdl(native_q4_0_warp_kernel<NC, R, USE_IL>, dim3(blocks), dim3(4 * WARP), 0, s,
               w, xq8, xq_il, y, n_in, n_out, w2, y2);
}

template <int R, bool USE_IL>
void launch_q4_0_warp_cols(const Q40Block* w, const Q81Block* xq8, const int* xq_il, float* y,
                           int n_in, int n_out, int ncols, cudaStream_t s,
                           const Q40Block* w2 = nullptr, float* y2 = nullptr) {
    switch (ncols) {
    case 1: launch_q4_0_warp_one<1, R, false>(w, xq8, nullptr, y, n_in, n_out, s, w2, y2); break;
    case 2: launch_q4_0_warp_one<2, R, USE_IL>(w, xq8, xq_il, y, n_in, n_out, s, w2, y2); break;
    case 3: launch_q4_0_warp_one<3, R, USE_IL>(w, xq8, xq_il, y, n_in, n_out, s, w2, y2); break;
    case 4: launch_q4_0_warp_one<4, R, USE_IL>(w, xq8, xq_il, y, n_in, n_out, s, w2, y2); break;
    case 5: launch_q4_0_warp_one<5, R, USE_IL>(w, xq8, xq_il, y, n_in, n_out, s, w2, y2); break;
    case 6: launch_q4_0_warp_one<6, R, USE_IL>(w, xq8, xq_il, y, n_in, n_out, s, w2, y2); break;
    case 7: launch_q4_0_warp_one<7, R, USE_IL>(w, xq8, xq_il, y, n_in, n_out, s, w2, y2); break;
    case 8: launch_q4_0_warp_one<8, R, USE_IL>(w, xq8, xq_il, y, n_in, n_out, s, w2, y2); break;
    default: throw std::invalid_argument("native Q4_0 warp MMVQ requires 1 <= ncols <= 8");
    }
}

template <bool USE_IL>
void launch_q4_0_warp(int r, const void* weights, const void* x_q8_1, const void* x_il, float* y,
                      int n_in, int n_out, int ncols, cudaStream_t s,
                      const void* weights2 = nullptr, float* y2 = nullptr) {
    const auto* w = static_cast<const Q40Block*>(weights);
    const auto* w2 = static_cast<const Q40Block*>(weights2);
    const auto* xq8 = static_cast<const Q81Block*>(x_q8_1);
    const int* xq_il = (USE_IL && ncols > 1) ? q8_1_il_parts(x_il, n_in, ncols).bm : nullptr;
    if (r == 1) launch_q4_0_warp_cols<1, USE_IL>(w, xq8, xq_il, y, n_in, n_out, ncols, s, w2, y2);
    else launch_q4_0_warp_cols<2, USE_IL>(w, xq8, xq_il, y, n_in, n_out, ncols, s, w2, y2);
}

template <int NC, int R>
unsigned q8_0_persist_blocks(int total_groups) {
    return unsigned((total_groups + 3) / 4);
}

template <int NC, int R>
void launch_q8_0_warp_plain_one(const Q80Block* w, const Q81Block* x, float* y, int n_in, int n_out,
                                cudaStream_t s, const Q80Block* w2 = nullptr, float* y2 = nullptr) {
    const int groups_per_mat = (n_out + R - 1) / R;
    const int total_groups = (w2 != nullptr) ? (2 * groups_per_mat) : groups_per_mat;
    const unsigned blocks = q8_0_persist_blocks<NC, R>(total_groups);
    launch_pdl(native_q8_0_warp_kernel<NC, R, false>, dim3(blocks), dim3(4 * WARP), 0, s,
               w, x, (const int*) nullptr, (const float*) nullptr, y, n_in, n_out, w2, y2);
}

template <int R>
void launch_q8_0_warp_plain_cols(const Q80Block* w, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                                 cudaStream_t s, const Q80Block* w2 = nullptr, float* y2 = nullptr) {
    switch (ncols) {
    case 1: launch_q8_0_warp_plain_one<1, R>(w, x, y, n_in, n_out, s, w2, y2); break;
    case 2: launch_q8_0_warp_plain_one<2, R>(w, x, y, n_in, n_out, s, w2, y2); break;
    case 3: launch_q8_0_warp_plain_one<3, R>(w, x, y, n_in, n_out, s, w2, y2); break;
    case 4: launch_q8_0_warp_plain_one<4, R>(w, x, y, n_in, n_out, s, w2, y2); break;
    case 5: launch_q8_0_warp_plain_one<5, R>(w, x, y, n_in, n_out, s, w2, y2); break;
    case 6: launch_q8_0_warp_plain_one<6, R>(w, x, y, n_in, n_out, s, w2, y2); break;
    case 7: launch_q8_0_warp_plain_one<7, R>(w, x, y, n_in, n_out, s, w2, y2); break;
    case 8: launch_q8_0_warp_plain_one<8, R>(w, x, y, n_in, n_out, s, w2, y2); break;
    default: throw std::invalid_argument("native Q8_0 warp MMVQ requires 1 <= ncols <= 8");
    }
}

void launch_q8_0_warp_plain_wide(const Q80Block* w, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                                 cudaStream_t s, const Q80Block* w2 = nullptr, float* y2 = nullptr) {
    const int total_rows = (w2 != nullptr) ? (2 * n_out) : n_out;
    const unsigned blocks = unsigned((total_rows + 3) / 4);
    launch_pdl(native_q8_0_warp_wide_kernel<16>, dim3(blocks), dim3(4 * WARP), 0, s,
               w, x, y, n_in, n_out, ncols, w2, y2);
}

// P07: Zero-spill 2-stage register ping-pong refactor of native_mmvq_il_pf_kernel (0-ULP bit-exact):
// Eliminates the 4 x R weight buffer (WR wv[4][R]) and 4 x R x NC accumulator array that caused up to
// 1,392 B stack spills on sm_120 / sm_89. Loops v = 0..3 outer with 2-stage WR ping-pong so STACK: 0 B, LOCAL: 0 B.
template <typename I, int NC, int R, int DB, int MINB, bool FAST>
__launch_bounds__(4 * WARP, (R * NC >= 10 || (R == 4 && NC >= 2)) ? 2 : ((R * NC >= 6 || R == 4) ? ((MINB > 3) ? 3 : MINB) : ((MINB > 4) ? 4 : MINB)))
__global__ void native_mmvq_il_pf_kernel(const typename I::F::Block* __restrict__ w, const int* xq_,
                                         const float* xd_, float* y_, int n_in, int n_out) {
    using F = typename I::F;
    using WR = typename I::WR;
    const int* SLENDER_PDL_RESTRICT xq = xq_;
    const float* SLENDER_PDL_RESTRICT xd = xd_;
    float* SLENDER_PDL_RESTRICT y = y_;
    constexpr int SUB = WARP / F::T;   // weight blocks a chunk covers
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    using X = std::remove_const_t<decltype(x)>;
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int sub = lane / F::T;
    const int nm = (bpr + SUB - 1) / SUB;
    bool pdl_waited = false;
    const int* xq0 = x.qbase(I::xb(kqs) + sub * F::KBY, I::xp(kqs));
    const float* xd0 = x.dbase(I::xb(kqs) + sub * F::KBY);
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        typename I::RP wr[R];
#pragma unroll
        for (int i = 0; i < R; ++i) wr[i] = I::rowptrs(w + std::size_t(min(row0 + i, n_out - 1)) * bpr, kqs);
        float out[R][NC];
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) out[i][c] = 0.0f;

        // v = 0..3 outer preserves exact ascending-m0 per-bucket summation (((acc0 + acc1) + acc2) + acc3)
        // while keeping at most 1-2 WR structs live in registers (0 B stack spill across all types & shapes).
#pragma unroll 1
        for (int v = 0; v < 4; ++v) {
            if (v >= nm) break;
            float sv[R][NC];
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) sv[i][c] = 0.0f;

            if constexpr (DB != 0 && R <= 2 && NC <= 4) {
                // 2-stage register ping-pong across consecutive m0 steps for this v bucket
                int m = v;
                WR cur[R];
                {
                    const int kbx = min(SUB * m + sub, bpr - 1);
#pragma unroll
                    for (int i = 0; i < R; ++i) cur[i] = I::loadr(I::at(wr[i], kbx), 0);
                }
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
#pragma unroll 1
                for (; m < nm; m += 4) {
                    const int m_next = m + 4;
                    WR nxt[R];
                    if (m_next < nm) {
                        const int kbx_n = min(SUB * m_next + sub, bpr - 1);
#pragma unroll
                        for (int i = 0; i < R; ++i) nxt[i] = I::loadr(I::at(wr[i], kbx_n), 0);
                    }
                    const int kbx = SUB * m + sub;
                    if (kbx < bpr) {
                        const int* qg = static_cast<const int*>(madw(xq0, SUB * m * F::KBY, X::QB * 4));
                        const float* dg = static_cast<const float*>(madw(xd0, SUB * m * F::KBY, X::DB * 4));
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            float o[NC];
                            I::template applyr<NC, FAST>(cur[i], x, qg, dg, kbx * F::KBY, kqs, o);
#pragma unroll
                            for (int c = 0; c < NC; ++c) sv[i][c] += o[c];
                        }
                    }
                    if (m_next < nm) {
#pragma unroll
                        for (int i = 0; i < R; ++i) cur[i] = nxt[i];
                    }
                }
            } else {
                // Low-register per-row 2-stage ping-pong (at most 2 WR structs live even at R=4, NC=8 -> 0 spills!)
                if (!pdl_waited) { pdl_wait(); pdl_waited = true; }
#pragma unroll 1
                for (int m = v; m < nm; m += 4) {
                    const int kbx = SUB * m + sub;
                    if (kbx < bpr) {
                        const int* qg = static_cast<const int*>(madw(xq0, SUB * m * F::KBY, X::QB * 4));
                        const float* dg = static_cast<const float*>(madw(xd0, SUB * m * F::KBY, X::DB * 4));
                        WR wcur = I::loadr(I::at(wr[0], kbx), 0);
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            WR wnxt;
                            if (i + 1 < R) wnxt = I::loadr(I::at(wr[i + 1], kbx), 0);
                            float o[NC];
                            I::template applyr<NC, FAST>(wcur, x, qg, dg, kbx * F::KBY, kqs, o);
#pragma unroll
                            for (int c = 0; c < NC; ++c) sv[i][c] += o[c];
                            if (i + 1 < R) wcur = wnxt;
                        }
                    }
                }
            }

#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) out[i][c] = (v == 0) ? sv[i][c] : (out[i][c] + sv[i][c]);
        }

#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) out[i][c] = warp_sum(out[i][c]);
        if ((grp + int(gridDim.x) * 4) * R >= n_out) pdl_trigger();
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (row0 + i < n_out) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) y[std::size_t(c) * n_out + row0 + i] = out[i][c];
                }
        }
    }
    if ((int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5)) * R >= n_out) pdl_trigger();
}

// NOUT < NC (BW-NEXT, SLENDER_IL_PAD): the kernel of NC columns computes a column that is not wanted and stores only the first NOUT; each column's value is
// its own sum, so the stored ones are bitwise those of the NOUT-column kernel.  5 columns of IQ4_XS run as 6 (the 5-column instantiation is 15-40% slower).
template <typename I, int NC, int R, int NOUT = NC>
__launch_bounds__(4 * WARP, (NC >= 7 && R >= 2) ? 2 : 1)
__global__ void native_mmvq_il_kernel(const typename I::F::Block* __restrict__ w, const int* xq_,
                                      const float* xd_, float* y_, int n_in, int n_out) {
    using F = typename I::F;
    constexpr int SUB = WARP / F::T;   // weight blocks a chunk covers
    const int lane = int(threadIdx.x) & (WARP - 1);
    pdl_wait();
    const int* SLENDER_PDL_RESTRICT xq = xq_;
    const float* SLENDER_PDL_RESTRICT xd = xd_;
    float* SLENDER_PDL_RESTRICT y = y_;
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int nm = (bpr + SUB - 1) / SUB;
    // A grid-stride loop over the row groups, though the grid gives each warp one: without it ptxas gives several
    // instances fewer registers (the fork measured Q6_K's at 3 columns 10-50% slower).
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        float out[R][NC];
        if constexpr (NC >= 7) {
            // 0-spill v-outer accumulation for 7-8 columns (bitwise identical to acc[4][R][NC] below).
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) out[i][c] = 0.0f;
#pragma unroll 1
            for (int v = 0; v < 4; ++v) {
                float sv[R][NC];
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) sv[i][c] = 0.0f;
#pragma unroll 1
                for (int m0 = 0; m0 < nm; m0 += 4) {
                    const int kbx = SUB * (m0 + v) + lane / F::T;
                    if (kbx < bpr) {
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            const int row = min(row0 + i, n_out - 1);
                            const typename F::W wv = F::load(w + std::size_t(row) * bpr + kbx, kqs);
                            float o[NC];
                            I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
                            for (int c = 0; c < NC; ++c) sv[i][c] += o[c];
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) out[i][c] = (v == 0) ? sv[i][c] : (out[i][c] + sv[i][c]);
            }
        } else {
            float acc[4][R][NC];
#pragma unroll
            for (int v = 0; v < 4; ++v)
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
            for (int m0 = 0; m0 < nm; m0 += 4) {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int kbx = SUB * (m0 + v) + lane / F::T;
                    if (kbx < bpr) {
#pragma unroll
                        for (int i = 0; i < R; ++i) {
                            const int row = min(row0 + i, n_out - 1);   // a partial last group recomputes its last row
                            const typename F::W wv = F::load(w + std::size_t(row) * bpr + kbx, kqs);
                            float o[NC];
                            I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
                            for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float s = acc[0][i][c];
                    s += acc[1][i][c];
                    s += acc[2][i][c];
                    s += acc[3][i][c];
                    out[i][c] = s;
                }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) out[i][c] = warp_sum(out[i][c]);
        if ((grp + int(gridDim.x) * 4) * R >= n_out) pdl_trigger();
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (row0 + i < n_out) {
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c < NOUT) y[std::size_t(c) * n_out + row0 + i] = out[i][c];
                }
        }
    }
    if ((int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5)) * R >= n_out) pdl_trigger();
}

int g_il_pf = -1;   // native_mmvq_il_pf (tests, benchmarks): the variant for every launch; -1: SLENDER_MMVQ_IL_PF
int il_pf_env() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_MMVQ_IL_PF");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : -1;
    }();
    return env;
}
int il_cc();
int il_pf_table(int type, int ncols, int n_out);   // pf << 4 | rows, 0 = today's kernel and table
// the variant of one launch (g_il_pf, else SLENDER_MMVQ_IL_PF: 0 today's kernel, 1 the measured table, 2-6 that
// variant for every type and shape, unset: T=1 prefetch table on sm_89/sm_120), and with the table its rows a warp (0: the rows table's)
int il_pf_for(int type, int ncols, int n_out, int* rows) {
    *rows = 0;
    if (g_il_pf >= 0) return g_il_pf;
    const int env = il_pf_env();
    if (env == 0) return 0;
    if (env > 1) return env;
    if (env < 0) {
        if (ncols != 1 || slender::qwen_defaults_026()) return 0;
        const int cc = il_cc();
        if (cc != 89 && cc != 120 && cc != 121 && cc != 1201) return 0;
    }
    const int t = il_pf_table(type, ncols, n_out);
    *rows = t & 15;
    return t >> 4;
}
// one (type, columns, rows) launch: today's kernel, or the variant il_pf_for names for a type that has them
template <typename I, int NC, int R, int NOUT = NC>
void launch_il_one(unsigned blocks, const typename I::F::Block* w, const int* xq, const float* xd, float* y, int n_in, int n_out,
                   cudaStream_t s, int pf) {
    if constexpr (I::HAS_PF && NOUT == NC) {
        if constexpr (std::is_same_v<I, IlQ80>) {
            if constexpr (R <= 2) {
                if (pf == 0 && q80_coalesced_on()) {
                    // P07: zero-spill streaming Q8_0 warp kernel with linear K-walk, SM-exact persistent grid, and PDL
                    const int total_groups = (n_out + R - 1) / R;
                    const unsigned pblocks = q8_0_persist_blocks<NC, R>(total_groups);
                    if constexpr (NC == 1) {
                        launch_pdl(native_q8_0_warp_kernel<1, R, false>, dim3(pblocks), dim3(4 * WARP), 0, s,
                                   w, reinterpret_cast<const Q81Block*>(xq), (const int*) nullptr, (const float*) nullptr,
                                   y, n_in, n_out, (const Q80Block*) nullptr, (float*) nullptr);
                    } else {
                        launch_pdl(native_q8_0_warp_kernel<NC, R, true>, dim3(pblocks), dim3(4 * WARP), 0, s,
                                   w, (const Q81Block*) nullptr, xq, xd, y, n_in, n_out,
                                   (const Q80Block*) nullptr, (float*) nullptr);
                    }
                    return;
                }
                constexpr int Q8_MINB = (NC <= 4 || R == 1) ? 4 : 2;
                if (pf == 2 || pf == 5) {
                    launch_pdl(native_mmvq_il_pf_kernel<I, NC, R, 2, Q8_MINB, true>, dim3(blocks), dim3(4 * WARP), 0, s, w, xq, xd, y, n_in, n_out);
                    return;
                }
                if (pf == 3 || pf == 4 || pf == 6) {
                    launch_pdl(native_mmvq_il_pf_kernel<I, NC, R, 0, Q8_MINB, true>, dim3(blocks), dim3(4 * WARP), 0, s, w, xq, xd, y, n_in, n_out);
                    return;
                }
            }
        } else {
            switch (pf) {
            case 6: launch_pdl(native_mmvq_il_pf_kernel<I, NC, R, 0, 4, false>, dim3(blocks), dim3(4 * WARP), 0, s, w, xq, xd, y, n_in, n_out); return;
            case 2: launch_pdl(native_mmvq_il_pf_kernel<I, NC, R, 2, 4, true>, dim3(blocks), dim3(4 * WARP), 0, s, w, xq, xd, y, n_in, n_out); return;
            case 3: launch_pdl(native_mmvq_il_pf_kernel<I, NC, R, 0, 4, true>, dim3(blocks), dim3(4 * WARP), 0, s, w, xq, xd, y, n_in, n_out); return;
            case 4: launch_pdl(native_mmvq_il_pf_kernel<I, NC, R, 0, 5, true>, dim3(blocks), dim3(4 * WARP), 0, s, w, xq, xd, y, n_in, n_out); return;
            case 5: launch_pdl(native_mmvq_il_pf_kernel<I, NC, R, 2, 5, true>, dim3(blocks), dim3(4 * WARP), 0, s, w, xq, xd, y, n_in, n_out); return;
            default: break;
            }
        }
    }
    launch_pdl(native_mmvq_il_kernel<I, NC, R, NOUT>, dim3(blocks), dim3(4 * WARP), 0, s, w, xq, xd, y, n_in, n_out);
}

// SLENDER_IL_PAD (bit 0: IQ4_XS 5 columns as 6; default on, 0 off): bitwise, see native_mmvq_il_kernel
int il_pad() {
    static const int v = [] { const char* e = std::getenv("SLENDER_IL_PAD"); return e != nullptr ? std::atoi(e) : 1; }();
    return v;
}

template <typename I, int R>
void launch_il(const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols, cudaStream_t s, int pf) {
    const auto* w = static_cast<const typename I::F::Block*>(weights);
    const unsigned blocks = unsigned(((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {   // 143-dense: one column reads the plain q8_1 blocks (x_il is then the caller's x_q8_1)
        launch_il_one<I, 1, R>(blocks, w, static_cast<const int*>(x_il), nullptr, y, n_in, n_out, s, pf);
        return;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int* xq = I::PM ? parts.pm : parts.bm;
    const float* xd = parts.d;
    switch (ncols) {
#define SLENDER_IL_CASE(N) case N: launch_il_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        SLENDER_IL_CASE(2) SLENDER_IL_CASE(3) SLENDER_IL_CASE(4)
#undef SLENDER_IL_CASE
        // 147-verify: 5..8 columns (the cp = 8 copy) at 1 or 2 rows a warp; launch_il_rows maps 4 rows to 2 there
#define SLENDER_IL_CASE(N) case N: if constexpr (R <= 2) launch_il_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        SLENDER_IL_CASE(6) SLENDER_IL_CASE(7) SLENDER_IL_CASE(8)
#undef SLENDER_IL_CASE
    case 5:
        if constexpr (R <= 2) {
            if constexpr (std::is_same_v<I, IlIQ4XS>) {
                if ((il_pad() & 1) != 0) { launch_il_one<I, 6, R, 5>(blocks, w, xq, xd, y, n_in, n_out, s, 0); break; }
            }
            launch_il_one<I, 5, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf);
        }
        break;
        default: throw std::invalid_argument("native_mmvq_il requires 1 <= ncols <= 8");
    }
}

template <typename I>
void launch_il_rows(int r, const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    int pf_rows = 0;
    const int pf = il_pf_for(I::F::TYPE, ncols, n_out, &pf_rows);
    if (pf_rows != 0) r = pf_rows;   // the pf table measured its rows with its kernel
    if ((ncols > 4 || std::is_same_v<I, IlQ80>) && r == 4) r = 2;   // 5..8 columns / Q8_0: 1 or 2 rows a warp
    switch (r) {
    case 1: launch_il<I, 1>(weights, x_il, y, n_in, n_out, ncols, s, pf); break;
    case 4:
        if constexpr (!std::is_same_v<I, IlQ80>) launch_il<I, 4>(weights, x_il, y, n_in, n_out, ncols, s, pf);
        break;
    default: launch_il<I, 2>(weights, x_il, y, n_in, n_out, ncols, s, pf); break;
    }
}

// The interleaved copy (native_mmvq.hpp) of columns already quantized into plain q8_1 blocks, whoever wrote them (the
// quantizer, a fused norm): the same bytes, one int of a block a thread.
__global__ void native_q8_1_interleave_kernel(const Q81Block* y_, int* bm_, int* pm_,
                                              float* dl_, int nb, int n_total, int cp) {
    const Q81Block* SLENDER_PDL_RESTRICT y = y_;
    int* SLENDER_PDL_RESTRICT bm = bm_;
    int* SLENDER_PDL_RESTRICT pm = pm_;
    float* SLENDER_PDL_RESTRICT dl = dl_;
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int c = i / (nb * 8), r = i - c * nb * 8, b = r / 8, p = r % 8;
    pdl_wait();
    if (i >= n_total) return;
    const Q81Block& blk = y[std::size_t(c) * nb + b];
    const int q = reinterpret_cast<const int*>(blk.qs)[p];
    bm[(std::size_t(b) * 8 + p) * cp + c] = q;
    pm[(std::size_t(p) * nb + b) * cp + c] = q;
    if (p == 0) dl[std::size_t(b) * cp + c] = __low2float(blk.ds);
    pdl_trigger();
}

// native_quantize_q8_1_kernel and native_q8_1_interleave_kernel in one launch: the same q8_1 blocks, and the
// interleaved copy's ints and scales (an int is four codes, gathered from lanes 4p..4p+3 with two shuffles).
__global__ void native_quantize_q8_1_il_kernel(const float* x_, Q81Block* y_,
                                               int* bm_, int* pm_, float* dl_,
                                               int n_in, int n_total, int cp) {
    const float* SLENDER_PDL_RESTRICT x = x_;
    Q81Block* SLENDER_PDL_RESTRICT y = y_;
    int* SLENDER_PDL_RESTRICT bm = bm_;
    int* SLENDER_PDL_RESTRICT pm = pm_;
    float* SLENDER_PDL_RESTRICT dl = dl_;
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    const int lane = int(threadIdx.x) & 31;
    const int nb = n_in / Q8K, c = i / n_in, b = (i - c * n_in) / Q8K, pp = lane >> 2;
    pdl_wait();
    if (i >= n_total) return;   // n_total is a multiple of 32: only whole warps return
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    const auto ds = q8_1_ds(d, sum);
    if (i % Q8K == 0) y[i / Q8K].ds = ds;
    unsigned v = unsigned(uint8_t(q)) << (8 * (lane & 3));
    v |= __shfl_xor_sync(0xffffffffu, v, 1);
    v |= __shfl_xor_sync(0xffffffffu, v, 2);
    if ((lane & 3) == 0) {
        bm[(std::size_t(b) * 8 + pp) * cp + c] = int(v);
        pm[(std::size_t(pp) * nb + b) * cp + c] = int(v);
    }
    if (lane == 0) dl[std::size_t(b) * cp + c] = __low2float(ds);
    pdl_trigger();
}

#endif  // !__HIPCC__

// Fast GPU AOS->SoA repack kernel (32 Q8_0 blocks/CTA, 8 threads/block -> coalesced 128B writes, 0-ULP exact).
__global__ void __launch_bounds__(256)
q8_0_aos_to_soa_kernel(const uint8_t* __restrict__ src, int8_t* __restrict__ dst_qs,
                       uint16_t* __restrict__ dst_d, std::size_t n_blocks) {
    const std::size_t b = (std::size_t(blockIdx.x) << 5) + (std::size_t(threadIdx.x) >> 3);
    if (b >= n_blocks) return;
    const int w = int(threadIdx.x) & 7;
    const uint8_t* bp = src + b * 34u;
    const uint16_t lo = *reinterpret_cast<const uint16_t*>(bp + 2 + 4 * w);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(bp + 4 + 4 * w);
    *reinterpret_cast<uint32_t*>(dst_qs + b * 32u + 4 * w) = uint32_t(lo) | (uint32_t(hi) << 16);
    if (w == 0) dst_d[b] = *reinterpret_cast<const uint16_t*>(bp);
}

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}


#if defined(SLENDER_HIP_GFX906)
// ---- AMD (wave64) layout: one wavefront per R rows, four wavefronts per block, the row's blocks strided over the
// 64 lanes exactly as the CUDA kernels stride them over a block (kbx = lane / T, stride 64 / T), and a 64-lane
// butterfly instead of the LDS partials and __syncthreads of the one-block-per-row layout: on gfx906 a block per
// 2 KB row spent most of its time being launched and joined.  The SAME kernel serves every column count 1..8, so a
// column's sums do not depend on how many columns (verify tokens) ride along.  SLENDER_MMVQ_WAVE=0: the CUDA layout.
bool g_wave_off = std::getenv("SLENDER_MMVQ_WAVE") && std::string(std::getenv("SLENDER_MMVQ_WAVE")) == "0";
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_mmvq_wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPIW = 64 / F::T;
    static_assert(64 % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = v;
        }
}
template<typename F, int NCOLS>
void wave_launch_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    constexpr int R = 1;
    const unsigned blocks = unsigned((std::size_t(n_out) + 4 * R - 1) / (4 * R));
    native_mmvq_wave_kernel<F, NCOLS, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
}
template<typename F>
void wave_launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: wave_launch_n<F, 1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 2: wave_launch_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: wave_launch_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: wave_launch_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: wave_launch_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: wave_launch_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: wave_launch_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: wave_launch_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
#if SLENDER_VERIFY_MAX_T > 8
        case 9: wave_launch_n<F, 9>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 10: wave_launch_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 11: wave_launch_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 12: wave_launch_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); break;
#if SLENDER_VERIFY_MAX_T > 12
        case 13: wave_launch_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 14: wave_launch_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 15: wave_launch_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 16: wave_launch_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ (wave) requires 1 <= ncols <= MAX_NCOLS");
    }
}
#define SLENDER_WAVE_MMVQ(...) \
    if (!g_wave_off) { wave_launch<__VA_ARGS__>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }
#else
#define SLENDER_WAVE_MMVQ(...)
#endif

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    SLENDER_WAVE_MMVQ(SmallTraits<Weight, Qi>)
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// SLENDER_Q8_SM60=1 (opt-in, written for Pascal GP100): every Q8_0 dense matrix and the head get the packed planes
// below and run q8sm60::kernel on them (q8_sm60.cuh) instead of the exact kernels.
bool q8_sm60_on() {
#if defined(__HIPCC__)
    return false;   // a CUDA kernel for one NVIDIA chip: HIP builds never compile it
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_Q8_SM60");
        const bool yes = v && v[0] == '1' && v[1] == '\0';
        if (yes) std::fprintf(stderr, "slender q8 sm60: Q8_0 decode GEMVs on the Pascal kernel (SLENDER_Q8_SM60=1)\n");
        return yes;
    }();
    return on;
#endif
}
#if !defined(__HIPCC__)
#include "q8_sm60.cuh"
#endif

// ============================ SLENDER_Q8_PACKED=1: the packed Q8_0 decode layout (opt-in) ============================
//
// A lossless load-time repack of a Q8_0 matrix: the SAME int8 values in a qs plane (row-major, n_in bytes per row)
// followed by the SAME fp16 scales in a d plane (row-major, n_in / 32 per row) - no requantization, same bytes.
// The GGUF's 34-byte blocks leave every int 2-byte aligned (load_int_b2 = two 16-bit loads); the planes give each
// thread one aligned 8-byte run, read with streaming (non-temporal) loads. Every thread owns exactly the bytes of
// the ncols = 1 / multi-column EXACT layout (block kbx = tid / 4 + 32 i, ints 2 (tid % 4) and +1), accumulates them
// in the same order with the same expression, and the cross-warp sum and XOR tree are the same: every output is
// BITWISE equal to native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>.
// Eligible: 1024 <= n_in <= 4096 and n_out >= 2048, run as 640 persistent workgroups (a grid-stride over rows, two
// partial buffers). Measured on gfx1151 (S26, 8 real UD-IQ4_XS layers per shape, paired, 1-5 columns): 2560 ->
// 6144/10240/12288 +10-12% per call (engine trace: -10.7% on those calls). 6144 -> 2560 (one workgroup per row)
// was +2-4% standalone but -3% in the engine, and rows < 2048 lose: neither is packed.
#if defined(__HIPCC__)
#define SLENDER_Q8P_LOAD(p) __builtin_nontemporal_load(p)
#else
#define SLENDER_Q8P_LOAD(p) __ldcs(p)
#endif
constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q8_0_packed_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 32;
    const int kqs = 2 * (tid % 4);
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 4; kbx < nb; kbx += 2 * WARPS * WARP / 8) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int* p = reinterpret_cast<const int*>(qs + block * 32) + kqs;
            const int v0 = SLENDER_Q8P_LOAD(p);
            const int v1 = SLENDER_Q8P_LOAD(p + 1);
            const float d0 = dpl[block];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * nb + kbx;
                const int* u = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
                sumi = SLENDER_DP4A(v0, u[kqs], sumi);
                sumi = SLENDER_DP4A(v1, u[kqs + 1], sumi);
                const float d1 = __low2float(xb->ds);
                tmp[j] += d0 * d1 * float(sumi);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 SLENDER_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

struct Q8Packed { const int8_t* qs; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q8Packed>& q8_packed_registry() {
    static std::unordered_map<const void*, Q8Packed> registry;
    return registry;
}

template<int NCOLS>
void q8_packed_launch(const Q8Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
#if !defined(__HIPCC__)
    if (q80_coalesced_on() && ((reinterpret_cast<std::uintptr_t>(w.qs) & 15u) == 0) && (w.n_in % 32) == 0) {
        const auto* du = reinterpret_cast<const uint16_t*>(w.d);
        if constexpr (NCOLS <= 8) {
            const int sms = il_sms();
            // Dynamic WPR (1 vs 2 vs 4) scaled to sm_count: N=2048 out_proj (K=4096) gets WPR=4 (2048 CTAs) on
            // >=48-SM GPUs (60-SM 4070 Ti) and WPR=2 (1024 CTAs) on 36-SM 5060 Ti -> full saturation & minimal wave tail!
            int wpr = 1;
            if (w.n_in >= 2048 && (w.n_in % 2048) == 0 && w.n_out <= 2048) {
                wpr = (sms >= 48) ? 4 : 2;
            } else if (w.n_in >= 1024 && (w.n_in % 1024) == 0 && w.n_out < 8 * sms) {
                wpr = 2;
            }
            if (wpr == 4) {
                launch_pdl(k_q8s_wpr_split_kernel<NCOLS, 4>, dim3(unsigned(w.n_out)), dim3(4 * WARP), 0, s,
                           w.qs, du, x, y, w.n_in, w.n_out);
                return;
            }
            if (wpr == 2) {
                const unsigned blocks = unsigned((w.n_out + 1) / 2);
                launch_pdl(k_q8s_wpr_split_kernel<NCOLS, 2>, dim3(blocks), dim3(4 * WARP), 0, s,
                           w.qs, du, x, y, w.n_in, w.n_out);
                return;
            }
            Q8Segs g{};
            g.q[0] = w.qs; g.d[0] = du; g.out[0] = y; g.end[0] = w.n_out; g.stride[0] = w.n_out;
            const int r = (NCOLS <= 4 && w.n_out >= 2048 && (w.n_out / 2) >= 2 * sms) ? 2 : 1;
            if (r == 2) {
                const unsigned blocks = unsigned(((w.n_out + 1) / 2 + 3) / 4);
                launch_pdl(k_q8s_wpr1_kernel<NCOLS, 2, false>, dim3(blocks), dim3(4 * WARP), 0, s,
                           g, w.n_out, w.n_in, x);
            } else {
                const unsigned blocks = unsigned((w.n_out + 3) / 4);
                launch_pdl(k_q8s_wpr1_kernel<NCOLS, 1, false>, dim3(blocks), dim3(4 * WARP), 0, s,
                           g, w.n_out, w.n_in, x);
            }
            return;
        } else {
            Q8Segs g{};
            g.q[0] = w.qs; g.d[0] = du; g.out[0] = y; g.end[0] = w.n_out; g.stride[0] = w.n_out;
            const unsigned blocks = unsigned((w.n_out + 3) / 4);
            launch_pdl(k_q8s_wide_kernel<16, false>, dim3(blocks), dim3(4 * WARP), 0, s,
                       g, w.n_out, w.n_in, x, NCOLS);
            return;
        }
    }
#endif
    const bool persist = w.n_in <= Q8P_PERSIST_MAX_IN;
    const int grid = persist ? (std::min)(w.n_out, Q8P_PERSIST_GRID) : w.n_out;
    if (s26_tsum_on())
        native_q8_0_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                          persist ? grid : w.n_out);
    else
        native_q8_0_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                    persist ? grid : w.n_out);
}

bool q8_packed_shape(int n_in, int n_out) {   // the shapes native_q8_0_packed_kernel was measured on
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= 2 * WARPS * WARP / 8 && n_in <= Q8P_PERSIST_MAX_IN &&
           n_out >= 2048;
}

bool q8_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q8_packed_registry();
#if !defined(__HIPCC__)
    if (q8_sm60_on() && !registry.empty()) {
        const auto found = registry.find(weights);
        if (found != registry.end() && found->second.n_in == n_in && found->second.n_out == n_out) {
            validate_pointer(x_q8_1);
            validate_pointer(y);
            validate_stream(stream);
            // (the kernel takes at most q8sm60::MAX_COLS columns; a 9..16-row window is run in passes, each column bitwise
            // the one-column result, as native_mmvq does for more than MAX_NCOLS)
            bool all = true;
            for (int j = 0; all && j < ncols; j += q8sm60::MAX_COLS) {
                const int nj = ncols - j < q8sm60::MAX_COLS ? ncols - j : q8sm60::MAX_COLS;
                all = q8sm60::launch(found->second.qs, found->second.d,
                                     static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * std::size_t(n_in / Q8K),
                                     y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, static_cast<cudaStream_t>(stream));
            }
            if (all) {
                launch_check();
                return true;
            }
            // a shape the Pascal kernel declines: the exact packed kernel only where it was measured, else the GGUF layout
            if (!q8_packed_shape(n_in, n_out)) return false;
        }
    }
#endif
    if (registry.empty() || (ncols > 1 && !g_multi_exact)) return false;   // packed = the EXACT layout only
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q8_packed_launch<1>(found->second, x, y, s); break;
        case 2: q8_packed_launch<2>(found->second, x, y, s); break;
        case 3: q8_packed_launch<3>(found->second, x, y, s); break;
        case 4: q8_packed_launch<4>(found->second, x, y, s); break;
        case 5: q8_packed_launch<5>(found->second, x, y, s); break;
        case 6: q8_packed_launch<6>(found->second, x, y, s); break;
        case 7: q8_packed_launch<7>(found->second, x, y, s); break;
        case 8: q8_packed_launch<8>(found->second, x, y, s); break;
#if SLENDER_VERIFY_MAX_T > 8
        case 9: q8_packed_launch<9>(found->second, x, y, s); break;
        case 10: q8_packed_launch<10>(found->second, x, y, s); break;
        case 11: q8_packed_launch<11>(found->second, x, y, s); break;
        case 12: q8_packed_launch<12>(found->second, x, y, s); break;
#if SLENDER_VERIFY_MAX_T > 12
        case 13: q8_packed_launch<13>(found->second, x, y, s); break;
        case 14: q8_packed_launch<14>(found->second, x, y, s); break;
        case 15: q8_packed_launch<15>(found->second, x, y, s); break;
        case 16: q8_packed_launch<16>(found->second, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}


// ============================ SLENDER_Q6_PACKED=1: the packed Q6_K head layout (opt-in) ============================
//
// The output heads (the main head, 248320 rows, and the MTP draft head's row subset) are Q6_K matrices of 2560-wide
// rows: 10 blocks of 210 bytes each, so every int load is 2-byte aligned and a row is 2100 bytes. The packed copy
// holds the SAME bytes as four planes - ql (128 B per block), qh (64 B), scales (16 B), d (2 B) - so a thread's
// two words are aligned dword loads (non-temporal). Thread ownership (block tid / 32 + 4 i, word tid % 32), the
// q6_q8_dot_impl expression, the per-thread order and the reduction are those of native_q6_k_mmvq_kernel<false> /
// native_mmvq_multi_kernel<Q6KTraits, NC, 4, 1>: every output is bitwise equal. Persistent workgroups.
int g_q6p_grid_override = 0;   // the self-test's grid sweep (SLENDER_Q6P_SELFTEST=2)
int q6p_grid() {
    if (g_q6p_grid_override > 0) return g_q6p_grid_override;
    static const int grid = [] {
        const char* v = std::getenv("SLENDER_Q6P_GRID");
        const int g = v ? std::atoi(v) : 0;
        return g > 0 ? g : 640;
    }();
    return grid;
}

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_packed_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                          const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs % 8;
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = SLENDER_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = SLENDER_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int8_t* scales = sc + block * 16 + scale_offset;
            const float d = dpl[block];
            const int kby = kbx * 8;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kby;
                int u[2];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    u[i] = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[iqs % 8];
                    d8[i] = __low2float(xb[bq8_offset + 2 * i].ds);
                }
                tmp[j] += q6_q8_dot_impl(vl, vh, u, scales, d, d8);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 SLENDER_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

bool g_q6_bypass = false;   // the load-time self-test times the GGUF-layout kernels with the copy registered

// the packed planes of one Q6_K matrix (owned: allocated by native_q6_k_pack, freed by native_q6_k_unpack)
struct Q6Packed { void* base; const int* ql; const int* qh; const int8_t* sc; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q6Packed>& q6_packed_registry() {
    static std::unordered_map<const void*, Q6Packed> registry;
    return registry;
}

template<int NCOLS>
void q6_packed_launch(const Q6Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (s26_tsum_on())
        native_q6_k_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                          w.n_out, grid);
    else
        native_q6_k_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                    w.n_out, grid);
}

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q6_packed_launch<1>(found->second, x, y, s); break;
        case 2: q6_packed_launch<2>(found->second, x, y, s); break;
        case 3: q6_packed_launch<3>(found->second, x, y, s); break;
        case 4: q6_packed_launch<4>(found->second, x, y, s); break;
        case 5: q6_packed_launch<5>(found->second, x, y, s); break;
        case 6: q6_packed_launch<6>(found->second, x, y, s); break;
        case 7: q6_packed_launch<7>(found->second, x, y, s); break;
        case 8: q6_packed_launch<8>(found->second, x, y, s); break;
#if SLENDER_VERIFY_MAX_T > 8
        case 9: q6_packed_launch<9>(found->second, x, y, s); break;
        case 10: q6_packed_launch<10>(found->second, x, y, s); break;
        case 11: q6_packed_launch<11>(found->second, x, y, s); break;
        case 12: q6_packed_launch<12>(found->second, x, y, s); break;
#if SLENDER_VERIFY_MAX_T > 12
        case 13: q6_packed_launch<13>(found->second, x, y, s); break;
        case 14: q6_packed_launch<14>(found->second, x, y, s); break;
        case 15: q6_packed_launch<15>(found->second, x, y, s); break;
        case 16: q6_packed_launch<16>(found->second, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}
} // namespace

bool native_q8_0_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("SLENDER_Q8_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled || q8_sm60_on();
}

bool native_q8_0_packed_eligible(int n_in, int n_out) {
    if (q8_sm60_on()) return n_in >= 128 && n_in % 32 == 0 && n_out > 0;   // the Pascal kernel takes any of them
    return q8_packed_shape(n_in, n_out);
}

namespace {
// packed copies made here (the head), freed by release; null: packed in place (release only unregisters it)
std::unordered_map<const void*, void*>& q8_sm60_owned() {
    static std::unordered_map<const void*, void*> owned;
    return owned;
}
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet);
} // namespace

bool native_q8_0_sm60_pack(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, false);
}
bool native_q8_0_sm60_pack_quiet(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, true);
}

namespace {
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what; (void) quiet;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    if (q8_packed_registry().count(weights)) return true;
    const std::size_t count = std::size_t(n_in / 32) * std::size_t(n_out);
    const std::size_t bytes = count * 34;
    void* packed = nullptr;
    if (cudaMalloc(&packed, bytes) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "slender q8 sm60: no VRAM for the packed %s (%.0f MiB); it keeps the GGUF layout\n", what,
                     double(bytes) / 1048576.0);
        return false;
    }
    auto* qs = static_cast<int8_t*>(packed);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    q8sm60::pack_kernel<<<unsigned((count + 255) / 256), 256>>>(static_cast<const Q80Block*>(weights), qs, d, count);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        cudaFree(packed);
        std::fprintf(stderr, "slender q8 sm60: packing the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    q8_packed_registry()[weights] = Q8Packed{qs, d, n_in, n_out};
    q8_sm60_owned()[weights] = packed;
    if (!quiet)
        std::fprintf(stderr, "slender q8 sm60: packed %s (%d x %d, %.0f MiB more VRAM)\n", what, n_out, n_in,
                     double(bytes) / 1048576.0);
    return true;
#endif
}
} // namespace

void native_q8_0_sm60_release(const void* weights) {
    auto& owned = q8_sm60_owned();
    const auto it = owned.find(weights);
    if (it == owned.end()) return;
    q8_packed_registry().erase(weights);
    if (it->second) cudaFree(it->second);
    owned.erase(it);
}

void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const auto* blocks = static_cast<const Q80Block*>(gguf_blocks);
    auto* qs = static_cast<int8_t*>(out);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    const std::size_t count = std::size_t(n_in / 32) * n_out;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32, blocks[b].qs, 32);
        std::memcpy(d + b, &blocks[b].d, sizeof(half));
    }
}

void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    validate_pointer(gguf_weights);
    validate_pointer(packed);
    if (!native_q8_0_packed_eligible(n_in, n_out)) throw std::invalid_argument("Q8_0 packed: ineligible shape");
    const auto* qs = static_cast<const int8_t*>(packed);
    q8_packed_registry()[gguf_weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
}

void native_q8_0_packed_unregister(const void* gguf_weights) { q8_packed_registry().erase(gguf_weights); }

bool native_q8s_inplace_enabled() {
#if defined(__HIPCC__)
#if defined(SLENDER_HIP_GFX906)
    return false;
#else
    return hip_dense_gemv_q8s_enabled();
#endif
#else
    static const bool enabled = [] {
        const char* v = std::getenv("SLENDER_Q8S_INPLACE");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        const char* leg = std::getenv("SLENDER_Q8_SOA_INPLACE");
        if (leg != nullptr && leg[0] != '\0') return std::atoi(leg) != 0;
        if (native_q8_0_packed_enabled()) return false;
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            slender::cc_major_of(maj) >= 8) {
            return true;
        }
        (void) cudaGetLastError();
        return false;
    }();
    return enabled;
#endif
}

bool native_q8_0_soa_lookup(const void* weights, Q8SoaView& out) {
    out = Q8SoaView{};
    if (!weights) return false;
    auto& registry = q8_packed_registry();
    if (registry.empty()) return false;
    const auto it = registry.find(weights);
    if (it == registry.end()) return false;
    out.qs = it->second.qs;
    out.d = reinterpret_cast<const uint16_t*>(it->second.d);
    out.n_in = it->second.n_in;
    out.n_out = it->second.n_out;
    return true;
}

bool native_q8_0_soa_pack_in_place_gpu(void* weights, int n_in, int n_out,
                                       void* scratch, std::size_t scratch_bytes, void* stream) {
#if defined(__HIPCC__) && defined(SLENDER_HIP_GFX906)
    (void) weights; (void) n_in; (void) n_out; (void) scratch; (void) scratch_bytes; (void) stream;
    return false;
#else
    if (!weights || !scratch || n_in <= 0 || (n_in % 32) != 0 || n_out <= 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(weights) & 15u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(scratch) & 15u) != 0) return false;
    if (q8_packed_registry().count(weights)) return true;
    const std::size_t n_blocks = std::size_t(n_in / 32) * std::size_t(n_out);
    const std::size_t bytes = n_blocks * 34u;
    if (bytes > scratch_bytes) return false;
    auto* dst_qs = static_cast<int8_t*>(scratch);
    auto* dst_d = reinterpret_cast<uint16_t*>(dst_qs + std::size_t(n_in) * std::size_t(n_out));
    const unsigned grid = unsigned((n_blocks + 31u) / 32u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    q8_0_aos_to_soa_kernel<<<grid, 256, 0, cs>>>(static_cast<const uint8_t*>(weights), dst_qs, dst_d, n_blocks);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpyAsync(weights, scratch, bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const auto* qs = static_cast<const int8_t*>(weights);
    q8_packed_registry()[weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
    return true;
#endif
}

bool native_q8_0_soa_pack_in_place(void* weights, int n_in, int n_out) {
#if defined(__HIPCC__) && defined(SLENDER_HIP_GFX906)
    (void) weights; (void) n_in; (void) n_out;
    return false;
#else
    if (!weights || n_in <= 0 || (n_in % 32) != 0 || n_out <= 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(weights) & 15u) != 0) return false;
    if (q8_packed_registry().count(weights)) return true;
    const std::size_t bytes = std::size_t(n_in / 32) * std::size_t(n_out) * 34;
    std::vector<uint8_t> blocks(bytes), planes(bytes);
    if (cudaMemcpy(blocks.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    native_q8_0_pack_host(blocks.data(), planes.data(), n_in, n_out);
    if (cudaMemcpy(weights, planes.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaMemcpy(weights, blocks.data(), bytes, cudaMemcpyHostToDevice);
        (void) cudaGetLastError();
        return false;
    }
    const auto* qs = static_cast<const int8_t*>(weights);
    q8_packed_registry()[weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
    return true;
#endif
}

bool native_q8_0_sm60_pack_in_place(void* weights, int n_in, int n_out, const char* what) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    if (q8_packed_registry().count(weights)) return true;
    // The GGUF blocks are gone afterwards, so only where q8_packed_mmvq can never fall back to the GGUF-layout kernels
    // (every column count fits the kernel's shared-memory planes) and its 16-byte weight loads stay aligned
    if (q8sm60::smem_bytes(q8sm60::MAX_COLS, n_in) > q8sm60::MAX_SMEM || reinterpret_cast<std::uintptr_t>(weights) % 16 != 0)
        return native_q8_0_sm60_pack(weights, n_in, n_out, what);
    const std::size_t bytes = std::size_t(n_in / 32) * std::size_t(n_out) * 34;   // both layouts: 34 bytes per 32
    std::vector<uint8_t> blocks(bytes), planes(bytes);
    if (cudaMemcpy(blocks.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "slender q8 sm60: reading the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    native_q8_0_pack_host(blocks.data(), planes.data(), n_in, n_out);
    if (cudaMemcpy(weights, planes.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        // a partial write leaves neither layout: put the blocks back
        const bool restored = cudaMemcpy(weights, blocks.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        cudaGetLastError();
        std::fprintf(stderr, "slender q8 sm60: writing the packed %s failed; %s\n", what,
                     restored ? "it keeps the GGUF layout" : "its GGUF blocks could not be restored either");
        return false;
    }
    native_q8_0_packed_register(weights, weights, n_in, n_out);
    q8_sm60_owned()[weights] = nullptr;
    return true;   // the caller says what it packed
#endif
}

bool native_q6_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("SLENDER_Q6_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what) {
    if (!weights || n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    if (q6_packed_registry().count(weights)) return true;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    if (cudaMemcpy(host.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return false; }
    // planes: ql | qh | scales | d, each 256-byte aligned
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    void* dev = nullptr;
    if (cudaMalloc(&dev, total) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMemcpy(dev, packed.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev); cudaGetLastError(); return false;
    }
    auto* base = static_cast<uint8_t*>(dev);
    q6_packed_registry()[weights] = Q6Packed{dev, reinterpret_cast<const int*>(base),
                                             reinterpret_cast<const int*>(base + o_qh),
                                             reinterpret_cast<const int8_t*>(base + o_sc),
                                             reinterpret_cast<const half*>(base + o_d), n_in, n_out};
    std::fprintf(stderr, "slenderengine: SLENDER_Q6_PACKED=1 packed the %s (%d x %d, +%.1f MiB)\n", what, n_out, n_in,
                 total / 1048576.0);
    // SLENDER_Q6P_SELFTEST=1: bitwise check against the GGUF-layout kernels (1..4 columns) and paired timings
    if (const char* v = std::getenv("SLENDER_Q6P_SELFTEST"); v && (v[0] == '1' || v[0] == '2')) {
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        const int nq = n_in / Q8K;
        std::vector<Q81Block> hx(std::size_t(4) * nq);
        uint32_t r = 12345u;
        for (auto& blk : hx) {
            for (auto& q : blk.qs) { r = r * 1664525u + 1013904223u; q = int8_t(int((r >> 24) & 255u) - 128); }
            r = r * 1664525u + 1013904223u;
            blk.ds = __floats2half2_rn(0.001f + float(r >> 8) * 1e-9f, 0.0f);
        }
        void *dx = nullptr, *ya = nullptr, *yb = nullptr;
        cudaMalloc(&dx, hx.size() * sizeof(Q81Block));
        cudaMalloc(&ya, std::size_t(4) * n_out * 4);
        cudaMalloc(&yb, std::size_t(4) * n_out * 4);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81Block), cudaMemcpyHostToDevice);
        std::vector<float> a(std::size_t(4) * n_out), c(std::size_t(4) * n_out);
        bool same = true;
        for (int nc = 1; nc <= 4; ++nc) {
            g_q6_bypass = true;
            native_q6_k_mmvq(weights, dx, (float*) ya, n_in, n_out, nc, s);
            g_q6_bypass = false;
            native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(a.data(), ya, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), yb, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            same = same && std::memcmp(a.data(), c.data(), std::size_t(nc) * n_out * 4) == 0;
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int nc : {1, 2, 4}) {
            std::vector<float> tb, tc;
            for (int k = 0; k < 11; ++k) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool cand = (pass == 0) == (k % 2 == 1);
                    g_q6_bypass = !cand;
                    cudaEventRecord(e0, s);
                    for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) (cand ? yb : ya), n_in, n_out, nc, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                    (cand ? tc : tb).push_back(ms * 1000.0f / 5);
                }
            }
            g_q6_bypass = false;
            std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
            std::fprintf(stderr, "slenderengine: Q6_K packed self-test %s ncols %d: GGUF %.1f us (%.1f-%.1f), packed %.1f us "
                         "(%.1f-%.1f), 11 paired samples\n", what, nc, tb[5], tb[0], tb[10], tc[5], tc[0], tc[10]);
        }
        std::fprintf(stderr, "slenderengine: Q6_K packed self-test %s: outputs %s (1-4 columns)\n", what,
                     same ? "BITWISE EQUAL" : "DIFFER");
        if (v[0] == '2') {   // grid sweep of the packed kernel
            for (int grid : {160, 320, 640, 1280, 2560, 5120, 20480}) {
                g_q6p_grid_override = grid;
                for (int nc : {1, 2, 4}) {
                    std::vector<float> tc;
                    for (int k = 0; k < 7; ++k) {
                        cudaEventRecord(e0, s);
                        for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                        tc.push_back(ms * 1000.0f / 5);
                    }
                    std::sort(tc.begin(), tc.end());
                    std::fprintf(stderr, "slenderengine: Q6_K packed grid sweep %s grid %d ncols %d: %.1f us (%.1f-%.1f)\n",
                                 what, grid, nc, tc[3], tc[0], tc[6]);
                }
            }
            g_q6p_grid_override = 0;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dx); cudaFree(ya); cudaFree(yb);
        cudaStreamDestroy(s);
        if (!same) { native_q6_k_unpack(weights); return false; }
    }
    return true;
}

void native_q6_k_unpack(const void* weights) {
    auto& registry = q6_packed_registry();
    const auto found = registry.find(weights);
    if (found == registry.end()) return;
    cudaFree(found->second.base);
    registry.erase(found);
}

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }
int native_mmvq_b6_rows() { return b6_rows_mode(); }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_swiglu_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0,
               static_cast<cudaStream_t>(stream), gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (ncols >= 1 && ncols <= 8 &&
        hip_dense_gemv_q5k(weights, x_q8_1, y, n_in, n_out, ncols, n_out, stream)) {
        return;
    }
#endif
    SLENDER_WAVE_MMVQ(Q5KTraits)
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK <= VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

namespace {
// Turing: Q2_0 one to four columns with one warp per RPW rows.  The exact layout gives each row four warps, a chunk of
// a 64-weight block per thread and a cross-warp reduction; at the engine's 2560 inputs (40 blocks a row) 48 of the 128
// threads have no chunk and the reduction is most of the time (QSA attn_q 2560x12288 at 3 columns: 80 us, 110 GB/s on
// an RTX 2080 Ti).  Here lane l runs the chunks of the exact kernel's threads l, 32+l, 64+l and 96+l in their loop
// order, adds the four sums as warp 0 adds the other warps' partials, then the same warp_sum: every output is bit for
// bit native_q2_0_mmvq_kernel's (one column) and launch_multi's exact layout (two to four).  80 -> 31 us at three
// columns, 37 -> 25 us at one.  SLENDER_Q2_WARP=0 keeps the old kernels; =1 takes this one on any CUDA card.
constexpr int kQ20WarpRows = 4;
template <int NCOLS>
__global__ void __launch_bounds__(WARPS * WARP) q2_0_warp_rows_kernel(const Q20Block* __restrict__ w,
                                                                      const Q81Block* __restrict__ x,
                                                                      float* __restrict__ y, int n_in, int n_out) {
    using F = Q20Traits;
    constexpr int RPW = kQ20WarpRows;
    static_assert(F::T == 2 && F::BPI == WARPS * WARP / 2, "the lanes play the exact layout's threads");
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row0 = (int(blockIdx.x) * WARPS + int(threadIdx.x) / WARP) * RPW;
    if (row0 >= n_out) return;
    const int bpr = n_in / F::DIV, x_stride = n_in / Q8K;
    float acc[NCOLS][RPW];
#pragma unroll
    for (int v = 0; v < WARPS; ++v) {   // the exact kernel's thread WARP * v + lane
        const int tid = WARP * v + lane;
        const int kqs = F::kqs(tid);
        float tmp[NCOLS][RPW] = {};
        for (int kbx = tid / F::T; kbx < bpr; kbx += F::BPI) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                if (row0 + i < n_out) {
                    const F::W wv = F::load(w + std::size_t(row0 + i) * bpr + kbx, kqs);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[j][i] = v == 0 ? tmp[j][i] : acc[j][i] + tmp[j][i];
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const float sum = warp_sum(acc[j][i]);
            if (lane == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        }
}
bool q2_0_warp_rows_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("SLENDER_Q2_WARP"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && slender::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with SLENDER_SM75_PERF=1
    }
    return on[dev] > 0;
}
}  // namespace

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    SLENDER_WAVE_MMVQ(Q20Traits)
#if !defined(__HIPCC__)
    // one column always (bitwise the single-column kernel); two to four only where the exact layout is the one in use
    if (ncols <= 4 && (ncols == 1 || g_multi_exact) && q2_0_warp_rows_on()) {
        const auto* w = static_cast<const Q20Block*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s = static_cast<cudaStream_t>(stream);
        const int warps = (n_out + kQ20WarpRows - 1) / kQ20WarpRows;
        const unsigned blocks = unsigned((warps + WARPS - 1) / WARPS);
        switch (ncols) {
            case 1: q2_0_warp_rows_kernel<1><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 2: q2_0_warp_rows_kernel<2><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 3: q2_0_warp_rows_kernel<3><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            default: q2_0_warp_rows_kernel<4><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
        }
        launch_check();
        return;
    }
#endif
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

namespace {
void native_q2_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    SLENDER_WAVE_MMVQ(Q2KTraits)
    if (ncols > 1) {
        launch_multi<Q2KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q2KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 <= WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}
}  // namespace

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    SLENDER_WAVE_MMVQ(Q3KTraits)
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 <= WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    SLENDER_WAVE_MMVQ(IQ4XSTraits)
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (ncols >= 1 && ncols <= 8 &&
        hip_dense_gemv_q4k(weights, x_q8_1, y, n_in, n_out, ncols, n_out, stream)) {
        return;
    }
#endif
    SLENDER_WAVE_MMVQ(Q4KTraits)
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 <= WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // SLENDER_Q6_PACKED=1 heads
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (ncols >= 1 && ncols <= 8 &&
        hip_dense_gemv_q6k(weights, x_q8_1, y, n_in, n_out, ncols, n_out, stream)) {
        return;
    }
#endif
    SLENDER_WAVE_MMVQ(Q6KTraits)
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 <= 8) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__)
    if (g_multi_exact && il_q40_on() && !(ncols > 8 && ncols <= 16 && mmvq_wide_cols_on())) {
        validate_shape(n_in, ncols, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        const auto s = static_cast<cudaStream_t>(stream);
        const int r = (n_out >= 4096 && n_out / 2 >= 2 * il_sms()) ? 2 : 1;
        if (ncols > 8) {
            const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
            const auto* xb = static_cast<const uint8_t*>(x_q8_1);
            int c0 = 0;
            while (c0 < ncols) {
                const int rem = ncols - c0;
                const int chunk = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
                launch_q4_0_warp<false>(r, weights, xb + std::size_t(c0) * x_col_bytes, nullptr,
                                        y + std::size_t(c0) * std::size_t(n_out), n_in, n_out, chunk, s);
                c0 += chunk;
            }
        } else {
            launch_q4_0_warp<false>(r, weights, x_q8_1, nullptr, y, n_in, n_out, ncols, s);
        }
        launch_check();
        return;
    }
#endif
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

template<int NCOLS>
void q8_0_pair_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                      cudaStream_t s) {
    using F = SmallTraits<Q80Block, 8>;
    const dim3 threads(WARP, WARPS);
    if (s26_tsum_on())
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, true>, dim3(unsigned(2 * n_out)), threads, 0, s,
                   w1, x, y1, n_in, n_out, w2, y2);
    else
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true>, dim3(unsigned(2 * n_out)), threads, 0, s,
                   w1, x, y1, n_in, n_out, w2, y2);
}

bool native_mmvq_q8s_segs(const Q8SegDesc* segs, int n_segs, const void* x_q8_1,
                          int n_in, int ncols, void* stream) {
#if defined(__HIPCC__)
#if defined(SLENDER_HIP_GFX906)
    (void) segs; (void) n_segs; (void) x_q8_1; (void) n_in; (void) ncols; (void) stream;
    return false;
#else
    if (!g_multi_exact) return false;
    return hip_dense_gemv_q8s_segs(segs, n_segs, x_q8_1, n_in, ncols, stream);
#endif
#else
    if (!segs || n_segs < 1 || n_segs > Q8S_MAX_SEGS || !x_q8_1 || !stream ||
        n_in <= 0 || (n_in % 32) != 0 || ncols < 1 || ncols > 16 || !g_multi_exact || !q80_coalesced_on()) {
        return false;
    }
    auto& reg = q8_packed_registry();
    if (reg.empty()) return false;
    Q8Segs g{};
    int total_rows = 0;
    for (int i = 0; i < n_segs; ++i) {
        if (!segs[i].weights || !segs[i].y || segs[i].n_out <= 0) return false;
        const auto it = reg.find(segs[i].weights);
        if (it == reg.end() || it->second.n_in != n_in || it->second.n_out != segs[i].n_out) return false;
        if ((reinterpret_cast<std::uintptr_t>(it->second.qs) & 15u) != 0) return false;
        g.q[i] = it->second.qs;
        g.d[i] = reinterpret_cast<const uint16_t*>(it->second.d);
        g.out[i] = segs[i].y;
        total_rows += segs[i].n_out;
        g.end[i] = total_rows;
        g.stride[i] = segs[i].n_out;
    }
    for (int i = n_segs; i < Q8S_MAX_SEGS; ++i) {
        g.q[i] = g.q[n_segs - 1];
        g.d[i] = g.d[n_segs - 1];
        g.out[i] = g.out[n_segs - 1];
        g.end[i] = total_rows;
        g.stride[i] = g.stride[n_segs - 1];
    }
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols <= 8) {
        const int r = (ncols <= 4 && total_rows >= 2048 && (total_rows / 2) >= 2 * il_sms()) ? 2 : 1;
        auto dispatch_seg = [&]<int NC>() {
            if (r == 2) {
                const unsigned blocks = unsigned(((total_rows + 1) / 2 + 3) / 4);
                launch_pdl(k_q8s_wpr1_kernel<NC, 2, true>, dim3(blocks), dim3(4 * WARP), 0, s,
                           g, total_rows, n_in, x);
            } else {
                const unsigned blocks = unsigned((total_rows + 3) / 4);
                launch_pdl(k_q8s_wpr1_kernel<NC, 1, true>, dim3(blocks), dim3(4 * WARP), 0, s,
                           g, total_rows, n_in, x);
            }
        };
        switch (ncols) {
            case 1: dispatch_seg.template operator()<1>(); break;
            case 2: dispatch_seg.template operator()<2>(); break;
            case 3: dispatch_seg.template operator()<3>(); break;
            case 4: dispatch_seg.template operator()<4>(); break;
            case 5: dispatch_seg.template operator()<5>(); break;
            case 6: dispatch_seg.template operator()<6>(); break;
            case 7: dispatch_seg.template operator()<7>(); break;
            default: dispatch_seg.template operator()<8>(); break;
        }
    } else {
        const unsigned blocks = unsigned((total_rows + 3) / 4);
        launch_pdl(k_q8s_wide_kernel<16, true>, dim3(blocks), dim3(4 * WARP), 0, s,
                   g, total_rows, n_in, x, ncols);
    }
    launch_check();
    return true;
#endif
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__)
    if (ggml_type == 8 && n_out >= 256 && ncols >= dense_i8_tc_min_t() && ncols <= 64 &&
        n_in > 0 && (n_in % 256) == 0 && w1 && w2 && x_q8_1 && y1 && y2 && stream &&
        dense_i8_tc_decode_enabled() && dense_i8_tc_fuse_enabled()) {
        const auto& reg = q8_packed_registry();
        if (reg.empty() || (!reg.count(w1) && !reg.count(w2))) {
            const DenseQ8Seg segs[2] = {{w1, y1, n_out}, {w2, y2, n_out}};
            if (dense_i8_tc_q8_multi(segs, 2, x_q8_1, n_in, ncols, stream)) {
                slender::dispatch::kernel(slender::dispatch::kDense, 31, ggml_type, n_in, n_out * 2, ncols);
                return true;
            }
        }
    }
#endif
    const int max_pair_cols = (ggml_type == 8 && mmvq_wide_cols_on()) ? 16 : 8;
    if (!g_multi_exact || ncols < 1 || ncols > max_pair_cols || n_out <= 0 || n_in <= 0 || n_in % 32 != 0 ||
        !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream)
        return false;
    const auto s = static_cast<cudaStream_t>(stream);
#if !defined(__HIPCC__)
    if (ggml_type == 8 && q80_coalesced_on()) {
        const auto& reg = q8_packed_registry();
        const auto it1 = reg.find(w1);
        const auto it2 = reg.find(w2);
        if (it1 != reg.end() || it2 != reg.end()) {
            if (it1 != reg.end() && it2 != reg.end()) {
                const Q8SegDesc segs[2] = {{w1, y1, n_out}, {w2, y2, n_out}};
                return native_mmvq_q8s_segs(segs, 2, x_q8_1, n_in, ncols, stream);
            }
            return false;
        }
        const auto* a = static_cast<const Q80Block*>(w1);
        const auto* b = static_cast<const Q80Block*>(w2);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        if (ncols > 8) {
            launch_q8_0_warp_plain_wide(a, x, y1, n_in, n_out, ncols, s, b, y2);
        } else {
            const int r = (n_out >= 2048 && n_in / 32 > 16 && (2 * n_out) / 2 >= 2 * il_sms()) ? 2 : 1;
            if (r == 2) launch_q8_0_warp_plain_cols<2>(a, x, y1, n_in, n_out, ncols, s, b, y2);
            else launch_q8_0_warp_plain_cols<1>(a, x, y1, n_in, n_out, ncols, s, b, y2);
        }
        launch_check();
        return true;
    }
    if (ggml_type == 2 && il_q40_on() && ncols <= 8) {
        const int r = (n_out >= 4096 && (2 * n_out) / 2 >= 2 * il_sms()) ? 2 : 1;
        launch_q4_0_warp<false>(r, w1, x_q8_1, nullptr, y1, n_in, n_out, ncols, s, w2, y2);
        launch_check();
        return true;
    }
#elif !defined(SLENDER_HIP_GFX906)
    if (ggml_type == 8 && ncols <= 16 &&
        hip_dense_gemv_q8_0_dual(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out, ncols, stream)) {
        return true;
    }
    if (ncols <= 8) {
        if (ggml_type == 12 && (n_in % 256) == 0 &&
                   hip_dense_gemv_q4k_dual(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out, ncols, n_out, n_out, stream)) {
            return true;
        } else if (ggml_type == 13 && (n_in % 256) == 0 &&
                   hip_dense_gemv_q5k_dual(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out, ncols, n_out, n_out, stream)) {
            return true;
        } else if (ggml_type == 14 && (n_in % 256) == 0) {
            const auto& reg = q6_packed_registry();
            if (!reg.count(w1) && !reg.count(w2) &&
                hip_dense_gemv_q6k_dual(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out, ncols, n_out, n_out, stream)) {
                return true;
            }
        }
    }
#endif
    if (ncols > 8) return false;
    using F = SmallTraits<Q80Block, 8>;
    // only where both calls would run native_mmvq_multi_kernel<F, ncols, WARPS, 1> (exact layout, not packed)
    if (ggml_type != 8 || ncols < 2 || n_in / F::DIV < F::BPI)
        return false;
    const auto& reg = q8_packed_registry();
    if (reg.count(w1) || reg.count(w2)) return false;
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    switch (ncols) {
        case 2: q8_0_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8_0_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8_0_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8_0_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8_0_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8_0_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s); break;
        default: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
    }
    launch_check();
    return true;
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    if (ncols >= 1 && ncols <= 16 &&
        hip_dense_gemv_q8_0(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
#endif
    if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // SLENDER_Q8_PACKED=1 tensors
#if !defined(__HIPCC__)
    if (g_multi_exact && q80_coalesced_on()) {
        validate_shape(n_in, ncols, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        const auto* w = static_cast<const Q80Block*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s = static_cast<cudaStream_t>(stream);
        const int r = (n_out >= 2048 && n_in / 32 > 16 && n_out / 2 >= 2 * il_sms()) ? 2 : 1;
        if (ncols > 8) {
            if (mmvq_wide_cols_on() && ncols <= 16) {
                launch_q8_0_warp_plain_wide(w, x, y, n_in, n_out, ncols, s);
            } else {
                const int max_chunk = mmvq_wide_cols_on() ? 16 : 8;
                const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
                const auto* xb = static_cast<const uint8_t*>(x_q8_1);
                int c0 = 0;
                while (c0 < ncols) {
                    const int rem = ncols - c0;
                    const int chunk = rem > max_chunk ? (rem == max_chunk + 1 ? max_chunk - 3 : max_chunk) : rem;
                    const auto* xc = reinterpret_cast<const Q81Block*>(xb + std::size_t(c0) * x_col_bytes);
                    float* yc = y + std::size_t(c0) * std::size_t(n_out);
                    if (chunk > 8) {
                        launch_q8_0_warp_plain_wide(w, xc, yc, n_in, n_out, chunk, s);
                    } else if (r == 2) {
                        launch_q8_0_warp_plain_cols<2>(w, xc, yc, n_in, n_out, chunk, s);
                    } else {
                        launch_q8_0_warp_plain_cols<1>(w, xc, yc, n_in, n_out, chunk, s);
                    }
                    c0 += chunk;
                }
            }
        } else {
            if (r == 2) launch_q8_0_warp_plain_cols<2>(w, x, y, n_in, n_out, ncols, s);
            else launch_q8_0_warp_plain_cols<1>(w, x, y, n_in, n_out, ncols, s);
        }
        launch_check();
        return;
    }
#endif
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 3 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 ||
           ggml_type == 10 || ggml_type == 11 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 ||
           ggml_type == 20 || ggml_type == 23 || ggml_type == 40 || ggml_type == 42 ||
           ggml_type == 16 || ggml_type == 17 || ggml_type == 18 || ggml_type == 21 || ggml_type == 22 ||
           ggml_type == 29;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 3: block_elems = 32; block_bytes = 20; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 10: block_elems = 256; block_bytes = 84; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 40: block_elems = 64; block_bytes = 36; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__)
    // Clean-room MIT coalesced INT8 Tensor Core decode path (sm_80+: Ampere/Ada/Hopper/Blackwell):
    // Evaluates T >= min_t (default 3; SLENDER_DENSE_I8_TC=0 disables; SLENDER_DENSE_I8_TC_MIN_T overrides)
    // up to T=64 in a single coalesced cp.async.cg / smem-staged weight pass using mma.m16n8k32/k16.
    if (n_out >= 256 && ncols >= dense_i8_tc_min_t() && ncols <= 64 &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled()) {
        const bool is_packed =
            (ggml_type == 8 && !q8_packed_registry().empty() && q8_packed_registry().count(weights) != 0) ||
            (ggml_type == 14 && !q6_packed_registry().empty() && q6_packed_registry().count(weights) != 0);
        if (!is_packed && dense_i8_tc_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            slender::dispatch::kernel(slender::dispatch::kDense, 30, ggml_type, n_in, n_out, ncols);
            return;
        }
    }
#endif
    // more columns than one launch takes: ceil(ncols / MAX_NCOLS) passes over the same weights.  Every column of a
    // multi-column pass is bitwise the single-column result (bench/micro/native_mmvq_multi.cpp), so the split changes no
    // arithmetic.  Column j starts at activation block j * (n_in / Q8K) and writes y + j * n_out.  (Never reached by a
    // window of up to 16 rows in a wide build, nor of up to 8 in a narrow one: a guard for a caller that asks for more.)
    if (ncols > MAX_NCOLS) {
        const std::size_t col_blocks = std::size_t(n_in / Q8K);
        for (int j = 0; j < ncols; j += MAX_NCOLS) {
            const int nj = (ncols - j < MAX_NCOLS) ? (ncols - j) : MAX_NCOLS;
            native_mmvq(ggml_type, weights, static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * col_blocks,
                        y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    slender::dispatch::kernel(slender::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the multi-column MMVQ kernels
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 3: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 10: native_q2_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 40: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

#if !defined(__HIPCC__)
std::size_t native_q8_1_il_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(n_in / Q8K) * std::size_t(native_q8_1_il_cp(ncols)) * (16 * sizeof(int) + sizeof(float));
}

void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 4) throw std::invalid_argument("native_quantize_q8_1_il requires 2 <= ncols <= 4");
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int n_total = n_in * ncols;
    launch_pdl(native_quantize_q8_1_il_kernel, dim3(unsigned((n_total + QUANT_THREADS - 1) / QUANT_THREADS)),
               dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream),
               x, static_cast<Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
               const_cast<float*>(parts.d), n_in, n_total, cp);
    launch_check();
}

void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 8) throw std::invalid_argument("native_q8_1_interleave requires 2 <= ncols <= 8");
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int nb = n_in / Q8K, cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int n_total = nb * 8 * ncols;
    launch_pdl(native_q8_1_interleave_kernel, dim3(unsigned((n_total + 255) / 256)), dim3(256), 0,
               static_cast<cudaStream_t>(stream),
               static_cast<const Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
               const_cast<float*>(parts.d), nb, n_total, cp);
    launch_check();
}

namespace {
// Rows a warp at 2-4 columns ([ncols - 2]) by the matrix's row count, in classes: below 2048 (the keys' 512), 4096 (the
// output projections' 2560), 8192 (the gate projection's 6144), 12288 (qkv's 10240), and more (the queries' 12288, the
// head's 248K); 0: native_mmvq's kernels. The fork tuned its table on an RTX 3090. This one is read off
// mmvq_il_parity --bench on an RTX 3060 (sm_86) and an RTX 5070 (sm_120) together: per cell the rows count (1/2/4) whose
// worse card still takes at least 3% off native_mmvq's time, else 0; classes without a measured shape take their
// neighbour's value. Every choice is bitwise the same output, so the table is only speed.
struct IlRows { int type; uint8_t r[3][5]; };
constexpr IlRows kIlRowsShared[] = {   // sm_86 + sm_120, and the fallback for every other sm_80+ card
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
    { 8, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_0
};
// Per-architecture tables (P10).  A card whose compute capability (major * 10 + minor) is listed here uses its own table;
// every other sm_80+ card uses kIlRowsShared.  sm_89 (Ada) has an opt-in table (kIlRows_89, below; SLENDER_MMVQ_IL_89=1).  To add one, run
// `mmvq_il_parity --bench --emit-table` on the card (docs/MMVQ_IL_TABLE.md), paste the printed block as a
// `constexpr IlRows kIlRows_<cc>[]` and add {<cc>, kIlRows_<cc>, sizeof(kIlRows_<cc>) / sizeof(IlRows)} below.  Each choice
// is bitwise the same output, so a table is only speed.  Without a rebuild: SLENDER_MMVQ_IL_ROWS (see il_env_rows).
// Volta (sm_70): read off mmvq_il_parity --bench on a V100-SXM2-32GB (two runs, mean), the same rule - per cell the
// rows count whose every measured shape takes at least 3% off native_mmvq's time (e.g. the Q5_K head at 3 columns
// 1094 -> 821 us, Q6_K 12288 rows 68.9 -> 47.9 us), else 0; unmeasured classes take a neighbour's value (PR 1401)
constexpr IlRows kIlRows_70[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 2, 4, 4}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 1, 1, 1, 1}, {0, 2, 2, 2, 2}, {0, 2, 2, 4, 2}}},   // Q6_K
};
// Pascal (sm_60), read off mmvq_il_parity --bench --emit-table on a Tesla P100-PCIE-16GB (three runs, identical
// tables), the same 3% rule.  Pascal has no dp4a (slender_dp4a: four vmad), so the kernels are compute-bound and more rows a
// warp (weights and activations reused across rows) win 15-35% on the large shapes.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_60[] = {
    {23, {{0, 4, 4, 4, 4}, {2, 4, 2, 4, 4}, {1, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 0, 0, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 4, 2, 2, 4}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 4}, {0, 0, 0, 4, 4}, {0, 0, 0, 4, 4}}},   // Q6_K
};
// Pascal with dp4a (sm_61), read off mmvq_il_parity --bench --emit-table on a Tesla P40 (three runs: a cell is non-zero
// only where every run picked a rows count that takes at least 3% off native_mmvq's time; where the runs disagreed on
// the count, the one that won twice).  E.g. IQ4_XS 2560x10240 at 2 columns 112 -> 65 us, Q6_K 12288x2560 at 4
// columns 189 -> 127 us, the Q5_K head at 3 columns 2545 -> 1766 us.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_61[] = {
    {23, {{2, 4, 4, 4, 4}, {4, 4, 4, 4, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 4, 4, 4, 4}, {2, 4, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K
};
// RTX 30-series (sm_86) & Jetson Orin (sm_87): complete Q4_K / Q5_K / Q6_K / Q3_K / IQ4_XS / Q8_0 table
// (fills the ncols=2 class 1 and Q6_K class 4 holes matching kIlRows_89; bitwise equal to native_mmvq).
constexpr IlRows kIlRows_86[] = {
    {23, {{0, 1, 1, 1, 1}, {0, 1, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 1, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 1, 1, 1, 1}, {0, 1, 1, 1, 2}, {0, 1, 1, 1, 2}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K (two runs; 2560x10240 at 4 columns 120 -> 70 us)
    { 8, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_0
};
// RTX PRO 5000 Blackwell (sm_120, 80+ SMs), 147-verify: read off mmvq_il_parity --bench --emit-table with the engine's shapes, the
// same 3% rule; it takes the interleaved kernels in more cells than the shared table (e.g. the Q5_K head at 2 columns
// 507 -> 367 us, IQ4_XS 2560x10240 at 3 columns 20.7 -> 14.9 us).  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_120[] = {
    {23, {{0, 1, 2, 2, 2}, {0, 4, 4, 4, 4}, {0, 2, 2, 4, 2}}},   // IQ4_XS
    {12, {{0, 1, 2, 1, 1}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 1, 1}, {0, 1, 4, 2, 4}, {0, 1, 2, 1, 2}}},   // Q5_K
    {14, {{0, 1, 2, 1, 1}, {0, 1, 4, 2, 4}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q3_K
    { 8, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_0
};
// RTX 5060 Ti (36 SMs) / RTX 5070 (48 SMs), sm_120 with < 80 SMs: keeps SMs filled (n_out / r >= 2 * sms) without
// disabling T=2 on Q4_K / Q5_K / Q6_K / Q8_0 at n_out >= 2048.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_120s[] = {
    {23, {{0, 1, 2, 2, 2}, {0, 2, 2, 4, 4}, {0, 1, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 1, 2, 1, 1}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 1, 1}, {0, 1, 2, 2, 2}, {0, 1, 2, 1, 2}}},   // Q5_K
    {14, {{0, 1, 2, 1, 1}, {0, 1, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q3_K
    { 8, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_0
};
// Ada (sm_89): 2-4 columns with Q5_K / Q6_K / Q4_K / Q3_K enabled at n_out >= 2048 and lm_head (n_out >= 12288)
// instead of zeroing out cells where RTX 4070 / 4080 differed only on 1 vs 2 rows/warp.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_89[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 1, 1, 1, 1}, {0, 1, 1, 1, 2}, {0, 1, 1, 1, 2}}},   // Q6_K
    {11, {{0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q3_K
    { 8, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_0
};
// sm_80: read off mmvq_il_parity --bench --emit-table on a CMP 170HX (GA100, 70 SMs, HBM2e 1.5 TB/s), the same 3% rule;
// bitwise equal to native_mmvq (the tool checks every case).
constexpr IlRows kIlRows_80[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 4, 4, 4}, {0, 0, 2, 2, 2}, {0, 0, 2, 2, 2}}},   // Q4_K
    {13, {{0, 0, 2, 2, 4}, {0, 0, 2, 2, 2}, {0, 0, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 4, 2, 2}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q3_K
    { 8, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_0
};
// sm_80 P1/P2: the hoisted-load / exact-integer kernel variant and its rows a warp per cell, pf << 4 | rows
// (0x32 = variant 3 at 2 rows a warp; 0 = today's kernel with kIlRows_80), read off mmvq_il_parity --bench --emit-table
// --pf 0,3,4 on the CMP 170HX with the same 3% rule against native_mmvq; SLENDER_MMVQ_IL_PF=1 takes it.  Every variant is
// bitwise native_mmvq (the tool checks every case, T 1-8, rows 1/2/4, each variant).
struct IlPf { int type; uint8_t v[3][5]; };
struct IlPf58 { int type; uint8_t v[4][5]; };
// Only Q6_K: the same variants are bitwise and measured for Q4_K / Q5_K / IQ4_XS too, but there they tie today's kernel
// within the run-to-run noise (their emitted cells flip between 0 and a variant), so those types keep kIlRows_80.
constexpr IlPf kIlPf_80[] = {
    {14, {{0x31, 0x42, 0x32, 0x42, 0x42}, {0x31, 0x41, 0x32, 0x32, 0x41}, {0x31, 0x41, 0x32, 0x32, 0x32}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_80[] = {   // (rows 4 runs as 2 at 5+ columns, so the emitted 0x34 cells are written 0x32)
    {14, {{0x31, 0x42, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x02, 0x32, 0x02}, {0x31, 0x31, 0x31, 0x31, 0x31}}},   // Q6_K
};
// Turing (sm_75): read off mmvq_il_parity --bench --emit-table on an RTX 2080 Ti 22 GB (SM 1650 MHz), the same 3% rule.
// The plain multi-column kernels are bound by dp4a throughput on Turing from 2 columns on (IQ4_XS 2560x10240 at 4
// columns 81.1 -> 37.4 us, the Q5_K head 1671 -> 1045 us); bitwise equal to native_mmvq.  No one-column table here:
// the engine's dedicated single-column kernels (native_q3_k_mmvq) sum in another order, and the gain was 0.5%.
constexpr IlRows kIlRows_75[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 4, 2, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 1, 2, 1}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 4}}},   // Q6_K
    {11, {{1, 2, 4, 4, 4}, {1, 2, 4, 4, 4}, {1, 2, 2, 2, 2}}},   // Q3_K
    { 8, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_0
};
// 147-verify: 5-8 columns (a verify window of 5+ rows) by n_out class, per architecture; 0 = native_mmvq's kernels.  Every
// choice is bitwise native_mmvq's output (mmvq_il_parity, T 1-8), so a table is only speed.  Measured on an RTX PRO 5000
// Blackwell (sm_120) with mmvq_il_parity --bench --emit-table; other cards have no table yet and keep native_mmvq's
// kernels at 5+ columns.  SLENDER_MMVQ_IL_WIDE=0 turns the 5-8 column path off.
struct IlRows58 { int type; uint8_t r[4][5]; };
constexpr IlRows58 kIlRows58_120[] = {   // 4 = 2 rows a warp here (launch_il_rows)
    {23, {{0, 4, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 4, 2, 4, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 4, 2, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 2, 2}}},   // Q5_K
    {14, {{0, 2, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 4, 4, 4, 2}}},   // Q6_K
    {11, {{0, 2, 4, 2, 4}, {0, 2, 2, 4, 4}, {0, 2, 2, 2, 4}, {0, 4, 2, 2, 2}}},   // Q3_K
    { 8, {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q4_0
};
// Ada (sm_89), 5-8 columns: Q8_0 and Q4_0 (keeps K-quants on plain kernels per #3453 / check_tables)
constexpr IlRows58 kIlRows58_89[] = {
    { 8, {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q4_0
};
// Ampere (sm_86 / sm_87) & Turing (sm_75, opt-in): 5-8 columns (verify windows of 5+ tokens), bitwise equal to native_mmvq.
constexpr IlRows58 kIlRows58_86[] = {
    {23, {{0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}}},   // Q3_K
    { 8, {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q4_0
};
constexpr IlRows58 kIlRows58_80[] = {   // CMP 170HX / A100, as kIlRows_80
    {23, {{0, 4, 4, 2, 2}, {0, 2, 4, 4, 4}, {0, 2, 4, 1, 1}, {1, 4, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 4, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 4, 4}, {0, 2, 2, 4, 4}}},   // Q4_K
    {13, {{0, 0, 4, 2, 2}, {0, 4, 2, 2, 2}, {0, 4, 4, 2, 4}, {0, 2, 4, 4, 2}}},   // Q5_K
    {14, {{0, 0, 4, 2, 4}, {0, 0, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 0, 4, 2, 4}}},   // Q6_K
    {11, {{0, 0, 4, 2, 4}, {0, 0, 4, 1, 4}, {0, 0, 1, 1, 1}, {1, 1, 1, 1, 1}}},   // Q3_K
    { 8, {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q8_0
    { 2, {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q4_0
};
struct Il58Arch { int cc; const IlRows58* t; size_t n; };
constexpr Il58Arch kIl58Arch[] = {
    {75, kIlRows58_86, sizeof(kIlRows58_86) / sizeof(IlRows58)},      // Turing (dp4a, opt-in)
    {80, kIlRows58_80, sizeof(kIlRows58_80) / sizeof(IlRows58)},
    {86, kIlRows58_86, sizeof(kIlRows58_86) / sizeof(IlRows58)},      // Ampere (RTX 30 / A4000 / A6000)
    {87, kIlRows58_86, sizeof(kIlRows58_86) / sizeof(IlRows58)},      // Jetson Orin
    {89, kIlRows58_89, sizeof(kIlRows58_89) / sizeof(IlRows58)},
    {90, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},    // Hopper (H100 / H200)
    {100, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},   // Blackwell DC (B200)
    {103, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},   // Blackwell Ultra (B300)
    {120, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},
    {121, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},   // GB10 (sm_121)
    {1201, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},  // a 12.0 card with 80+ SMs (il_cc)
};
// One column: rows a warp by n_out class, 0 = native_mmvq's single-column kernels
// (SLENDER_MMVQ_IL_T1=0 or SLENDER_MMVQ_IL1=0 turns this off).  Bitwise equal to native_mmvq.
struct Il1Rows { int type; uint8_t r[5]; };
constexpr Il1Rows kIl1Rows_86[] = {
    {23, {0, 1, 1, 1, 2}},   // IQ4_XS
    {12, {0, 1, 1, 1, 2}},   // Q4_K
    {13, {0, 1, 1, 1, 2}},   // Q5_K
    {14, {0, 1, 1, 1, 2}},   // Q6_K
    {11, {0, 1, 1, 1, 1}},   // Q3_K: 2560x10240 60 -> 43 us, 6144x2560 30 -> 26 us on the A4000
    { 8, {1, 2, 2, 2, 2}},   // Q8_0 (P07: R=2 for n_out>=2048 eliminates wave-tail)
    { 2, {1, 1, 2, 2, 2}},   // Q4_0
};
// Ada (sm_89): warp-per-row at n_out >= 2048 (0 __syncthreads(), bitwise equal to native_mmvq)
constexpr Il1Rows kIl1Rows_89[] = {
    {23, {0, 1, 1, 1, 2}},   // IQ4_XS
    {12, {0, 1, 1, 1, 2}},   // Q4_K
    {13, {0, 1, 1, 1, 2}},   // Q5_K
    {14, {0, 1, 1, 1, 2}},   // Q6_K
    {11, {0, 1, 1, 1, 1}},   // Q3_K
    { 8, {1, 2, 2, 2, 2}},   // Q8_0 (P07: R=2 for n_out>=2048 eliminates 2.13-wave tail on 4070 Ti)
    { 2, {1, 1, 2, 2, 2}},   // Q4_0
};
// Blackwell (sm_120 / sm_121): one-column warp-per-row (0 __syncthreads(), bitwise equal to native_mmvq)
constexpr Il1Rows kIl1Rows_120s[] = {   // < 80 SMs (RTX 5060 Ti 36 SMs / RTX 5070 48 SMs / GB10)
    {23, {0, 1, 1, 1, 2}},   // IQ4_XS
    {12, {0, 1, 1, 2, 2}},   // Q4_K
    {13, {0, 1, 1, 2, 2}},   // Q5_K
    {14, {0, 1, 1, 2, 2}},   // Q6_K
    {11, {0, 1, 1, 2, 2}},   // Q3_K
    { 8, {1, 2, 2, 2, 2}},   // Q8_0 (P07: R=2 for n_out>=2048 eliminates 3.55-wave tail on 5060 Ti)
    { 2, {1, 1, 2, 2, 2}},   // Q4_0
};
constexpr Il1Rows kIl1Rows_120[] = {    // 80+ SMs (RTX 5080 / 5090 / RTX PRO 5000 / H100 / B200)
    {23, {0, 1, 1, 1, 2}},   // IQ4_XS
    {12, {0, 1, 1, 2, 2}},   // Q4_K
    {13, {0, 1, 1, 2, 2}},   // Q5_K
    {14, {0, 1, 1, 2, 2}},   // Q6_K
    {11, {0, 1, 1, 2, 2}},   // Q3_K
    { 8, {1, 2, 2, 2, 2}},   // Q8_0 (P07: R=2 for n_out>=2048)
    { 2, {1, 1, 2, 2, 2}},   // Q4_0
};
// Tesla P40 (sm_61), the same three runs: IQ4_XS 2560x10240 102 -> 58 us, the Q5_K head 1754 -> 1507 us
constexpr Il1Rows kIl1Rows_61[] = {
    {23, {2, 2, 4, 4, 4}},   // IQ4_XS
    {13, {0, 0, 0, 2, 2}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
constexpr Il1Rows kIl1Rows_80[] = {   // CMP 170HX / A100
    {23, {0, 0, 1, 4, 1}},   // IQ4_XS
    {12, {0, 1, 2, 2, 2}},   // Q4_K
    {13, {0, 1, 2, 4, 2}},   // Q5_K
    {14, {0, 1, 2, 2, 2}},   // Q6_K
    {11, {0, 1, 2, 2, 2}},   // Q3_K
    { 8, {1, 1, 1, 2, 2}},   // Q8_0
    { 2, {1, 1, 2, 2, 2}},   // Q4_0
};
struct Il1Arch { int cc; const Il1Rows* t; size_t n; };
constexpr Il1Arch kIl1Arch[] = {
    {61, kIl1Rows_61, sizeof(kIl1Rows_61) / sizeof(Il1Rows)},
    {75, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},         // Turing (dp4a, opt-in)
    {80, kIl1Rows_80, sizeof(kIl1Rows_80) / sizeof(Il1Rows)},
    {86, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},
    {87, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},         // Jetson Orin
    {89, kIl1Rows_89, sizeof(kIl1Rows_89) / sizeof(Il1Rows)},
    {90, kIl1Rows_120, sizeof(kIl1Rows_120) / sizeof(Il1Rows)},       // Hopper (H100 / H200)
    {100, kIl1Rows_120, sizeof(kIl1Rows_120) / sizeof(Il1Rows)},      // Blackwell DC (B200)
    {103, kIl1Rows_120, sizeof(kIl1Rows_120) / sizeof(Il1Rows)},      // Blackwell Ultra (B300)
    {120, kIl1Rows_120s, sizeof(kIl1Rows_120s) / sizeof(Il1Rows)},
    {121, kIl1Rows_120s, sizeof(kIl1Rows_120s) / sizeof(Il1Rows)},
    {1201, kIl1Rows_120, sizeof(kIl1Rows_120) / sizeof(Il1Rows)},
};
bool il_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}
bool il_disabled() {
    static const bool off = [] {
        const char* v = std::getenv("SLENDER_NO_MMVQ_IL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return off;
}
bool il_t1_on() {
    static const bool on = il_env_on("SLENDER_MMVQ_IL_T1") && il_env_on("SLENDER_MMVQ_IL1");
    return on;
}
bool il_q3k_on() { static const bool on = il_env_on("SLENDER_MMVQ_IL_Q3K"); return on; }
bool il_q8_on() {
    static const bool on = [] {
        const char* no = std::getenv("SLENDER_NO_MMVQ_IL_Q8");
        if (no != nullptr && no[0] != '\0' && no[0] != '0') return false;
        return il_env_on("SLENDER_MMVQ_IL_Q8");
    }();
    return on;
}
// #3453: sm_89's own tables (kIlRows_89 / kIl1Rows_89) are ON by default on compute capability 8.9 only (owner decision, 0.2.7; no sm_89 card
// has run mmvq_il_parity or an end-to-end A/B for us, the reporter tests and reports back).  SLENDER_MMVQ_IL_89=0 gives an Ada card what it
// answered before (the shared table, no one-column row) and so does SLENDER_DEFAULTS=026; SLENDER_MMVQ_IL_89=1 wins over that master switch
// (sm120_series.hpp mmvq_il_89_resolve).  Cached once; the lookup runs on the host once a launch.
bool il_89_opt_in() {
    static const bool on = slender::mmvq_il_89_resolve(std::getenv("SLENDER_MMVQ_IL_89"), false, 89, slender::qwen_defaults_026());
    return on;
}
struct IlArch { int cc; const IlRows* t; size_t n; };
constexpr IlArch kIlArch[] = {
    {60, kIlRows_60, sizeof(kIlRows_60) / sizeof(IlRows)},   // Pascal GP100: measured on a Tesla P100
    {61, kIlRows_61, sizeof(kIlRows_61) / sizeof(IlRows)},   // Pascal with dp4a: measured on a Tesla P40
    {75, kIlRows_75, sizeof(kIlRows_75) / sizeof(IlRows)},   // Turing: measured on an RTX 2080 Ti
    {70, kIlRows_70, sizeof(kIlRows_70) / sizeof(IlRows)},   // Volta: PR 1401, measured on a V100-SXM2
    {80, kIlRows_80, sizeof(kIlRows_80) / sizeof(IlRows)},   // sm_80: measured on a CMP 170HX / A100
    {86, kIlRows_86, sizeof(kIlRows_86) / sizeof(IlRows)},   // Ampere: RTX 30 / A4000 / A6000
    {87, kIlRows_86, sizeof(kIlRows_86) / sizeof(IlRows)},   // Jetson Orin
    {89, kIlRows_89, sizeof(kIlRows_89) / sizeof(IlRows)},   // Ada: RTX 40
    {90, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)}, // Hopper: H100 / H200
    {100, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)},// Blackwell DC: B200
    {103, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)},// Blackwell Ultra: B300
    // RTX 5060 Ti (36 SMs) / RTX 5070 (48 SMs), sm_120 with < 80 SMs (il_cc's 120) and GB10 (sm_121)
    {120, kIlRows_120s, sizeof(kIlRows_120s) / sizeof(IlRows)},
    {121, kIlRows_120s, sizeof(kIlRows_120s) / sizeof(IlRows)},
    // 147-verify: RTX PRO 5000 Blackwell (110 SMs).  12.0 cards with 80+ SMs (il_cc's 1201) take it
    {1201, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)},
};
// SLENDER_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..." overrides single rows of the table for every card (type = ggml
// type 23/12/13/14, ncols 2-4, r* = rows a warp 0/1/2/4 for the five n_out classes).  Parsed once.
struct IlEnvRow { int type, ncols; uint8_t r[5]; };
const std::vector<IlEnvRow>& il_env_rows() {
    static const std::vector<IlEnvRow> v = [] {
        std::vector<IlEnvRow> out;
        const char* e = std::getenv("SLENDER_MMVQ_IL_ROWS");
        if (!e) return out;
        std::string str(e);
        size_t pos = 0;
        while (pos < str.size()) {
            size_t end = str.find(';', pos);
            if (end == std::string::npos) end = str.size();
            int t = 0, n = 0, r[5] = {0, 0, 0, 0, 0}, used = 0;
            if (std::sscanf(str.substr(pos, end - pos).c_str(), "%d:%d:%d,%d,%d,%d,%d%n", &t, &n, &r[0], &r[1], &r[2], &r[3],
                            &r[4], &used) >= 7 && n >= 1 && n <= 4) {
                IlEnvRow x{t, n, {}};
                bool ok = true;
                for (int i = 0; i < 5; ++i) { ok = ok && (r[i] == 0 || r[i] == 1 || r[i] == 2 || r[i] == 4); x.r[i] = (uint8_t) r[i]; }
                if (ok) out.push_back(x);
                else std::fprintf(stderr, "slenderengine: SLENDER_MMVQ_IL_ROWS: rows must be 0/1/2/4 - entry ignored\n");
            } else {
                std::fprintf(stderr, "slenderengine: SLENDER_MMVQ_IL_ROWS: cannot read '%s' (type:ncols:r0,r1,r2,r3,r4) - ignored\n",
                             str.substr(pos, end - pos).c_str());
            }
            pos = end + 1;
        }
        return out;
    }();
    return v;
}
}  // namespace
// The rows a warp for a card of compute capability `cc` (major * 10 + minor); 0: native_mmvq's kernels.  Pure, so a test
// can check every architecture's table without that card.
int native_mmvq_il_rows_for(int cc, int type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols > 4) {   // 147-verify: 5..8 columns, only where a card measured its table (or cc >= 90 fallback)
        static const bool wide = il_env_on("SLENDER_MMVQ_IL_WIDE");
        if (!wide) return 0;
        if (type == 11 && !il_q3k_on()) return 0;
        if (type == 8 && !il_q8_on()) return 0;
        if (type == 2 && !il_q40_on()) return 0;
        for (const Il58Arch& a : kIl58Arch)
            if (a.cc == cc) {
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[ncols - 5][cls];
                return 0;
            }
        if (cc >= 90) {
            for (const IlRows58& row : kIlRows58_120)
                if (row.type == type) return row.r[ncols - 5][cls];
        }
        return 0;
    }
    for (const IlEnvRow& e : il_env_rows())
        if (e.type == type && e.ncols == ncols) return e.r[cls];
    if (ncols == 1) {   // 143-dense: one column (the plain q8_1 blocks, no interleaved copy); SLENDER_MMVQ_IL_T1=0 / SLENDER_MMVQ_IL1=0 turns it off
        if (!il_t1_on()) return 0;
        if (type == 11 && !il_q3k_on()) return 0;
        if (type == 8 && !il_q8_on()) return 0;
        if (type == 2 && !il_q40_on()) return 0;
        for (const Il1Arch& a : kIl1Arch)
            if (a.cc == cc) {
                if (cc == 89 && !il_89_opt_in()) return 0;
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[cls];
                return 0;
            }
        if (cc >= 90) {
            for (const Il1Rows& row : kIl1Rows_120)
                if (row.type == type) return row.r[cls];
        }
        return 0;
    }
    if (type == 11 && !il_q3k_on()) return 0;   // SLENDER_MMVQ_IL_Q3K=0: Q3_K keeps native_mmvq's kernels
    if (type == 8 && !il_q8_on()) return 0;     // SLENDER_NO_MMVQ_IL_Q8=1: Q8_0 keeps native_mmvq's kernels
    if (type == 2 && !il_q40_on()) return 0;    // SLENDER_MMVQ_IL_Q40=0: Q4_0 keeps native_mmvq's kernels
    const IlRows* t = kIlRowsShared;
    size_t n = sizeof(kIlRowsShared) / sizeof(IlRows);
    static const bool own120 = il_env_on("SLENDER_MMVQ_IL_120");   // 147-verify: =0 gives a 12.0 card the shared table again
    bool matched = false;
    for (const IlArch& a : kIlArch)
        if (a.cc == cc && a.t != nullptr) {
            matched = true;
            if (((cc != 120 && cc != 121 && cc != 1201) || own120) && (cc != 89 || il_89_opt_in())) { t = a.t; n = a.n; }
        }
    if (!matched && cc >= 90 && own120) {
        t = kIlRows_120;
        n = sizeof(kIlRows_120) / sizeof(IlRows);
    }
    for (size_t i = 0; i < n; ++i)
        if (t[i].type == type) return t[i].r[ncols - 2][cls];
    return 0;
}
namespace {
int il_cc() {
    static int cc[16] = {};   // by device ordinal, 0 unknown
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) { cudaGetLastError(); return 0; }
        cc[dev] = slender::cc_major_of(maj) * 10 + slender::cc_minor_of(mnr);
        // 147-verify: a 12.0 card with 80+ SMs (RTX PRO 5000 / 6000, RTX 5080 / 5090) answers 1201 (kIlRows_120);
        // a smaller one (RTX 5060 Ti 36 SMs / RTX 5070 48 SMs) answers 120 (kIlRows_120s)
        int sms = 0;
        if (cc[dev] == 120 && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms >= 80)
            cc[dev] = 1201;
        // SLENDER_MMVQ_IL_SM80=0: an sm_80 card takes the shared table as before kIlRows_80 (A/B)
        if (cc[dev] == 80 && !slender::sm80_default_on(std::getenv("SLENDER_MMVQ_IL_SM80"), slender::qwen_defaults_026())) cc[dev] = 81;   // =0 or SLENDER_DEFAULTS=026
        cudaGetLastError();
    }
    return cc[dev];
}
int il_sms() {
    static int sms[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (sms[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            cudaGetLastError();
            n = 1;
        }
        sms[dev] = n;
    }
    return sms[dev];
}
int il_rows(int type, int ncols, int n_out) {
    int r = native_mmvq_il_rows_for(il_cc(), type, ncols, n_out);
    if (r > 1) {
        const int sms = il_sms();
        while (r > 1 && n_out / r < 2 * sms) r >>= 1;   // keep SMs filled on 36-SM 5060 Ti / 48-SM 5070 and smaller shapes
    }
    return r;
}
int il_pf_table(int type, int ncols, int n_out) {
    const int cc = il_cc();
    if (ncols == 1 && cc == 89) {
        // Wave 3B: T=1 weight prefetch + PDL (pf=2: DB=2 ring prefetch, MINB=4, FAST=true, 0-ULP bit-exact)
        // on sm_89 for Q4_K/Q5_K/Q6_K/IQ4_XS; sm_120 measured -0.07 ms faster at pf=0.
        if (type == 12 || type == 13 || type == 14 || type == 23) return 0x20;
        return 0;
    }
    if (cc != 80 || ncols < 2 || ncols > 8) return 0;   // only the CMP 170HX measured one
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols <= 4) {
        for (const IlPf& t : kIlPf_80)
            if (t.type == type) return t.v[ncols - 2][cls];
    } else {
        for (const IlPf58& t : kIlPf58_80)
            if (t.type == type) return t.v[ncols - 5][cls];
    }
    return 0;
}
int g_tune_rows = 0;   // native_mmvq_il_tune (tests, benchmarks): rows a warp for every shape (0: the table)
}  // namespace
void native_mmvq_il_tune(int rows) { g_tune_rows = rows; }
void native_mmvq_il_pf(int pf) { g_il_pf = pf; }

namespace {
// sm_80 and newer (measured on sm_86 and sm_120), Volta (sm_70) and Pascal (sm_60, sm_61), each with its own table
// above; Turing keeps native_mmvq's kernels unless SLENDER_SM75_PERF=1 (kIlRows_75)
// Volta (PR 1401): opt-in with SLENDER_SM70_TABLE=1 until the author confirms on a V100 with the final code
bool sm70_opt_in() { const char* v = std::getenv("SLENDER_SM70_TABLE"); return v != nullptr && std::atoi(v) != 0; }
// Pascal (sm_60, GP100): the same interleaved kernels (bitwise equal to native_mmvq's, mmvq_il_parity), its own table
// kIlRows_60.  SLENDER_SM60_TABLE=0 keeps native_mmvq's kernels on a P100; any other value (or unset) uses the table.
// SLENDER_SM75_IL=0 / 1 forces the table off / on; unset it follows SLENDER_SM75_PERF=1 (Turing only)
bool sm75_il_on(int major, int minor) { return slender::sm75_switch("SLENDER_SM75_IL", major, minor); }
bool sm60_table_on() { const char* v = std::getenv("SLENDER_SM60_TABLE"); return v == nullptr || std::atoi(v) != 0; }
// Pascal (sm_61: Tesla P40 / P4, GTX 10 series; native dp4a): the same interleaved kernels (bitwise equal to
// native_mmvq's, mmvq_il_parity), its own table kIlRows_61.  SLENDER_SM61_TABLE=0 keeps native_mmvq's kernels.
bool sm61_table_on() { const char* v = std::getenv("SLENDER_SM61_TABLE"); return v == nullptr || std::atoi(v) != 0; }
bool il_arch_ok() {
    static int ok[16] = {};   // 0 unknown, 1 yes, -1 no, by device ordinal
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (ok[dev] == 0) {
        int major = 0;
        int minor = 0;
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const bool got = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        const int emaj = slender::cc_major_of(major), emin = slender::cc_minor_of(minor);
        ok[dev] = (got &&
                   (emaj >= 8 || (emaj == 7 && emin == 0 && sm70_opt_in()) || (emaj == 7 && emin == 5 && sm75_il_on(major, minor)) ||
                    (emaj == 6 && emin == 0 && sm60_table_on()) || (emaj == 6 && emin == 1 && sm61_table_on()))) ? 1 : -1;
    }
    return ok[dev] > 0;
}
}  // namespace

bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8 || !g_multi_exact || !il_arch_ok() || il_disabled()) return false;
    // When coalesced INT8 Tensor Core dense decode covers this shape (T >= min_t, n_out >= 256), decline native_mmvq_il
    // so callers skip the redundant native_q8_1_interleave launch and dispatch straight into dense_i8_tc_mmvq.
    if (g_tune_rows == 0 && n_out >= 256 && ncols >= dense_i8_tc_min_t() && ncols <= 64 &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled()) {
        return false;
    }
    if (ggml_type == 8 && !il_q8_on()) return false;
    if (ggml_type == 2 && !il_q40_on()) return false;
    return (g_tune_rows ? g_tune_rows : il_rows(ggml_type, ncols, n_out)) != 0 &&
           (ggml_type == 23 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 11 || ggml_type == 8 || ggml_type == 2);
}

void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream) {
    if (!native_mmvq_il_supported(ggml_type, ncols, n_out)) {
        native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    const int r = g_tune_rows ? g_tune_rows : il_rows(ggml_type, ncols, n_out);
    slender::dispatch::kernel(slender::dispatch::kDense, 10 + r, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the interleaved MMVQ, r rows a warp
    validate_shape(n_in, ncols, (ggml_type == 8 || ggml_type == 2) ? Q8K : QK);
    validate_pointer(weights);
    if (ncols == 1) x_il = x_q8_1;   // one column: the plain blocks, no interleaved copy
    validate_pointer(x_il);
    if (ggml_type == 2) validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ggml_type) {
    case 23: launch_il_rows<IlIQ4XS>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 12: launch_il_rows<IlQ4K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 13: launch_il_rows<IlQ5K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 14:
        if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;
        launch_il_rows<IlQ6K>(r, weights, x_il, y, n_in, n_out, ncols, s);
        break;
    case 11: launch_il_rows<IlQ3K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 8:
        if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;
        launch_il_rows<IlQ80>(r, weights, x_il, y, n_in, n_out, ncols, s);
        break;
    case 2:
        launch_q4_0_warp<true>(r, weights, x_q8_1, x_il, y, n_in, n_out, ncols, s);
        break;
    }
    launch_check();
}

#else  // HIP: no interleaved path
std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return native_q8_1_bytes(n_in, ncols) * 2; }
void native_quantize_q8_1_il(const float*, void*, void*, int, int, void*) {
    throw std::invalid_argument("native_quantize_q8_1_il is CUDA only");
}
void native_q8_1_interleave(const void*, void*, int, int, void*) {
    throw std::invalid_argument("native_q8_1_interleave is CUDA only");
}
bool native_mmvq_il_supported(int, int, int) { return false; }
int native_mmvq_il_rows_for(int, int, int, int) { return 0; }
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void*, float* y, int n_in, int n_out,
                    int ncols, void* stream) {
    native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
void native_mmvq_il_tune(int) {}
void native_mmvq_il_pf(int) {}
#endif  // !__HIPCC__

} // namespace slender::kernels

// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "slender/kernels/native_ple_postops.hpp"
#include "slender/core/geometry.hpp"
#include "slender/kernels/native_gr_norm.hpp"
#include "slender/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace slender::kernels {
namespace {
constexpr int HISTORY = 9;
// On CUDA, __fmul_rn / __fadd_rn emit non-contracted mul.rn / add.rn. On HIP/Clang, they expand to plain
// `*` / `+` which -ffp-contract=fast contracts and reorders across kernels; disable contraction explicitly
// so HIP matches CUDA and per-token vs batched PLE postops stay 0-ULP bit-exact.
__device__ __forceinline__ float ple_mul_rn(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang fp contract(off)
    return a * b;
#else
    return __fmul_rn(a, b);
#endif
}
__device__ __forceinline__ float ple_add_rn(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang fp contract(off)
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}
__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
template <int N>
__global__ void gate_kernel(const float* key, const float* query, float* gate, float scale) {
    static_assert(N <= 8 * 512, "gate_kernel expects N <= 4096");
    // SUM_ROWS selects 512 threads for four rows on the target GPU. Preserve
    // its eight partial lanes and materialized MUL rounding (never a dot FMA).
    float sums[8] = {};
    const size_t row = size_t(blockIdx.x) * N;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = threadIdx.x + j * 512;
        const float p = d < N ? ple_mul_rn(key[row + d], query[row + d]) : 0.0f;
        sums[j] = ple_add_rn(sums[j], p);
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += sums[j];
    __shared__ float partials[32];
    sum = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        const float s = __fmaf_rn(scale, sum, 0.0f); // ggml SCALE's zero bias
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = float((s > 0.0f) - (s < 0.0f));
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-ple_mul_rn(sign, mag)));
    }
}
template <int N, int H>
__global__ void broadcast_kernel(const float* value, const float* gate, float* gated) {
    constexpr int D = N * H;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) gated[i] = ple_mul_rn(value[i % N], gate[i / N]);
}
template <int N, int H>
__global__ void conv_residual_kernel(const float* history, const float* normalized,
                                     const uint16_t* weights, const float* hidden,
                                     const float* gated, float* conv, float* result) {
    constexpr int D = N * H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[size_t(c) * HISTORY + 3 * k];
        const float w = __half2float(__ushort_as_half(weights[size_t(c) * 4 + k]));
        const float term = ple_mul_rn(x, w);
        sum = k == 0 ? term : ple_add_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    conv[c] = activation;
    // Exact hidden/result alias is safe: each thread owns one element.
    result[c] = ple_add_rn(hidden[c], ple_add_rn(gated[c], activation));
}
// ---- the batch: T tokens, the same arithmetic per element as the kernels above
// weighted_rms_norm (native_gr_norm.cu) with the gamma row repeating every H rows (one token's H groups)
__device__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
template <int N, int H>
__global__ void rms_rep_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                               float* __restrict__ output) {
    constexpr int BlockSize = 1024;             // native_gr_rms_norm_weighted's choice for >=1024 columns (2048, 2560)
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * N;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * N;
    float partial = 0.0f;
    for (int col = tid; col < N; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / N;
    const float scale = rsqrtf(mean + NG_RMS_EPS);
    for (int col = tid; col < N; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
// rms_rep_kernel with the column count as a RUN-TIME divisor, as weighted_rms_norm<1024> (native_gr_rms_norm_weighted,
// the per-token path) divides: under --use_fast_math a division by the constant N may become a multiplication by its
// rounded reciprocal, which is not bitwise the run-time division.
template <int H>
__global__ void rms_rep_rt_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                                  float* __restrict__ output, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * n_cols;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
template <int N, int H>
__global__ void broadcast_batch_kernel(const float* value, const float* gate, float* gated, int T) {
    constexpr int D = N * H;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const size_t t = i / D, d = i % D;
    gated[i] = ple_mul_rn(value[t * N + d % N], gate[t * H + d / N]);
}
// the dilated conv (taps 9, 6, 3 tokens back and this one) and the residual; a tap before the chunk reads the history
template <int N, int H>
__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights,
                                           float* hidden, const float* gated, int T) {
    constexpr int D = N * H;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - 9 + 3 * k;             // the token this tap reads (k == 3: this one)
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)];
        const float wk = __half2float(__ushort_as_half(weights[size_t(c) * 4 + k]));
        const float term = ple_mul_rn(x, wk);
        sum = k == 0 ? term : ple_add_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = ple_add_rn(hidden[i], ple_add_rn(gated[i], activation));
}
// Fused RMS norm of key + RMS norm of hidden (query) + gate scalar, 0-ULP bit-exact with
// rms_rep_kernel(key) + rms_rep_kernel(hidden) + gate_kernel(key_norm, query_norm).
// Eliminates writing normalized key & query_norm to global memory and re-reading them in gate_kernel (3x less traffic).
template <int N, int H, bool RuntimeDiv>
__global__ void fused_key_query_norm_gate_kernel(const float* __restrict__ key,
                                                 const float* __restrict__ hidden,
                                                 const float* __restrict__ gamma_key,
                                                 const float* __restrict__ gamma_query,
                                                 float* __restrict__ gate,
                                                 float gate_scale,
                                                 int n_cols,
                                                 float epsilon) {
    constexpr int BlockSize = 1024;
    constexpr int MaxPerThr = (N + BlockSize - 1) / BlockSize;
    static_assert(N <= 8 * 512, "fused_key_query_norm_gate_kernel expects N <= 4096");
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t row_offset = size_t(blockIdx.x) * N;
    const size_t g_offset = size_t(blockIdx.x % H) * N;
    key += row_offset;
    hidden += row_offset;
    gamma_key += g_offset;
    gamma_query += g_offset;

    float k_reg[MaxPerThr];
    float h_reg[MaxPerThr];
    float pk = 0.0f;
    float pq = 0.0f;
#pragma unroll
    for (int u = 0; u < MaxPerThr; ++u) {
        const int col = tid + u * BlockSize;
        if (col < N) {
            const float kv = key[col];
            const float hv = hidden[col];
            k_reg[u] = kv;
            h_reg[u] = hv;
            pk = fmaf(kv, kv, pk);
            pq = fmaf(hv, hv, pq);
        }
    }

    __shared__ float sums_k[32];
    __shared__ float sums_q[32];
    __shared__ float s_prod[N];
    pk = norm_warp_sum(pk);
    pq = norm_warp_sum(pq);
    if (lane == 0) {
        sums_k[warp] = pk;
        sums_q[warp] = pq;
    }
    __syncthreads();

    float tk = (lane < BlockSize / 32) ? sums_k[lane] : 0.0f;
    float tq = (lane < BlockSize / 32) ? sums_q[lane] : 0.0f;
    tk = norm_warp_sum(tk);
    tq = norm_warp_sum(tq);
    const float mean_k = RuntimeDiv ? (tk / n_cols) : (tk / N);
    const float mean_q = RuntimeDiv ? (tq / n_cols) : (tq / N);
    const float scale_k = rsqrtf(mean_k + (RuntimeDiv ? epsilon : NG_RMS_EPS));
    const float scale_q = rsqrtf(mean_q + (RuntimeDiv ? epsilon : NG_RMS_EPS));

#pragma unroll
    for (int u = 0; u < MaxPerThr; ++u) {
        const int col = tid + u * BlockSize;
        if (col < N) {
            const float nk = scale_k * k_reg[u] * gamma_key[col];
            const float nq = scale_q * h_reg[u] * gamma_query[col];
            s_prod[col] = ple_mul_rn(nk, nq);
        }
    }
    __syncthreads();

    // Preserve gate_kernel's exact 512-thread, 8-partial-lane reduction order (0-ULP identical).
    if (tid < 512) {
        float gsums[8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = tid + j * 512;
            const float p = d < N ? s_prod[d] : 0.0f;
            gsums[j] = ple_add_rn(gsums[j], p);
        }
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) gsum += gsums[j];
        gsum = warp_sum(gsum);
        if (lane == 0) sums_k[warp] = gsum;
    }
    __syncthreads();
    float gsum = lane < 16 ? sums_k[lane] : 0.0f;
    gsum = warp_sum(gsum);
    if (tid == 0) {
        const float s = __fmaf_rn(gate_scale, gsum, 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = float((s > 0.0f) - (s < 0.0f));
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-ple_mul_rn(sign, mag)));
    }
}

// Fused broadcast (value * gate -> gated) + RMS norm (gated -> normalized), 0-ULP bit-exact with
// broadcast_batch_kernel + rms_rep_kernel(gated, norm_conv, query_norm). Saves re-reading gated from global memory.
template <int N, int H, bool RuntimeDiv>
__global__ void fused_broadcast_rms_rep_kernel(const float* __restrict__ value,
                                               const float* __restrict__ gate,
                                               const float* __restrict__ gamma_conv,
                                               float* __restrict__ gated,
                                               float* __restrict__ normalized,
                                               int n_cols,
                                               float epsilon) {
    constexpr int BlockSize = 1024;
    constexpr int MaxPerThr = (N + BlockSize - 1) / BlockSize;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t row = size_t(blockIdx.x);
    const size_t t = row / H;
    const size_t h = row % H;
    const float g = gate[row];
    const float* val_row = value + t * N;
    const float* gam_row = gamma_conv + h * N;
    float* gated_row = gated + row * N;
    float* norm_row = normalized + row * N;

    float g_reg[MaxPerThr];
    float partial = 0.0f;
#pragma unroll
    for (int u = 0; u < MaxPerThr; ++u) {
        const int col = tid + u * BlockSize;
        if (col < N) {
            const float gv = ple_mul_rn(val_row[col], g);
            gated_row[col] = gv;
            g_reg[u] = gv;
            partial = fmaf(gv, gv, partial);
        }
    }

    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    if (lane == 0) sums[warp] = partial;
    __syncthreads();
    partial = (lane < BlockSize / 32) ? sums[lane] : 0.0f;
    partial = norm_warp_sum(partial);
    const float mean = RuntimeDiv ? (partial / n_cols) : (partial / N);
    const float scale = rsqrtf(mean + (RuntimeDiv ? epsilon : NG_RMS_EPS));
#pragma unroll
    for (int u = 0; u < MaxPerThr; ++u) {
        const int col = tid + u * BlockSize;
        if (col < N) norm_row[col] = scale * g_reg[u] * gam_row[col];
    }
}

// 2D channel-tiled dilated conv + residual with 9-element register shift buffer (TileT tokens/thread):
// loads weights once per TileT tokens, reads normalized 3.1x fewer times, zero integer division, 0-ULP bit-exact.
template <int N, int H, int TileT>
__global__ void conv_residual_batch_tiled_kernel(const float* __restrict__ history,
                                                 const float* __restrict__ normalized,
                                                 const uint16_t* __restrict__ weights,
                                                 float* __restrict__ hidden,
                                                 const float* __restrict__ gated,
                                                 int T) {
    constexpr int D = N * H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const int t0 = int(blockIdx.y) * TileT;
    if (t0 >= T) return;
    const int t1 = (t0 + TileT < T) ? (t0 + TileT) : T;

    const size_t woff = size_t(c) * 4;
    const float w0 = __half2float(__ushort_as_half(weights[woff + 0]));
    const float w1 = __half2float(__ushort_as_half(weights[woff + 1]));
    const float w2 = __half2float(__ushort_as_half(weights[woff + 2]));
    const float w3 = __half2float(__ushort_as_half(weights[woff + 3]));

    const float* hist_c = history + size_t(c) * HISTORY;
    auto load_tap = [&](int p) -> float {
        return p >= 0 ? normalized[size_t(p) * D + c] : hist_c[9 + p];
    };
    float r0 = load_tap(t0 - 9);
    float r1 = load_tap(t0 - 8);
    float r2 = load_tap(t0 - 7);
    float r3 = load_tap(t0 - 6);
    float r4 = load_tap(t0 - 5);
    float r5 = load_tap(t0 - 4);
    float r6 = load_tap(t0 - 3);
    float r7 = load_tap(t0 - 2);
    float r8 = load_tap(t0 - 1);

    for (int t = t0; t < t1; ++t) {
        const size_t idx = size_t(t) * D + c;
        const float x3 = normalized[idx];
        float sum = ple_mul_rn(r0, w0);
        sum = ple_add_rn(sum, ple_mul_rn(r3, w1));
        sum = ple_add_rn(sum, ple_mul_rn(r6, w2));
        sum = ple_add_rn(sum, ple_mul_rn(x3, w3));
        const float activation = sum / (1.0f + expf(-sum));
        hidden[idx] = ple_add_rn(hidden[idx], ple_add_rn(gated[idx], activation));
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = x3;
    }
}
// the history after the chunk: the last nine normalized rows (older ones from the history when T < 9)
template <int N, int H>
__global__ void history_batch_kernel(float* history, const float* normalized, int T) {
    constexpr int D = N * H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = T - HISTORY + r;
        h[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (T + r)];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = h[r];
}

// history_batch_kernel that also writes the history after each of the T tokens (`snap`, T x 9 x D): pure copies,
// the values T history advances (ple_history_advance) leave
template <int N, int H>
__global__ void history_batch_snap_kernel(float* history, const float* normalized, int T, float* snap) {
    constexpr int D = N * H;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h0[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h0[r] = history[size_t(c) * HISTORY + r];
    for (int t = 0; t < T; ++t) {
        float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + t + 1 - HISTORY;      // after t + 1 advances row r holds token p, or an older row
            out[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + t + 1];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = r + T - HISTORY;
        history[size_t(c) * HISTORY + r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + T];
    }
}

struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}

template <int N, int H>
void native_ple_postops_impl(const float* projected_key, const float* hidden,
                             const float* value, const float* history,
                             const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    constexpr int D = N * H;
    static_assert(D % 256 == 0, "D must be a multiple of 256");
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,4*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    native_gr_rms_norm_weighted(projected_key,w.norm_key,b.key,N,H,NG_RMS_EPS,stream);
    native_gr_rms_norm_weighted(hidden,w.norm_query,b.query,N,H,NG_RMS_EPS,stream);
    auto st = static_cast<cudaStream_t>(stream);
    gate_kernel<N><<<H,512,0,st>>>(b.key,b.query,b.gate,1.0f / std::sqrt(float(N)));
    broadcast_kernel<N, H><<<D/256,256,0,st>>>(value,b.gate,b.gated);
    launch_check();
    native_gr_rms_norm_weighted(b.gated,w.norm_conv,b.normalized,N,H,NG_RMS_EPS,stream);
    conv_residual_kernel<N, H><<<D/256,256,0,st>>>(history,b.normalized,w.conv1d_f16,hidden,b.gated,b.conv,b.result);
    launch_check();
}

template <int N, int H>
void native_ple_postops_batch_impl(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, void* stream) {
    constexpr int D = N * H;
    constexpr int TileT = 32;
    static_assert(D % 256 == 0, "D must be a multiple of 256");
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const dim3 conv_grid(unsigned(D / 256), unsigned((T + TileT - 1) / TileT));
    fused_key_query_norm_gate_kernel<N, H, false><<<rows, 1024, 0, st>>>(
        key, hidden, w.norm_key, w.norm_query, gate, 1.0f / std::sqrt(float(N)), N, NG_RMS_EPS);
    fused_broadcast_rms_rep_kernel<N, H, false><<<rows, 1024, 0, st>>>(
        value, gate, w.norm_conv, gated, query_norm, N, NG_RMS_EPS);
    conv_residual_batch_tiled_kernel<N, H, TileT><<<conv_grid, 256, 0, st>>>(
        history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_kernel<N, H><<<D / 256, 256, 0, st>>>(history, query_norm, T);
    launch_check();
}

template <int N, int H>
void native_ple_postops_batch_snap_impl(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                        float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    constexpr int D = N * H;
    constexpr int TileT = 32;
    static_assert(D % 256 == 0, "D must be a multiple of 256");
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate || !snap)
        throw std::invalid_argument("native PLE postops batch (snapshots): null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const dim3 conv_grid(unsigned(D / 256), unsigned((T + TileT - 1) / TileT));
    fused_key_query_norm_gate_kernel<N, H, true><<<rows, 1024, 0, st>>>(
        key, hidden, w.norm_key, w.norm_query, gate, 1.0f / std::sqrt(float(N)), N, NG_RMS_EPS);
    fused_broadcast_rms_rep_kernel<N, H, true><<<rows, 1024, 0, st>>>(
        value, gate, w.norm_conv, gated, query_norm, N, NG_RMS_EPS);
    conv_residual_batch_tiled_kernel<N, H, TileT><<<conv_grid, 256, 0, st>>>(
        history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_snap_kernel<N, H><<<D / 256, 256, 0, st>>>(history, query_norm, T, snap);
    launch_check();
}
} // namespace

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    const int n_embd = w.n_embd > 0 ? w.n_embd : NG_N_EMBD;
    switch (n_embd) {
    case 2560: native_ple_postops_impl<2560, 4>(projected_key, hidden, value, history, w, b, stream); break;
    case 2048: native_ple_postops_impl<2048, 4>(projected_key, hidden, value, history, w, b, stream); break;
    default: throw std::invalid_argument("native PLE postops: unsupported n_embd=" + std::to_string(n_embd) + " (expected 2560 or 2048)");
    }
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    const int n_embd = w.n_embd > 0 ? w.n_embd : NG_N_EMBD;
    switch (n_embd) {
    case 2560: native_ple_postops_batch_impl<2560, 4>(key, hidden, value, history, w, query_norm, gated, gate, T, stream); break;
    case 2048: native_ple_postops_batch_impl<2048, 4>(key, hidden, value, history, w, query_norm, gated, gate, T, stream); break;
    default: throw std::invalid_argument("native PLE postops batch: unsupported n_embd=" + std::to_string(n_embd) + " (expected 2560 or 2048)");
    }
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    const int n_embd = w.n_embd > 0 ? w.n_embd : NG_N_EMBD;
    switch (n_embd) {
    case 2560: native_ple_postops_batch_snap_impl<2560, 4>(key, hidden, value, history, w, query_norm, gated, gate, T, snap, stream); break;
    case 2048: native_ple_postops_batch_snap_impl<2048, 4>(key, hidden, value, history, w, query_norm, gated, gate, T, snap, stream); break;
    default: throw std::invalid_argument("native PLE postops batch (snapshots): unsupported n_embd=" + std::to_string(n_embd) + " (expected 2560 or 2048)");
    }
}
} // namespace slender::kernels

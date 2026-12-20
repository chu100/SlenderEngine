// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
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

#include "slender/kernels/native_qsa_indexer.hpp"
#include "slender/core/geometry.hpp"
#include "slender/kernels/mrope.hpp"
#include "qsa_wht_indexer.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace slender::kernels {
namespace {
std::atomic<bool> enabled{false};
std::atomic<bool> bitplane_split{false};
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;
static_assert(D == slender::core::kCompiledGeometry.idx_key_dim && R == slender::core::kCompiledGeometry.idx_block && ROT == slender::core::kCompiledGeometry.n_rot,
              "native_qsa_indexer is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
template <bool FP16, bool SPLIT = false>
__device__ __forceinline__ void store_pooled(float* __restrict__ pooled, std::size_t blk, int d, float y) {
    if constexpr (FP16) {
        reinterpret_cast<__half*>(pooled)[blk * D + d] = __float2half_rn(y);
    } else if constexpr (SPLIT) {
        const uint32_t u = __float_as_uint(y);
        uint16_t* p16 = reinterpret_cast<uint16_t*>(pooled) + blk * (2 * D);
        p16[d] = static_cast<uint16_t>(u >> 16);
        p16[D + d] = static_cast<uint16_t>(u & 0xffffu);
    } else {
        pooled[blk * D + d] = y;
    }
}
// TAB (#280, SLENDER_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB, bool FP16 = false, bool SPLIT = false, bool WHT = false>
__device__ __forceinline__ void append_body(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int8_t* __restrict__ wht_q8, float* __restrict__ wht_meta,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, const RopeTab& rt) {
    __shared__ __align__(16) float values[D];
    __shared__ float partials[32];
    const int d = threadIdx.x;
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[(std::size_t) step_idx * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + (std::size_t) step_idx * D;
            const int slot = pos % R;
            float incoming = 0.0f;
            if (d < D) {
                // SET_ROWS stores F16; GET_ROWS expands those exact values to F32.
                incoming = __half2float(__float2half_rn(raw_step[d]));
                if (slot < R - 1) tail[slot * D + d] = incoming;
            }
            if (pos == 0 || slot == R - 1) {
                float mean = 0.0f;
                if (d < D) {
                    // The spare's four gather indices all name cell zero. Completed blocks
                    // use chronological slices; each graph ADD materializes an F32 sum.
                    float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < R; ++j)
                        sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
                    mean = __fmaf_rn(0.25f, sum, 0.0f); // SCALE includes a zero bias.
                }
                float square_sum = 0.0f;
                if (d < D) square_sum += mean * mean;
                square_sum = warp_sum(square_sum);
                const int lane = d % 32;
                if (lane == 0) partials[d / 32] = square_sum;
                __syncthreads();
                square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
                square_sum = warp_sum(square_sum);
                const float scale = rsqrtf(square_sum / D + epsilon);
                if (d < D) values[d] = scale * mean * gamma[d];
                __syncthreads();
                float y_out = 0.0f;
                if (d < D) {
                    const int b = pos / R;
                    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
                    float y = values[d];
                    if (d < ROT) {
                        const int pair = d % (ROT / 2);
                        // The spare (pos == 0) keeps its zero angle; under YaRN the mscale magnitude still rides in
                        // through cos(0) - which is exactly what the queries are scaled by, so the top-k is unmoved.
                        float c, s;
                        if (!(TAB && rope_tab_cs(rt, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
                            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
                            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                        }
                        const float a = values[pair], z = values[pair + ROT / 2];
                        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
                    }
                    y_out = y;
                    store_pooled<FP16, SPLIT>(pooled, std::size_t(b), d, y);
                    if (pos == 0) dead[d] = y;
                    else store_pooled<FP16, SPLIT>(pooled, std::size_t(b + 1), d, dead[d]);
                    if (d == 0 && pos != 0) *block_pos = rope_pos;
                }
#if !defined(__HIPCC__)
                if constexpr (WHT) {
                    if (wht_q8 != nullptr && wht_meta != nullptr) {
                        __syncthreads();
                        if (d < D) values[d] = y_out;
                        __syncthreads();
                        const int warp = d >> 5;
                        const int wlane = d & 31;
                        const int b = pos / R;
                        if (warp == 0) {
                            const float4 v = *reinterpret_cast<const float4*>(values + wlane * 4);
                            slender::kernels::wht128::pack_wht128_block_warp(v, wht_q8, wht_meta, b, wlane);
                        } else if (warp == 1 && pos != 0) {
                            const float4 vd = *reinterpret_cast<const float4*>(dead + wlane * 4);
                            slender::kernels::wht128::pack_wht128_block_warp(vd, wht_q8, wht_meta, b + 1, wlane);
                        }
                        __syncthreads();
                    }
                }
#else
                (void) wht_q8; (void) wht_meta; (void) y_out;
#endif
            }
        }
        if (n_steps > 1) __syncthreads();
    }
}
template <bool TAB, bool FP16 = false, bool SPLIT = false, bool WHT = false>
__global__ void append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int8_t* __restrict__ wht_q8, float* __restrict__ wht_meta,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, RopeTab rt) {
    append_body<TAB, FP16, SPLIT, WHT>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled,
                                       block_pos, wht_q8, wht_meta, max_cells, theta_scale, freq_scale, corr_low,
                                       corr_high, ext_factor, mscale, mtab, rt);
}
// engine-latency: the commit's appends of several QSA layers in one launch, one block per layer (blockIdx.x); each block
// first restores its layer's tail from the window's snapshot (the commit's copy_from_mapped), then runs append's body
template <bool TAB, bool FP16 = false, bool SPLIT = false, bool WHT = false>
__global__ void append_layers(const float* __restrict__ raw0, long long raw_stride, const int32_t* __restrict__ pos_dev,
                              int pos_stride, int n_steps, int pos_base, float epsilon, QsaIndexerLayers L, int max_cells,
                              float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                              float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
    append_body<TAB, FP16, SPLIT, WHT>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i], epsilon, tail,
                           L.dead[i], L.pooled[i], L.block_pos[i], L.wht_q8[i], L.wht_meta[i], max_cells, theta_scale, freq_scale,
                           corr_low, corr_high, ext_factor, mscale, mtab, rt);
}
// ---- C-2: the batched append.  The pooled key of a completed block b (its last cell pos = 4b+3), computed with
// the single append's arithmetic: keys rounded through F16, summed tail[0]+tail[1]+tail[2]+incoming in that order,
// the RMS norm, gamma, the rotation at pos_base + 4b.  `k(j)` is the key of the block's cell j: a row of this batch
// (cell >= p0) or the tail the previous batch left (cell < p0).  Only the batch's last completed block writes the
// spare after it (every earlier one's is overwritten by the next block in order).
template <bool TAB>
__device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int32_t* mtab, bool zero_pos,
                                              const RopeTab& rt) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        // The same rotation the single append applies, rope_scaling.hpp's helper shared: under none this is
        // today's cosf/sinf; under linear/YaRN the pooled keys move with the cache's K, and the spare's zero
        // angle carries the mscale magnitude through cos(0) exactly as the single append's does.
        float c, s;
        if (!(TAB && rope_tab_cs(rt, zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
            const float theta_extrap = (zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        }
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}
__device__ __forceinline__ float norm_scale(float mean, float* partials, int d) {
    float square_sum = d < D ? mean * mean : 0.0f;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    return square_sum;
}
// cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead
template <bool TAB, bool FP16 = false, bool SPLIT = false, bool WHT = false>
__global__ void append_first(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                             float* __restrict__ dead, float* __restrict__ pooled,
                             int8_t* __restrict__ wht_q8, float* __restrict__ wht_meta, float theta_scale,
                             float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                             const int32_t* __restrict__ mtab, RopeTab rt) {
    const int d = threadIdx.x;
    __shared__ __align__(16) float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        const float incoming = __half2float(__float2half_rn(raw[d]));
        float sum = incoming;
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, incoming);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    float y_out = 0.0f;
    if (d < D) {
        const float y = pooled_value<TAB>(values, d, 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                     mtab, true, rt);
        y_out = y;
        store_pooled<FP16, SPLIT>(pooled, 0, d, y);
        dead[d] = y;
    }
#if !defined(__HIPCC__)
    if constexpr (WHT) {
        __syncthreads();
        if (d < D) values[d] = y_out;
        __syncthreads();
        if ((d >> 5) == 0) {
            const int wlane = d & 31;
            const float4 v = *reinterpret_cast<const float4*>(values + wlane * 4);
            slender::kernels::wht128::pack_wht128_block_warp(v, wht_q8, wht_meta, 0, wlane);
        }
    }
#else
    (void) wht_q8; (void) wht_meta; (void) y_out;
#endif
}
template <bool TAB, bool FP16 = false, bool SPLIT = false, bool WHT = false>
__global__ void append_blocks(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, const float* __restrict__ tail,
                              const float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                              int8_t* __restrict__ wht_q8, float* __restrict__ wht_meta,
                              int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt) {
    const int64_t b = first_block + blockIdx.x;
    const int d = threadIdx.x;
    __shared__ __align__(16) float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        auto key = [&](int j) -> float {
            const int64_t cell = b * R + j;
            return cell >= p0 ? __half2float(__float2half_rn(raw[(cell - p0) * D + d])) : tail[j * D + d];
        };
        float sum = key(0);
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, key(j));
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    float y_out = 0.0f;
    if (d < D) {
        const int rope_pos = pos_base + R * (int) b;
        y_out = pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                  ext_factor, mscale, mtab, false, rt);
        store_pooled<FP16, SPLIT>(pooled, std::size_t(b), d, y_out);
        if (b == last_block) {
            store_pooled<FP16, SPLIT>(pooled, std::size_t(b + 1), d, dead[d]);
            if (d == 0) *block_pos = rope_pos;
        }
    }
#if !defined(__HIPCC__)
    if constexpr (WHT) {
        __syncthreads();
        if (d < D) values[d] = y_out;
        __syncthreads();
        const int warp = d >> 5;
        const int wlane = d & 31;
        if (warp == 0) {
            const float4 v = *reinterpret_cast<const float4*>(values + wlane * 4);
            slender::kernels::wht128::pack_wht128_block_warp(v, wht_q8, wht_meta, b, wlane);
        } else if (warp == 1 && b == last_block) {
            const float4 vd = *reinterpret_cast<const float4*>(dead + wlane * 4);
            slender::kernels::wht128::pack_wht128_block_warp(vd, wht_q8, wht_meta, b + 1, wlane);
        }
    }
#else
    (void) wht_q8; (void) wht_meta; (void) y_out;
#endif
}
// the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any
__global__ void append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    const int64_t last = p0 + n - 1;
    int64_t cell = last - ((last % R) - s + R) % R;       // the last cell <= last with cell % 4 == s
    if (cell < p0) return;
    tail[s * D + d] = __half2float(__float2half_rn(raw[(cell - p0) * D + d]));
}
struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}
} // namespace

void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_indexer_set_bitplane_split(bool value) { bitplane_split.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_bitplane_split() { return bitplane_split.load(std::memory_order_relaxed); }
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                                     const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency/scaling and explicit stream");
    const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
    const std::size_t pelem = b.pooled_fp16 ? 2 : 4;
    const bool has_wht = (b.wht_q8 != nullptr || b.wht_meta != nullptr);
    if (has_wht && (b.wht_q8 == nullptr || b.wht_meta == nullptr))
        throw std::invalid_argument("native QSA indexer requires both wht_q8 and wht_meta when WHT plane is attached");
    const std::size_t n_blk_cap = std::size_t(max_cells / R + 1);
    const Span spans[] = {{raw,std::size_t(n_steps)*D*4},{relative_pos_device,pos_span},{gamma,D*4},{b.tail,(R-1)*D*4},
        {b.dead,D*4},{b.pooled,n_blk_cap*D*pelem},{b.block_pos,4},
        {b.wht_q8, n_blk_cap * D}, {b.wht_meta, n_blk_cap * 8}};
    const int n_spans = has_wht ? 9 : 7;
    for (int i = 0; i < n_spans; ++i) validate(spans[i]);
    for (int i = 0; i < n_spans; ++i) for (int j = i + 1; j < n_spans; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const RopeTab rt = rope_table_for(scaling);
    const bool split = !b.pooled_fp16 && native_qsa_indexer_bitplane_split();
    const bool wht = has_wht && !b.pooled_fp16 && !split;
    auto launch_append = [&](auto tab_tag, auto fp16_tag, auto split_tag, auto wht_tag) {
        append<decltype(tab_tag)::value, decltype(fp16_tag)::value, decltype(split_tag)::value, decltype(wht_tag)::value>
            <<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(
            raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,b.wht_q8,b.wht_meta,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt);
    };
    if (rt.cos != nullptr) {
        if (b.pooled_fp16) launch_append(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else if (split) launch_append(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (wht) launch_append(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
        else launch_append(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    } else {
        if (b.pooled_fp16) launch_append(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else if (split) launch_append(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (wht) launch_append(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
        else launch_append(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || n_layers <= 0) return;
    if (!stream || n_layers > QsaIndexerLayers::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
    const std::size_t pelem = layers.pooled_fp16 ? 2 : 4;
    const std::size_t n_blk_cap = std::size_t(max_cells / R + 1);
    bool any_wht = false;
    for (int i = 0; i < n_layers; ++i) {   // the per-layer append's span checks, layer by layer
        const bool lwht = (layers.wht_q8[i] != nullptr || layers.wht_meta[i] != nullptr);
        if (lwht && (layers.wht_q8[i] == nullptr || layers.wht_meta[i] == nullptr))
            throw std::invalid_argument("native QSA indexer (layers): requires both wht_q8 and wht_meta");
        any_wht = any_wht || lwht;
        const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
        const Span spans[] = {{raw0 + (std::size_t) i * (std::size_t) raw_stride, std::size_t(n_steps)*D*4},
            {relative_pos_device,pos_span},{layers.gamma[i],D*4},{layers.tail[i],(R-1)*D*4},{layers.dead[i],D*4},
            {layers.pooled[i],n_blk_cap*D*pelem},{layers.block_pos[i],4},
            {layers.wht_q8[i], n_blk_cap * D}, {layers.wht_meta[i], n_blk_cap * 8}};
        const int n_spans = lwht ? 9 : 7;
        for (int a = 0; a < n_spans; ++a) validate(spans[a]);
        for (int a = 0; a < n_spans; ++a) for (int b = a + 1; b < n_spans; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool split = !layers.pooled_fp16 && native_qsa_indexer_bitplane_split();
    const bool wht = any_wht && !layers.pooled_fp16 && !split;
    auto launch_layers = [&](auto tab_tag, auto fp16_tag, auto split_tag, auto wht_tag) {
        append_layers<decltype(tab_tag)::value, decltype(fp16_tag)::value, decltype(split_tag)::value, decltype(wht_tag)::value>
            <<<n_layers, THREADS, 0, st>>>(
            raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (layers.pooled_fp16) launch_layers(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else if (split) launch_layers(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (wht) launch_layers(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
        else launch_layers(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    } else {
        if (layers.pooled_fp16) launch_layers(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else if (split) launch_layers(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (wht) launch_layers(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
        else launch_layers(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    native_qsa_indexer_append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || p0 < 0 || p0 + n > max_cells ||
        max_cells > INT32_MAX || pos_base < 0 || pos_base % R || int64_t(pos_base) + max_cells > INT32_MAX ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (batch): bad geometry, positions, parameters or scaling");
    const bool has_wht = (b.wht_q8 != nullptr || b.wht_meta != nullptr);
    if (has_wht && (b.wht_q8 == nullptr || b.wht_meta == nullptr))
        throw std::invalid_argument("native QSA indexer (batch): requires both wht_q8 and wht_meta");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const float fsf = k.freq_scale, cl = k.corr_low, ch = k.corr_high, ef = k.ext_factor, ms = k.attn_factor;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* mtab = mrope_table();
    const RopeTab rt = rope_table_for(scaling);
    const bool split = !b.pooled_fp16 && native_qsa_indexer_bitplane_split();
    const bool wht = has_wht && !b.pooled_fp16 && !split;
    auto launch_first = [&](auto tab_tag, auto fp16_tag, auto split_tag, auto wht_tag) {
        append_first<decltype(tab_tag)::value, decltype(fp16_tag)::value, decltype(split_tag)::value, decltype(wht_tag)::value>
            <<<1, THREADS, 0, st>>>(
            raw, gamma, epsilon, b.dead, b.pooled, b.wht_q8, b.wht_meta, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    };
    if (p0 == 0) {
        if (rt.cos != nullptr) {
            if (b.pooled_fp16) launch_first(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            else if (split) launch_first(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            else if (wht) launch_first(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
            else launch_first(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        } else {
            if (b.pooled_fp16) launch_first(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            else if (split) launch_first(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            else if (wht) launch_first(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
            else launch_first(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;       // the smallest b with 4b+3 >= p0
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;   // the largest b with 4b+3 <= p0+n-1
    auto launch_blocks = [&](auto tab_tag, auto fp16_tag, auto split_tag, auto wht_tag) {
        append_blocks<decltype(tab_tag)::value, decltype(fp16_tag)::value, decltype(split_tag)::value, decltype(wht_tag)::value>
            <<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(
            raw, n, p0, pos_base, gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos, b.wht_q8, b.wht_meta,
            first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    };
    if (hi >= first) {
        if (rt.cos != nullptr) {
            if (b.pooled_fp16) launch_blocks(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            else if (split) launch_blocks(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            else if (wht) launch_blocks(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
            else launch_blocks(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        } else {
            if (b.pooled_fp16) launch_blocks(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            else if (split) launch_blocks(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            else if (wht) launch_blocks(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
            else launch_blocks(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
    append_tail<<<R - 1, D, 0, st>>>(raw, n, p0, b.tail);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace slender::kernels

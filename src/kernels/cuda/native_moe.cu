// Arithmetic adapted from the MIT-licensed pinned ggml CUDA
// moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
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
#include <cuda_runtime.h>
#include "slender/kernels/native_moe.hpp"
#include "slender/kernels/dp4a.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/kernels/verify_kernels.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace slender::kernels {
namespace {
std::atomic<bool> enabled{false};
// GATED (S26 SLENDER_LFUSE): `shared` is the shared expert's unscaled output and sg its raw gate logit per token;
// the row is scaled here as shared_expert_multi did (native_scalar_sigmoid_multi_kernel's expression, then one
// rounded multiply = scale_rows_kernel's `out *= g`), then added as before
template<bool ZADD = false, bool GATED = false>
__global__ void combine(const float* parts_, const float* weights_,
                        const float* shared_, float* output_,
                        int64_t n_embd, int k, const float* sg_ = nullptr) {
    const float* SLENDER_PDL_RESTRICT parts = parts_;
    const float* SLENDER_PDL_RESTRICT weights = weights_;
    const float* SLENDER_PDL_RESTRICT shared = shared_;
    float* SLENDER_PDL_RESTRICT output = output_;
    const float* SLENDER_PDL_RESTRICT sg = sg_;
    // blockIdx.y = the token of a multi-token launch (0 for the single one)
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    pdl_wait();
    if (col >= n_embd) return;
    // ZADD: a part is 0.0f + hit (the zeroed row plus moe_hit_add of the verify window), rounded as that add
    float p0 = parts[col];
    if (ZADD) p0 = 0.0f + p0;
    float sum = p0 * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        float p = parts[int64_t(expert) * n_embd + col];
        if (ZADD) p = 0.0f + p;
        sum += p * weights[expert];
    }
    if constexpr (GATED) {
        // contraction off in this block only: the product is rounded on its own (scale_rows' store), then added
#if defined(__HIPCC__)
#pragma clang fp contract(off)
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        const float sh = shared[col] * g;
        sum += sh;
#else
        const float g = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-sg[tk])));
        const float sh = __fmul_rn(shared[col], g);
        sum = __fadd_rn(sum, sh);
#endif
    } else {
        if (shared) sum += shared[col];
    }
    output[col] = sum;
    pdl_trigger();
}
__device__ __forceinline__ float zadd_f32(float x) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return 0.0f + x;
#else
    return __fadd_rn(0.0f, x);
#endif
}
__device__ __forceinline__ float4 load_mapped_f4(const float4* p) {
#if defined(__HIPCC__)
    const volatile float4* vp = reinterpret_cast<const volatile float4*>(p);
    return *const_cast<const float4*>(vp);
#else
    return __ldcv(p);
#endif
}
template<int K_TOP, bool GATED = false>
__global__ void combine_k_vec4(const float4* parts4_, const float* weights_,
                               const float4* shared4_, float4* output4_,
                               int64_t n4, const float* sg_ = nullptr) {
    const float4* SLENDER_PDL_RESTRICT parts4 = parts4_;
    const float* SLENDER_PDL_RESTRICT weights = weights_;
    const float4* SLENDER_PDL_RESTRICT shared4 = shared4_;
    float4* SLENDER_PDL_RESTRICT output4 = output4_;
    const float* SLENDER_PDL_RESTRICT sg = sg_;
    const int64_t tk = blockIdx.y;
    parts4 += tk * K_TOP * n4;
    weights += tk * K_TOP;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    pdl_wait();
    if (c4 >= n4) return;
    const float w0 = weights[0];
    const float4 p0 = parts4[c4];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < K_TOP; ++expert) {
        const float w = weights[expert];
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    if constexpr (GATED) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        sum.x += sh.x * g;
        sum.y += sh.y * g;
        sum.z += sh.z * g;
        sum.w += sh.w * g;
#else
        const float g = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-sg[tk])));
        sum.x = __fadd_rn(sum.x, __fmul_rn(sh.x, g));
        sum.y = __fadd_rn(sum.y, __fmul_rn(sh.y, g));
        sum.z = __fadd_rn(sum.z, __fmul_rn(sh.z, g));
        sum.w = __fadd_rn(sum.w, __fmul_rn(sh.w, g));
#endif
    } else {
        sum.x += sh.x;
        sum.y += sh.y;
        sum.z += sh.z;
        sum.w += sh.w;
    }
    output4[c4] = sum;
    pdl_trigger();
}
template<int K_TOP, bool GATED = false>
__global__ void combine_k_vec4_hits(const float4* parts4_, const float4* hits4_,
                                    const int32_t* dst_, const int32_t* count_,
                                    const float* weights_, const float4* shared4_,
                                    float4* output4_, int64_t n4, const float* sg_ = nullptr) {
    const float4* SLENDER_PDL_RESTRICT parts4 = parts4_;
    const float4* SLENDER_PDL_RESTRICT hits4 = hits4_;
    const int32_t* SLENDER_PDL_RESTRICT dst = dst_;
    const int32_t* SLENDER_PDL_RESTRICT count = count_;
    const float* SLENDER_PDL_RESTRICT weights = weights_;
    const float4* SLENDER_PDL_RESTRICT shared4 = shared4_;
    float4* SLENDER_PDL_RESTRICT output4 = output4_;
    const float* SLENDER_PDL_RESTRICT sg = sg_;
    const int64_t tk = blockIdx.y;
    __shared__ int hit_mask;
    if (threadIdx.x == 0) hit_mask = 0;
    parts4 += tk * K_TOP * n4;
    hits4 += tk * K_TOP * n4;
    weights += tk * K_TOP;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    __syncthreads();
    pdl_wait();
    const int nh = *count;
    for (int h = threadIdx.x; h < nh; h += blockDim.x) {
        const int r = dst[h];
        if (r / K_TOP == (int) tk) atomicOr(&hit_mask, 1 << (r % K_TOP));
    }
    __syncthreads();
    const int mask = hit_mask;
    if (c4 >= n4) return;
    const float w0 = weights[0];
    float4 p0 = parts4[c4];
    if (mask & 1) { const float4 hh = hits4[c4]; p0.x += hh.x; p0.y += hh.y; p0.z += hh.z; p0.w += hh.w; }
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < K_TOP; ++expert) {
        const float w = weights[expert];
        float4 p = parts4[int64_t(expert) * n4 + c4];
        if ((mask >> expert) & 1) { const float4 hh = hits4[int64_t(expert) * n4 + c4]; p.x += hh.x; p.y += hh.y; p.z += hh.z; p.w += hh.w; }
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    if constexpr (GATED) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        sum.x += sh.x * g;
        sum.y += sh.y * g;
        sum.z += sh.z * g;
        sum.w += sh.w * g;
#else
        const float g = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-sg[tk])));
        sum.x = __fadd_rn(sum.x, __fmul_rn(sh.x, g));
        sum.y = __fadd_rn(sum.y, __fmul_rn(sh.y, g));
        sum.z = __fadd_rn(sum.z, __fmul_rn(sh.z, g));
        sum.w = __fadd_rn(sum.w, __fmul_rn(sh.w, g));
#endif
    } else {
        sum.x += sh.x;
        sum.y += sh.y;
        sum.z += sh.z;
        sum.w += sh.w;
    }
    output4[c4] = sum;
    pdl_trigger();
}
__device__ __forceinline__ unsigned long long moe_now_ns() {
    unsigned long long t;
#if defined(SLENDER_HIP_GFX906)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}
// W5-D1 / Wave E2 / Wave 4A: Fused wait_flag_ge + copy_rows_from_mapped + moe_hit_add + combine (0-ULP bit-exact).
// Hit rows ((mask >> e) & 1): read ONLY hits4 with 0.0f + hit (-0.0f normalization), ZERO read of parts_out or mapped4.
// CPU miss rows (!((mask >> e) & 1)): poll wait_flag >= wait_val (when wait_flag != nullptr) + __threadfence_system(),
// then read directly from mapped host memory via cache-volatile load_mapped_f4.
template<int K_TOP, bool GATED = false>
__global__ void combine_k_vec4_hits_mapped(const float4* mapped4_, const float4* hits4_,
                                           const int32_t* dst_, const int32_t* count_,
                                           const float* weights_, const float4* shared4_,
                                           float4* output4_, int64_t n4, const float* sg_ = nullptr,
                                           const uint32_t* wait_flag_ = nullptr, uint32_t wait_val = 0,
                                           volatile unsigned long long* t_in_ = nullptr,
                                           const volatile uint32_t* skip_ = nullptr) {
    const float4* mapped4 = mapped4_;
    const float4* SLENDER_PDL_RESTRICT hits4 = hits4_;
    const int32_t* SLENDER_PDL_RESTRICT dst = dst_;
    const int32_t* SLENDER_PDL_RESTRICT count = count_;
    const float* SLENDER_PDL_RESTRICT weights = weights_;
    const float4* SLENDER_PDL_RESTRICT shared4 = shared4_;
    float4* SLENDER_PDL_RESTRICT output4 = output4_;
    const float* SLENDER_PDL_RESTRICT sg = sg_;
    const int64_t tk = blockIdx.y;
    __shared__ int hit_mask;
    if (threadIdx.x == 0) hit_mask = 0;
    mapped4 += tk * K_TOP * n4;
    hits4 += tk * K_TOP * n4;
    weights += tk * K_TOP;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    __syncthreads();
    pdl_wait();
    const int nh = *count;
    for (int h = threadIdx.x; h < nh; h += blockDim.x) {
        const int r = dst[h];
        if (r / K_TOP == (int) tk) atomicOr(&hit_mask, 1 << (r % K_TOP));
    }
    __syncthreads();
    const int mask = hit_mask;
    if (wait_flag_ != nullptr) {
        // Every CTA with at least one CPU miss waits before reading mapped host rows; CTA (0, 0) also waits so the
        // host ring has retired before the kernel exits even on an all-hit layer, unless skip_ signals GPU-handled
        // all-hit bypass (*skip_ == wait_val) where all rows are hits and the host skips pool() for this layer.
        const bool skip_ring = (skip_ != nullptr && *skip_ == wait_val);
        const bool need_wait = !skip_ring && ((mask != ((1 << K_TOP) - 1)) || (blockIdx.x == 0 && blockIdx.y == 0));
        if (need_wait) {
            if (threadIdx.x == 0) {
                if (t_in_ != nullptr && blockIdx.x == 0 && blockIdx.y == 0) *t_in_ = moe_now_ns();
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                // system-scope acquire: the host's row stores are ordered before its flag store, and every later read of
                // the mapped rows is ordered after this load
                uint32_t wv;
                do {
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(wv) : "l"(wait_flag_) : "memory");
                    if (wv >= wait_val) break;
                    slender_spin_pause();
                } while (true);
#else
                const volatile uint32_t* wf = wait_flag_;
                while (*wf < wait_val) slender_spin_pause();
#endif
                __threadfence_system();
            }
            __syncthreads();
        }
    }
    if (c4 >= n4) return;
    const float w0 = weights[0];
    float4 p0;
    if (mask & 1) {
        const float4 hh = hits4[c4];
        p0 = make_float4(zadd_f32(hh.x), zadd_f32(hh.y), zadd_f32(hh.z), zadd_f32(hh.w));
    } else {
        p0 = load_mapped_f4(mapped4 + c4);
    }
#if defined(__HIPCC__)
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#else
    float4 sum = make_float4(__fmul_rn(p0.x, w0), __fmul_rn(p0.y, w0), __fmul_rn(p0.z, w0), __fmul_rn(p0.w, w0));
#endif
#pragma unroll
    for (int expert = 1; expert < K_TOP; ++expert) {
        const float w = weights[expert];
        float4 p;
        if ((mask >> expert) & 1) {
            const float4 hh = hits4[int64_t(expert) * n4 + c4];
            p = make_float4(zadd_f32(hh.x), zadd_f32(hh.y), zadd_f32(hh.z), zadd_f32(hh.w));
        } else {
            p = load_mapped_f4(mapped4 + int64_t(expert) * n4 + c4);
        }
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    if constexpr (GATED) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        sum.x += sh.x * g;
        sum.y += sh.y * g;
        sum.z += sh.z * g;
        sum.w += sh.w * g;
#else
        const float g = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-sg[tk])));
        sum.x = __fadd_rn(sum.x, __fmul_rn(sh.x, g));
        sum.y = __fadd_rn(sum.y, __fmul_rn(sh.y, g));
        sum.z = __fadd_rn(sum.z, __fmul_rn(sh.z, g));
        sum.w = __fadd_rn(sum.w, __fmul_rn(sh.w, g));
#endif
    } else {
        sum.x += sh.x;
        sum.y += sh.y;
        sum.z += sh.z;
        sum.w += sh.w;
    }
    output4[c4] = sum;
    pdl_trigger();
}
bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
constexpr int kCombineVec4Threads =
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    32;   // 1 wave32 per CTA -> 16 CTAs at N=2048 (saturates all 14 RX 6600M CUs instead of 4/14!)
#else
    128;
#endif
}
void native_moe_combine_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    if ((k == 10 || k == 8) && shared != nullptr && (n_embd & 3) == 0 &&
        (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0) {
        const int64_t n4 = n_embd >> 2;
        if (k == 8) {
            launch_pdl(combine_k_vec4<8, false>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads)), dim3(kCombineVec4Threads), 0, static_cast<cudaStream_t>(stream),
                       reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
                       reinterpret_cast<float4*>(output), n4, (const float*) nullptr);
        } else {
            launch_pdl(combine_k_vec4<10, false>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads)), dim3(kCombineVec4Threads), 0, static_cast<cudaStream_t>(stream),
                       reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
                       reinterpret_cast<float4*>(output), n4, (const float*) nullptr);
        }
    } else {
        launch_pdl(combine<false, false>, dim3(unsigned((n_embd + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream),
                   parts, weights, shared, output, n_embd, int(k), (const float*) nullptr);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_moe_combine_hits_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k, int n_tok) {
    return (k == 10 || k == 8) && shared != nullptr && n_tok >= 1 && n_tok <= kVerifyMaxT && n_embd > 0 && (n_embd & 3) == 0 &&
           (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0;
}
void native_moe_combine_multi_hits_added(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                         const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                         int n_tok, void* stream) {
    if (!stream || !native_moe_combine_hits_supported(parts, shared, output, n_embd, k, n_tok) || ((uintptr_t) hits & 15u) != 0)
        throw std::invalid_argument("native MoE combine (hits added) requires k in {8, 10}, aligned spans, 1..8 tokens (16 in a wide build)");
    const int64_t n4 = n_embd >> 2;
    if (k == 8) {
        launch_pdl(combine_k_vec4_hits<8, false>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok), dim3(kCombineVec4Threads), 0,
                   static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts),
                   reinterpret_cast<const float4*>(hits), dst, count, weights,
                   reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4,
                   (const float*) nullptr);
    } else {
        launch_pdl(combine_k_vec4_hits<10, false>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok), dim3(kCombineVec4Threads), 0,
                   static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts),
                   reinterpret_cast<const float4*>(hits), dst, count, weights,
                   reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4,
                   (const float*) nullptr);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_hits_added_gated(const float* parts, const float* hits, const int32_t* dst,
                                               const int32_t* count, const float* weights, const float* shared,
                                               const float* shared_gate, float* output, int64_t n_embd, int64_t k,
                                               int n_tok, void* stream) {
    if (!stream || !shared_gate || !native_moe_combine_hits_supported(parts, shared, output, n_embd, k, n_tok) ||
        ((uintptr_t) hits & 15u) != 0)
        throw std::invalid_argument("native MoE combine (hits added, gated) requires k in {8, 10}, aligned spans, shared_gate");
    const int64_t n4 = n_embd >> 2;
    if (k == 8) {
        launch_pdl(combine_k_vec4_hits<8, true>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok), dim3(kCombineVec4Threads), 0,
                   static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts),
                   reinterpret_cast<const float4*>(hits), dst, count, weights,
                   reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4, shared_gate);
    } else {
        launch_pdl(combine_k_vec4_hits<10, true>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok), dim3(kCombineVec4Threads), 0,
                   static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts),
                   reinterpret_cast<const float4*>(hits), dst, count, weights,
                   reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4, shared_gate);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_moe_combine_hits_mapped_supported(const float* mapped, const float* hits, const float* shared,
                                              const float* output, int64_t n_embd, int64_t k, int n_tok) {
    return (k == 10 || k == 8) && mapped != nullptr && hits != nullptr && shared != nullptr && output != nullptr &&
           n_tok >= 1 && n_tok <= kVerifyMaxT && n_embd > 0 && (n_embd & 3) == 0 &&
           (((uintptr_t) mapped | (uintptr_t) hits | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0;
}
void native_moe_combine_multi_hits_mapped(const float* mapped, const float* hits, const int32_t* dst,
                                          const int32_t* count, const float* weights, const float* shared,
                                          float* output, int64_t n_embd, int64_t k, int n_tok, void* stream,
                                          const float* shared_gate,
                                          const uint32_t* wait_flag, uint32_t wait_val,
                                          unsigned long long* t_in, const uint32_t* skip) {
    if (!stream || !dst || !count || !weights ||
        !native_moe_combine_hits_mapped_supported(mapped, hits, shared, output, n_embd, k, n_tok))
        throw std::invalid_argument("native MoE combine (hits mapped) requires k in {8, 10}, aligned spans, 1..kVerifyMaxT tokens");
    const int64_t n4 = n_embd >> 2;
    const dim3 grid(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok);
    const auto s = static_cast<cudaStream_t>(stream);
    volatile unsigned long long* const vt_in = static_cast<volatile unsigned long long*>(t_in);
    const volatile uint32_t* const vskip = static_cast<const volatile uint32_t*>(skip);
    if (shared_gate != nullptr) {
        if (k == 8) {
            launch_pdl(combine_k_vec4_hits_mapped<8, true>, grid, dim3(kCombineVec4Threads), 0, s,
                       reinterpret_cast<const float4*>(mapped), reinterpret_cast<const float4*>(hits), dst, count,
                       weights, reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4,
                       shared_gate, wait_flag, wait_val, vt_in, vskip);
        } else {
            launch_pdl(combine_k_vec4_hits_mapped<10, true>, grid, dim3(kCombineVec4Threads), 0, s,
                       reinterpret_cast<const float4*>(mapped), reinterpret_cast<const float4*>(hits), dst, count,
                       weights, reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4,
                       shared_gate, wait_flag, wait_val, vt_in, vskip);
        }
    } else {
        if (k == 8) {
            launch_pdl(combine_k_vec4_hits_mapped<8, false>, grid, dim3(kCombineVec4Threads), 0, s,
                       reinterpret_cast<const float4*>(mapped), reinterpret_cast<const float4*>(hits), dst, count,
                       weights, reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4,
                       (const float*) nullptr, wait_flag, wait_val, vt_in, vskip);
        } else {
            launch_pdl(combine_k_vec4_hits_mapped<10, false>, grid, dim3(kCombineVec4Threads), 0, s,
                       reinterpret_cast<const float4*>(mapped), reinterpret_cast<const float4*>(hits), dst, count,
                       weights, reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4,
                       (const float*) nullptr, wait_flag, wait_val, vt_in, vskip);
        }
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    if ((k == 10 || k == 8) && shared != nullptr && (n_embd & 3) == 0 &&
        (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0) {
        const int64_t n4 = n_embd >> 2;
        if (k == 8) {
            launch_pdl(combine_k_vec4<8, false>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok), dim3(kCombineVec4Threads), 0,
                       static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts), weights,
                       reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4,
                       (const float*) nullptr);
        } else {
            launch_pdl(combine_k_vec4<10, false>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok), dim3(kCombineVec4Threads), 0,
                       static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts), weights,
                       reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4,
                       (const float*) nullptr);
        }
    } else {
        launch_pdl(combine<false, false>, dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), dim3(256), 0,
                   static_cast<cudaStream_t>(stream), parts, weights, shared, output, n_embd, int(k),
                   (const float*) nullptr);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_gated(const float* parts, const float* weights, const float* shared,
                                    const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                    void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || !shared || !shared_gate)
        throw std::invalid_argument("native MoE combine (multi, gated) requires a stream, width, 1..15 experts, tokens, shared, shared_gate");
    if ((k == 10 || k == 8) && (n_embd & 3) == 0 &&
        (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0) {
        const int64_t n4 = n_embd >> 2;
        if (k == 8) {
            launch_pdl(combine_k_vec4<8, true>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok), dim3(kCombineVec4Threads), 0,
                       static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts), weights,
                       reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4, shared_gate);
        } else {
            launch_pdl(combine_k_vec4<10, true>, dim3(unsigned((n4 + kCombineVec4Threads - 1) / kCombineVec4Threads), (unsigned) n_tok), dim3(kCombineVec4Threads), 0,
                       static_cast<cudaStream_t>(stream), reinterpret_cast<const float4*>(parts), weights,
                       reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4, shared_gate);
        }
    } else {
        launch_pdl(combine<false, true>, dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), dim3(256), 0,
                   static_cast<cudaStream_t>(stream), parts, weights, shared, output, n_embd, int(k), shared_gate);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || !shared || !shared_gate)
        throw std::invalid_argument("native MoE combine (hits, gated) requires a stream, width, 1..15 experts, tokens");
    launch_pdl(combine<true, true>, dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), dim3(256), 0,
               static_cast<cudaStream_t>(stream), hits, weights, shared, output, n_embd, int(k), shared_gate);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_hits(const float* hits, const float* weights, const float* shared, float* output,
                                   int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (hits) requires a stream, width, 1..15 experts, tokens");
    launch_pdl(combine<true, false>, dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), dim3(256), 0,
               static_cast<cudaStream_t>(stream), hits, weights, shared, output, n_embd, int(k),
               (const float*) nullptr);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}

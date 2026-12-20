// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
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
#include "slender/core/emulate.hpp"
#include "slender/kernels/native_router.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace slender::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}

// Item D6-a: Single 1-CTA fused top-K router + all-resident grouped plan builder (0-ULP bit-exact with
// native_router_topk + resident_plan).
// Phase 1: 1 warp per token row (up to MAX_WARPS = 8 or 16 tokens) runs the exact FP32 softmax-before-top-K +
// norm_topk_prob arithmetic and stages selected expert IDs into shared memory s_ids[0..n_tok*K).
// Phase 2: all n = n_tok * K entries resolve residency via res[], check all-resident invariant, group duplicate
// experts in first-occurrence order with ascending entry indices, and write the exact resident_plan layout
// (counts | start | dst | tok | pad | ptr | ptr2 | start2) directly from shared memory in the same launch.
template <int NE, int K, int MAX_WARPS>
__launch_bounds__(MAX_WARPS * 32, 1)
__global__ void route_topk_plan_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                       float* __restrict__ weights, int n_tok,
                                       const int32_t* __restrict__ res, const uint8_t* cache_base,
                                       const unsigned long long* slot_off, long long blob,
                                       int32_t* __restrict__ pl, long long capx,
                                       volatile uint32_t* plan_err) {
    static_assert(NE % 32 == 0 && NE >= 32 && NE <= 512, "experts in whole warps up to 512");
    static_assert(K >= 1 && K <= 16, "top-k in 1..16");
    static_assert(MAX_WARPS == 4 || MAX_WARPS == 8 || MAX_WARPS == 16, "MAX_WARPS must be 4, 8, or 16");
    constexpr int V = NE / 32;
    constexpr int PLAN_MAX = MAX_WARPS * 16;   // 64 for T<=4, 128 for T<=8, 256 for T<=16 (always >= n_tok * K)
    constexpr int PLAN_NW = PLAN_MAX / 32;     // 2 warps for T<=4, 4 warps for T<=8, 8 warps for T<=16

    __shared__ int32_t s_ids[PLAN_MAX];
    __shared__ int32_t s_excl[PLAN_MAX];
    __shared__ int32_t s_wsum[PLAN_NW];
    __shared__ int s_bad;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_bad = 0;

    if (warp < n_tok) {
        const float* row_logits = logits + (size_t) warp * NE;
        int32_t* row_ids = ids + (size_t) warp * K;
        float* row_weights = weights + (size_t) warp * K;
        float values[V];
#pragma unroll
        for (int i = 0; i < V; ++i) values[i] = row_logits[lane + i * 32];
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        for (int rank = 0; rank < K; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < V; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if ((expert & 31) == lane) {
                values[expert / 32] = -INFINITY;
                row_ids[rank] = expert;
                s_ids[warp * K + rank] = expert;
                selected_sum += best;
            }
            if (rank == lane) selected = best;
        }
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < K) row_weights[lane] = selected * inverse_selected_sum;
    }
    __syncthreads();

    const int n = n_tok * K;
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    // W5-D1: 1-warp __match_any_sync Phase 2 for n <= 32 (zero extra barriers, zero O(n^2) SMEM scan).
    if (n <= 32) {
        if (warp != 0) return;
        const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
        const int32_t slot = (lane < n && eid >= 0 && eid < NE) ? res[eid] : -1;
        if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
            if (lane == 0) {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;

        const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
        const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
        const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
        const bool is_first = (lane < n) && (first_j == lane);
        const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
        const int my_cnt = is_first ? __popc(match) : 0;
        const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        const int excl = pref - my_pack;
        const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
        if (is_first) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (lane < n) {
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = lane;
            tok[out_idx] = lane / K;
        }
        if (lane == 31) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
        return;
    }
#endif
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < NE) ? res[eid] : -1;
        if (slot < 0) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    if (warp < PLAN_NW) {
        const int my_cnt = is_first ? count_same : 0;
        const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (lane == 31) s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < PLAN_NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < PLAN_NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / K;
    }
    if (tid == 0) {
        int groups = 0;
#pragma unroll
        for (int w = 0; w < PLAN_NW; ++w) groups += s_wsum[w];
        groups &= 0xffff;
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}

// Generic runtime (n_expert <= 512, n_expert % 32 == 0, 1 <= k <= 16) variant of route_topk_plan_kernel.
template <int MAX_WARPS>
__launch_bounds__(MAX_WARPS * 32, 1)
__global__ void route_topk_plan_generic_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                               float* __restrict__ weights, int n_expert, int k, int n_tok,
                                               const int32_t* __restrict__ res, const uint8_t* cache_base,
                                               const unsigned long long* slot_off, long long blob,
                                               int32_t* __restrict__ pl, long long capx,
                                               volatile uint32_t* plan_err) {
    static_assert(MAX_WARPS == 4 || MAX_WARPS == 8 || MAX_WARPS == 16, "MAX_WARPS must be 4, 8, or 16");
    constexpr int PLAN_MAX = MAX_WARPS * 16;
    constexpr int PLAN_NW = PLAN_MAX / 32;

    __shared__ int32_t s_ids[PLAN_MAX];
    __shared__ int32_t s_excl[PLAN_MAX];
    __shared__ int32_t s_wsum[PLAN_NW];
    __shared__ int s_bad;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nv = n_expert >> 5;
    if (tid == 0) s_bad = 0;

    if (warp < n_tok) {
        const float* row_logits = logits + (size_t) warp * n_expert;
        int32_t* row_ids = ids + (size_t) warp * k;
        float* row_weights = weights + (size_t) warp * k;
        float values[16];
        for (int i = 0; i < nv; ++i) values[i] = row_logits[lane + i * 32];
        float maximum = -INFINITY;
        for (int i = 0; i < nv; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
        for (int i = 0; i < nv; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / warp_sum(sum);
        for (int i = 0; i < nv; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        for (int rank = 0; rank < k; ++rank) {
            float best = values[0];
            int expert = lane;
            for (int i = 1; i < nv; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if ((expert & 31) == lane) {
                values[expert >> 5] = -INFINITY;
                row_ids[rank] = expert;
                s_ids[warp * k + rank] = expert;
                selected_sum += best;
            }
            if (rank == lane) selected = best;
        }
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < k) row_weights[lane] = selected * inverse_selected_sum;
    }
    __syncthreads();

    const int n = n_tok * k;
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    // W5-D1: 1-warp __match_any_sync Phase 2 for n <= 32.
    if (n <= 32) {
        if (warp != 0) return;
        const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
        const int32_t slot = (lane < n && eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
            if (lane == 0) {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;

        const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
        const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
        const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
        const bool is_first = (lane < n) && (first_j == lane);
        const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
        const int my_cnt = is_first ? __popc(match) : 0;
        const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        const int excl = pref - my_pack;
        const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
        if (is_first) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (lane < n) {
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = lane;
            tok[out_idx] = lane / k;
        }
        if (lane == 31) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
        return;
    }
#endif
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    if (warp < PLAN_NW) {
        const int my_cnt = is_first ? count_same : 0;
        const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (lane == 31) s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < PLAN_NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < PLAN_NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0;
#pragma unroll
        for (int w = 0; w < PLAN_NW; ++w) groups += s_wsum[w];
        groups &= 0xffff;
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}

// W5-D1 / W6-D: Fused 1-CTA (128 threads for n<=4 / n_tok*K<=32; 256 threads for n<=8 / n_tok*K<=64) top-K router +
// conditional float4 doorbell publish + partial-hit plan builder for partial-VRAM gpu_hit_overlap / gpu_hit_plan.
// Collapses route_topk + doorbell_publish_res_value + resident_hits_plan into 1 CTA (0-ULP bit-exact).
template <int NE, int K, int MAX_WARPS = 4>
__launch_bounds__(MAX_WARPS * 32, 1)
__global__ void route_topk_doorbell_hitplan_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const float* __restrict__ x, int n_x, float* x_out, int32_t* ids_out, uint32_t* seq, uint32_t ring,
    const int32_t* __restrict__ res, const uint8_t* cache_base, const unsigned long long* slot_off,
    long long blob, int32_t* __restrict__ hit_pl, long long capx,
    uint32_t* skip = nullptr, uint32_t* gpu_handled = nullptr, int32_t* host_pl = nullptr) {
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    static_assert(NE % 32 == 0 && NE >= 32 && NE <= 512, "experts in whole warps up to 512");
    static_assert(K >= 1 && K <= 16, "top-k in 1..16");
    static_assert(MAX_WARPS == 4 || MAX_WARPS == 8 || MAX_WARPS == 16, "MAX_WARPS must be 4, 8, or 16");
    constexpr int V = NE / 32;
    constexpr int THREADS = MAX_WARPS * 32;
    constexpr int PLAN_MAX = (MAX_WARPS == 4) ? 32 : (MAX_WARPS == 8) ? 80 : 160;
    constexpr int PLAN_WARPS = (PLAN_MAX + 31) / 32;

    __shared__ int32_t s_ids[PLAN_MAX];
    __shared__ int32_t s_hit_eid[PLAN_MAX];
    __shared__ int32_t s_excl[PLAN_MAX];
    __shared__ int32_t s_wsum[PLAN_WARPS];
    __shared__ int s_any_miss;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_any_miss = 0;

    // Phase 1: Exact 0-ULP softmax-before-top-K + normalized top-K weights (identical to route_topk<NE, K>).
    if (warp < n_tok) {
        const float* row_logits = logits + (size_t) warp * NE;
        int32_t* row_ids = ids + (size_t) warp * K;
        float* row_weights = weights + (size_t) warp * K;
        float values[V];
#pragma unroll
        for (int i = 0; i < V; ++i) values[i] = row_logits[lane + i * 32];
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        for (int rank = 0; rank < K; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < V; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if ((expert & 31) == lane) {
                values[expert / 32] = -INFINITY;
                row_ids[rank] = expert;
                s_ids[warp * K + rank] = expert;
                selected_sum += best;
            }
            if (rank == lane) selected = best;
        }
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < K) row_weights[lane] = selected * inverse_selected_sum;
    }
    __syncthreads();

    // Phase 2: Publish ids_out (unless deferred to miss-only fast bypass) and check residency in res[], keeping (eid, slot) in registers for Phase 3.
    const int n = n_tok * K;
    const bool bypass_on = (skip != nullptr && gpu_handled != nullptr);
    int32_t eid = -2 - tid;   // unique negative sentinel so misses and inactive lanes never match hits or each other
    int32_t slot = -1;
    if constexpr (MAX_WARPS == 4) {
        if (warp == 0) {
            int is_miss = 0;
            if (lane < n) {
                const int32_t raw_e = s_ids[lane];
                if (!bypass_on) ids_out[lane] = raw_e;
                if (raw_e >= 0 && raw_e < NE) {
                    slot = res[raw_e];
                    if (slot >= 0) eid = raw_e;
                    else is_miss = 1;
                } else {
                    is_miss = 1;
                }
            }
            const unsigned miss_mask = __ballot_sync(0xffffffffu, is_miss != 0);
            if (lane == 0) s_any_miss = (miss_mask != 0u) ? 1 : 0;
        }
    } else {
        if (warp < PLAN_WARPS) {
            int is_miss = 0;
            if (tid < n) {
                const int32_t raw_e = s_ids[tid];
                if (!bypass_on) ids_out[tid] = raw_e;
                if (raw_e >= 0 && raw_e < NE) {
                    slot = res[raw_e];
                    if (slot >= 0) eid = raw_e;
                    else is_miss = 1;
                } else {
                    is_miss = 1;
                }
            }
            if (tid < PLAN_MAX) s_hit_eid[tid] = eid;
            const unsigned miss_mask = __ballot_sync(0xffffffffu, is_miss != 0);
            if (lane == 0 && miss_mask != 0u) atomicOr(&s_any_miss, 1);
        }
    }
    __syncthreads();

    // Conditional coalesced float4 copy of x -> x_out over PCIe iff any routed expert missed.
    // Wave 4A: when bypass_on && s_any_miss == 0, skip BOTH x_out and ids_out PCIe writes, populate host_pl
    // with 0 PCIe groups and all-hit mask, mark *skip = ring and gpu_handled[ring - 1] = 1 so pcie_cs_,
    // combine, and host pool() all fast-bypass with zero CPU roundtrip stall!
    if (s_any_miss) {
        if ((n_x & 3) == 0 && (((uintptr_t) x | (uintptr_t) x_out) & 15u) == 0) {
            const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
            float4* x_out4 = reinterpret_cast<float4*>(x_out);
            const int n4 = n_x >> 2;
            for (int i = tid; i < n4; i += THREADS) x_out4[i] = x4[i];
        } else {
            for (int i = tid; i < n_x; i += THREADS) x_out[i] = x[i];
        }
        if (bypass_on && tid < n) ids_out[tid] = s_ids[tid];
        if (tid == 0) {
            if (gpu_handled != nullptr) ((volatile uint32_t*) gpu_handled)[ring - 1] = 0u;
            if (skip != nullptr) *skip = 0u;
        }
        __threadfence_system();
    } else if (bypass_on) {
        if (host_pl != nullptr) {
            int32_t* p_dst = host_pl + 4 + (capx + 1);
            if (tid < n) p_dst[tid] = tid;
            if (tid == 0) {
                host_pl[0] = 0;
                host_pl[1] = n;
                host_pl[2] = 0;
            }
        }
        if (tid == 0) {
            *skip = ring;
            ((volatile uint32_t*) gpu_handled)[ring - 1] = 1u;
        }
        __threadfence_system();
    } else if (tid < n) {
        __threadfence_system();
    }
    __syncthreads();

    // Ring host doorbell immediately once payload + gpu_handled are system-fenced so host ring stays monotonic.
    if (tid == 0) {
        *(volatile uint32_t*) seq = ring;
        __threadfence_system();
    }

    int32_t* counts = hit_pl;
    int32_t* start = hit_pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (hit_pl + ptr_off);

    if constexpr (MAX_WARPS == 4) {
        if (warp != 0) return;
        // Phase 3 (n <= 32): Exact 1-warp __match_any_sync resident_hits_plan into hit_pl.
        const bool is_hit = (lane < n && slot >= 0);
        const unsigned hit_mask = __ballot_sync(0xffffffffu, is_hit);
        const unsigned match = __match_any_sync(0xffffffffu, eid) & hit_mask;
        const int first_j = is_hit ? (__ffs(match) - 1) : lane;
        const bool is_first = is_hit && (first_j == lane);
        const int rank_in_group = is_hit ? __popc(match & ((1u << lane) - 1u)) : 0;
        const int my_cnt = is_first ? __popc(match) : 0;
        const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        const int excl = pref - my_pack;
        const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);

        if (is_first) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (is_hit) {
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = lane;
            tok[out_idx] = lane / K;
        }
        const int total_pack = __shfl_sync(0xffffffffu, pref, 31);
        if (lane == 0) {
            const int groups = total_pack & 0xffff;
            const int entries = total_pack >> 16;
            start[groups] = entries;
            counts[0] = groups;
            counts[1] = entries;
            counts[2] = 0;
        }
    } else {
        // Phase 3 (n <= PLAN_MAX): Exact PLAN_WARPS resident_hits_plan into hit_pl (all warps hit the single __syncthreads).
        const bool is_hit = (tid < n && slot >= 0);
        int first_j = tid;
        int rank_in_group = 0;
        int count_same = 0;
        if (is_hit) {
            for (int j = 0; j < n; ++j) {
                if (s_hit_eid[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
        const bool is_first = is_hit && (first_j == tid);
        if (warp < PLAN_WARPS) {
            const int my_cnt = is_first ? count_same : 0;
            const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
            int pref = my_pack;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, pref, d);
                if (lane >= d) pref += up;
            }
            if (tid < PLAN_MAX) s_excl[tid] = pref - my_pack;
            if (lane == 31) s_wsum[warp] = pref;
        }
        __syncthreads();
        if (warp >= PLAN_WARPS) return;

        if (is_first) {
            int w_off = 0;
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w) {
                if (w < warp) w_off += s_wsum[w];
            }
            const int tot = s_excl[tid] + w_off;
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (is_hit) {
            const int fj_warp = first_j >> 5;
            int fj_off = 0;
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w) {
                if (w < fj_warp) fj_off += s_wsum[w];
            }
            const int fj_tot = s_excl[first_j] + fj_off;
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid / K;
        }
        if (tid == 0) {
            int total_pack = 0;
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w) total_pack += s_wsum[w];
            const int groups = total_pack & 0xffff;
            const int entries = total_pack >> 16;
            start[groups] = entries;
            counts[0] = groups;
            counts[1] = entries;
            counts[2] = 0;
        }
    }
#else
    (void) logits; (void) ids; (void) weights; (void) n_tok;
    (void) x; (void) n_x; (void) x_out; (void) ids_out; (void) seq; (void) ring;
    (void) res; (void) cache_base; (void) slot_off; (void) blob; (void) hit_pl; (void) capx;
    (void) skip; (void) gpu_handled; (void) host_pl;
#endif
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    route_multi<<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_supported(int n_expert, int k) {
    return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8) || (n_expert == 128 && k == 8);
}
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    if (n_expert == 256 && k == 8) {
        route_topk<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    } else if (n_expert == 128 && k == 8) {   // Qwen3.8/3.6 30-layer class + Gemma 4 26B-A4B (1,860/3,840 tier work)
        route_topk<128, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    } else {
        throw std::invalid_argument("native_router_topk: a supported (experts, k)");
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

bool native_router_topk_plan_supported(int n_expert, int k) {
    return n_expert >= 32 && n_expert <= 512 && (n_expert % 32) == 0 && k >= 1 && k <= 16;
}

void native_router_topk_plan(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok,
                             const int32_t* res_layer, const uint8_t* cache_base, const unsigned long long* slot_off,
                             long long blob, int32_t* plan, long long capx, void* stream, uint32_t* plan_err) {
    if (!stream || n_tok < 1 || n_tok > 16 || !native_router_topk_plan_supported(n_expert, k) ||
        !res_layer || !cache_base || !plan || capx < (long long) n_tok * k ||
        !valid(logits, (size_t) n_tok * (size_t) n_expert * 4) ||
        !valid(ids, (size_t) n_tok * (size_t) k * 4) ||
        !valid(weights, (size_t) n_tok * (size_t) k * 4))
        throw std::invalid_argument("native_router_topk_plan: invalid arguments or unsupported shape");
    const auto s = static_cast<cudaStream_t>(stream);
    volatile uint32_t* perr = static_cast<volatile uint32_t*>(plan_err);
    if (n_tok <= 4) {
        if (n_expert == 512 && k == 10) {
            route_topk_plan_kernel<512, 10, 4><<<1, 128, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else if (n_expert == 256 && k == 8) {
            route_topk_plan_kernel<256, 8, 4><<<1, 128, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else if (n_expert == 128 && k == 8) {
            route_topk_plan_kernel<128, 8, 4><<<1, 128, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else {
            route_topk_plan_generic_kernel<4><<<1, 128, 0, s>>>(
                logits, ids, weights, n_expert, k, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        }
    } else if (n_tok <= 8) {
        if (n_expert == 512 && k == 10) {
            route_topk_plan_kernel<512, 10, 8><<<1, 256, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else if (n_expert == 256 && k == 8) {
            route_topk_plan_kernel<256, 8, 8><<<1, 256, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else if (n_expert == 128 && k == 8) {
            route_topk_plan_kernel<128, 8, 8><<<1, 256, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else {
            route_topk_plan_generic_kernel<8><<<1, 256, 0, s>>>(
                logits, ids, weights, n_expert, k, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        }
    } else {
        if (n_expert == 512 && k == 10) {
            route_topk_plan_kernel<512, 10, 16><<<1, 512, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else if (n_expert == 256 && k == 8) {
            route_topk_plan_kernel<256, 8, 16><<<1, 512, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else if (n_expert == 128 && k == 8) {
            route_topk_plan_kernel<128, 8, 16><<<1, 512, 0, s>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        } else {
            route_topk_plan_generic_kernel<16><<<1, 512, 0, s>>>(
                logits, ids, weights, n_expert, k, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, perr);
        }
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

bool native_router_topk_doorbell_hitplan_supported(int n_expert, int k, int n_tok) {
#if defined(__HIPCC__)
    (void) n_expert; (void) k; (void) n_tok;
    return false;
#else
    if (n_tok < 1 || n_tok > 16 || n_tok * k > 160) return false;
    if (!((n_expert == 256 && k == 8) || (n_expert == 128 && k == 8) || (n_expert == 512 && k == 10))) return false;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = (ok && slender::cc_major_of(maj) >= 7) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

void native_router_topk_doorbell_hitplan(const float* logits, int32_t* ids, float* weights,
                                         int n_expert, int k, int n_tok,
                                         const float* x, int64_t n_x, float* x_out, int32_t* ids_out,
                                         uint32_t* d_seq, uint32_t ring,
                                         const int32_t* res_layer, const uint8_t* cache_base,
                                         const unsigned long long* slot_off, long long blob,
                                         int32_t* hit_pl, long long capx, void* stream,
                                         uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl) {
    if (!stream || !native_router_topk_doorbell_hitplan_supported(n_expert, k, n_tok) ||
        !x || n_x < 0 || n_x > INT32_MAX || !x_out || !ids_out || !d_seq ||
        !res_layer || !cache_base || !hit_pl || capx < (long long) n_tok * k ||
        !valid(logits, (size_t) n_tok * (size_t) n_expert * 4) ||
        !valid(ids, (size_t) n_tok * (size_t) k * 4) ||
        !valid(weights, (size_t) n_tok * (size_t) k * 4))
        throw std::invalid_argument("native_router_topk_doorbell_hitplan: invalid arguments or unsupported shape");
    const auto s = static_cast<cudaStream_t>(stream);
    if (n_tok <= 4 && n_tok * k <= 32) {
        if (n_expert == 256 && k == 8) {
            route_topk_doorbell_hitplan_kernel<256, 8, 4><<<1, 128, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else if (n_expert == 128 && k == 8) {
            route_topk_doorbell_hitplan_kernel<128, 8, 4><<<1, 128, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else if (n_expert == 512 && k == 10) {
            route_topk_doorbell_hitplan_kernel<512, 10, 4><<<1, 128, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else {
            throw std::invalid_argument("native_router_topk_doorbell_hitplan: unsupported (n_expert, k)");
        }
    } else if (n_tok <= 8 && n_tok * k <= 80) {
        if (n_expert == 256 && k == 8) {
            route_topk_doorbell_hitplan_kernel<256, 8, 8><<<1, 256, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else if (n_expert == 128 && k == 8) {
            route_topk_doorbell_hitplan_kernel<128, 8, 8><<<1, 256, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else if (n_expert == 512 && k == 10) {
            route_topk_doorbell_hitplan_kernel<512, 10, 8><<<1, 256, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else {
            throw std::invalid_argument("native_router_topk_doorbell_hitplan: unsupported (n_expert, k)");
        }
    } else {
        if (n_expert == 256 && k == 8) {
            route_topk_doorbell_hitplan_kernel<256, 8, 16><<<1, 512, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else if (n_expert == 128 && k == 8) {
            route_topk_doorbell_hitplan_kernel<128, 8, 16><<<1, 512, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else if (n_expert == 512 && k == 10) {
            route_topk_doorbell_hitplan_kernel<512, 10, 16><<<1, 512, 0, s>>>(
                logits, ids, weights, n_tok, x, (int) n_x, x_out, ids_out, d_seq, ring,
                res_layer, cache_base, slot_off, blob, hit_pl, capx, skip, gpu_handled, host_pl);
        } else {
            throw std::invalid_argument("native_router_topk_doorbell_hitplan: unsupported (n_expert, k)");
        }
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_router_topk_doorbell_hitplan(const float* logits, int32_t* ids, float* weights,
                                         int n_expert, int k, int n_tok,
                                         const float* x, int64_t n_x, float* x_out, int32_t* ids_out,
                                         uint32_t* d_seq, uint32_t ring,
                                         const int32_t* res_layer, const uint8_t* cache_base,
                                         const unsigned long long* slot_off, long long blob,
                                         int32_t* hit_pl, long long capx, void* stream) {
    native_router_topk_doorbell_hitplan(logits, ids, weights, n_expert, k, n_tok,
                                        x, n_x, x_out, ids_out, d_seq, ring,
                                        res_layer, cache_base, slot_off, blob, hit_pl, capx, stream,
                                        nullptr, nullptr, nullptr);
}

// SLENDER_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats, int drop, float wmax) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int lane = (int) threadIdx.x;
    const float* l = logits + (size_t) t * 512;
    int32_t* id = ids + (size_t) t * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += res[my[r]] < 0;
    if (drop) {   // SUB-KLD: zero the weight of a non-allowed tail entry instead of swapping it
                  // (drop 1: no renormalisation; drop 2: the kept weights are rescaled to the old sum = softmax of the kept logits)
        if (lane == 0) {
            float* w = weights + (size_t) t * 10;
            float old_sum = 0.0f, kept = 0.0f;
            for (int r = 0; r < 10; ++r) old_sum += w[r];
            for (int r = 0; r < 10; ++r)   // ROUTE70: ranks lo..hi, or (wmax > 0) any rank whose weight is below wmax
                if (((r >= lo && r <= hi) || (wmax > 0.0f && w[r] < wmax)) && res[my[r]] < 0) { w[r] = 0.0f; ++tail; ++swaps; }
            if (drop == 2 && swaps) {
                for (int r = 0; r < 10; ++r) kept += w[r];
                if (kept > 0.0f) { const float s = old_sum / kept; for (int r = 0; r < 10; ++r) w[r] *= s; }
            }
            if (stats) {
                atomicAdd(stats + 0, (unsigned long long) tail);
                atomicAdd(stats + 1, (unsigned long long) swaps);
                atomicAdd(stats + 2, (unsigned long long) before);
                atomicAdd(stats + 3, (unsigned long long) (before - swaps));
            }
        }
        return;
    }
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (res[e] >= 0) continue;                      // already resident: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            if (l[f] > bv) { bv = l[f]; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0 && bi >= 0 && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = __shfl_sync(0xffffffffu, my[r], 0);     // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) after += res[my[r]] < 0;
    const int sw = __shfl_sync(0xffffffffu, swaps, 0);
    if (sw) {
        float m = -INFINITY;
        for (int r = 0; r < 10; ++r) m = fmaxf(m, l[my[r]]);
        float ex[10], sum = 0.0f;
        for (int r = 0; r < 10; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < 10; ++r) weights[(size_t) t * 10 + r] = ex[r] / sum;
    }
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) sw);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream, int drop, float wmax) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats, drop, wmax);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}

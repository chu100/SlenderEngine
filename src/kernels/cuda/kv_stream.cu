// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/platform/slender_env.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvNvfp4) {
        const int bytes = rows * (int) kv_nvfp4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_nvfp4; r.dst[0] = (uint8_t*) slots.k_nvfp4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_nvfp4; r.dst[1] = (uint8_t*) slots.v_nvfp4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ void resolve_probe_block(const KvStreamMap& m, int b, int epoch, int n, int& lookups,
                                                    int* s_nmiss) {
    ++lookups;
    const int sl = m.page_table[b];
    if (sl >= 0) {
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
    } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
        const int idx = atomicAdd(s_nmiss, 1);
        if (idx < n) {
            m.miss_block[idx] = b;
        } else {
            atomicExch(&m.page_table[b], -1);
            m.ctl[3] = 1;
        }
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap, int page_size,
                                                     bool mtp_share) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    const int n = (int) m.n_slots;
    int lookups = 0;
    if (mtp_share && n_q > 1) {
        // Under qsa_share_selection_tail, rows 1..n_q-1 copy from row 0 and append at most n_q-1 new causal
        // positions at the tail. Pass 1 scans row 0; Pass 2 scans only the tail [max(0, w_last - n_q), w_last)
        // of row n_q-1, covering the exact union of referenced blocks across rows 0..n_q-1 in both short- and
        // long-context regimes.
        const int w0 = steps[kStepWidth];
        for (int i = threadIdx.x; i < w0; i += RT) {
            const int b = ids[i] / page_size;
            if (i > 0 && ids[i - 1] / page_size == b) continue;
            resolve_probe_block(m, b, epoch, n, lookups, &s_nmiss);
        }
        const int q_last = n_q - 1;
        const int w_last = steps[q_last * kStepCount + kStepWidth];
        const int start = w_last > n_q ? (w_last - n_q) : 0;
        const int32_t* ql = ids + (long long) q_last * cap;
        for (int i = start + threadIdx.x; i < w_last; i += RT) {
            const int b = ql[i] / page_size;
            if (i > start && ql[i - 1] / page_size == b) continue;
            resolve_probe_block(m, b, epoch, n, lookups, &s_nmiss);
        }
    } else {
        for (int q = 0; q < n_q; ++q) {
            const int width = steps[q * kStepCount + kStepWidth];
            const int32_t* qi = ids + (long long) q * cap;
            for (int i = threadIdx.x; i < width; i += RT) {
                const int b = qi[i] / page_size;
                if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
                resolve_probe_block(m, b, epoch, n, lookups, &s_nmiss);
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    if (threadIdx.x == 0 && s_nmiss > n) {
        s_nmiss = n;
        m.ctl[3] = 1;
    }
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

static bool kv_stream_fast_on() {
    static const bool on = [] {
        const char* v = slender::env_get("KV_STREAM_FAST");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

static int kv_page_shift(int page_size) {
    if (page_size <= 0 || (page_size & (page_size - 1)) != 0) return -1;
    int sh = 0;
    while ((page_size >> sh) > 1) ++sh;
    return sh;
}

__device__ __forceinline__ int kv_block_of(int cell_id, int page_size, int page_shift) {
    return page_shift >= 0 ? (cell_id >> page_shift) : (cell_id / page_size);
}

__device__ __forceinline__ void resolve_probe_block_fast(const KvStreamMap& m, int b, int epoch, int n, int& lookups,
                                                         int* s_nmiss) {
    ++lookups;
    const int sl = m.page_table[b];
    if (sl >= 0) {
        if (m.slot_stamp[sl] != epoch) {
            m.slot_ref[sl] = 1;
            m.slot_stamp[sl] = epoch;
        }
    } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
        const int idx = atomicAdd(s_nmiss, 1);
        if (idx < n) {
            m.miss_block[idx] = b;
        } else {
            atomicExch(&m.page_table[b], -1);
            m.ctl[3] = 1;
        }
    }
}

// 0-ULP bit-exact fast resolve body (SLENDER_KV_STREAM_FAST=1 default; 0 reverts to legacy resolve_kernel):
//   - Power-of-2 bit-shift instead of 32-bit division for `cell_id / page_size`.
//   - Epoch-duplicate hit write elision (skips redundant global L2 writes on multi-query hits).
//   - Warp-level reduction for lookup counter (32x fewer shared atomics).
//   - Fast zero-miss exit skipping Phase 2 CLOCK sweep and Phase 3 table re-pointing completely.
//   - Branch-select wrap-around `(hand + tid) - n` instead of 64-bit integer modulo `% n`.
__device__ void resolve_fast_body(KvStreamMap m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                  int n_q, int cap, int page_size, int page_shift, bool mtp_share) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    const int n = (int) m.n_slots;
    int lookups = 0;
    if (mtp_share && n_q > 1) {
        const int w0 = steps[kStepWidth];
        for (int i = threadIdx.x; i < w0; i += RT) {
            const int b = kv_block_of(ids[i], page_size, page_shift);
            if (i > 0 && kv_block_of(ids[i - 1], page_size, page_shift) == b) continue;
            resolve_probe_block_fast(m, b, epoch, n, lookups, &s_nmiss);
        }
        const int q_last = n_q - 1;
        const int w_last = steps[q_last * kStepCount + kStepWidth];
        const int start = w_last > n_q ? (w_last - n_q) : 0;
        const int32_t* ql = ids + (long long) q_last * cap;
        for (int i = start + threadIdx.x; i < w_last; i += RT) {
            const int b = kv_block_of(ql[i], page_size, page_shift);
            if (i > start && kv_block_of(ql[i - 1], page_size, page_shift) == b) continue;
            resolve_probe_block_fast(m, b, epoch, n, lookups, &s_nmiss);
        }
    } else {
        for (int q = 0; q < n_q; ++q) {
            const int width = steps[q * kStepCount + kStepWidth];
            const int32_t* qi = ids + (long long) q * cap;
            for (int i = threadIdx.x; i < width; i += RT) {
                const int b = kv_block_of(qi[i], page_size, page_shift);
                if (i > 0 && kv_block_of(qi[i - 1], page_size, page_shift) == b) continue;
                resolve_probe_block_fast(m, b, epoch, n, lookups, &s_nmiss);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lookups += __shfl_down_sync(0xffffffffu, lookups, o);
    if ((threadIdx.x & 31) == 0 && lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    if (s_nmiss == 0) {
        if (threadIdx.x == 0) {
            m.ctl[0] = epoch;
            m.ctl[2] = 0;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[1] += (unsigned long long) s_lookups;
            c[2] += 1ull;
        }
        return;
    }
    if (threadIdx.x == 0 && s_nmiss > n) {
        s_nmiss = n;
        m.ctl[3] = 1;
    }
    __syncthreads();
    const int need = s_nmiss;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        int j = hand + threadIdx.x;
        if (j >= n) j -= n;
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand += cut;
        if (hand >= n) hand -= n;
        __syncthreads();
    }
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

__global__ void __launch_bounds__(RT) resolve_fast_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int n_q, int cap,
                                                          int page_size, int page_shift, bool mtp_share) {
    resolve_fast_body(m, ids, steps, n_q, cap, page_size, page_shift, mtp_share);
    __syncthreads();
    pdl_trigger();
}

// Flattened 256-thread 2x-pipelined PCIe host->VRAM block copy across all runs (K/V/scales simultaneously).
// Constant run indices (0..3) keep `Runs` purely in registers (0 bytes stack frame / local memory).
__device__ __forceinline__ void copy_block_runs_fast(const Runs& r, long long b, long long sl) {
    const int o1 = r.len[0] >> 4;
    const int o2 = o1 + (r.n > 1 ? (r.len[1] >> 4) : 0);
    const int o3 = o2 + (r.n > 2 ? (r.len[2] >> 4) : 0);
    const int total = o3 + (r.n > 3 ? (r.len[3] >> 4) : 0);
    auto resolve_ptr = [&](int idx, const uint4*& sp, uint4*& dp) {
        if (idx < o1) {
            sp = reinterpret_cast<const uint4*>(r.src[0] + b * r.len[0]) + idx;
            dp = reinterpret_cast<uint4*>(r.dst[0] + sl * r.len[0]) + idx;
        } else if (idx < o2) {
            const int loc = idx - o1;
            sp = reinterpret_cast<const uint4*>(r.src[1] + b * r.len[1]) + loc;
            dp = reinterpret_cast<uint4*>(r.dst[1] + sl * r.len[1]) + loc;
        } else if (idx < o3) {
            const int loc = idx - o2;
            sp = reinterpret_cast<const uint4*>(r.src[2] + b * r.len[2]) + loc;
            dp = reinterpret_cast<uint4*>(r.dst[2] + sl * r.len[2]) + loc;
        } else {
            const int loc = idx - o3;
            sp = reinterpret_cast<const uint4*>(r.src[3] + b * r.len[3]) + loc;
            dp = reinterpret_cast<uint4*>(r.dst[3] + sl * r.len[3]) + loc;
        }
    };
    const int step = (int) blockDim.x;
    for (int i = (int) threadIdx.x; i < total; i += 2 * step) {
        const uint4* sp0 = nullptr;
        uint4* dp0 = nullptr;
        resolve_ptr(i, sp0, dp0);
        const uint4 v0 = *sp0;
        const int i1 = i + step;
        if (i1 < total) {
            const uint4* sp1 = nullptr;
            uint4* dp1 = nullptr;
            resolve_ptr(i1, sp1, dp1);
            const uint4 v1 = *sp1;
            *dp0 = v0;
            *dp1 = v1;
        } else {
            *dp0 = v0;
        }
    }
}

__device__ __forceinline__ void copy_one_run_legacy(const uint8_t* src_base, uint8_t* dst_base, int len,
                                                    long long b, long long sl) {
    const uint4* src = reinterpret_cast<const uint4*>(src_base + b * len);
    uint4* dst = reinterpret_cast<uint4*>(dst_base + sl * len);
    const int n4 = len >> 4;
    for (int i = (int) threadIdx.x; i < n4; i += (int) blockDim.x) dst[i] = src[i];
}

__device__ __forceinline__ void copy_block_runs_legacy(const Runs& r, long long b, long long sl) {
    if (r.n > 0) copy_one_run_legacy(r.src[0], r.dst[0], r.len[0], b, sl);
    if (r.n > 1) copy_one_run_legacy(r.src[1], r.dst[1], r.len[1], b, sl);
    if (r.n > 2) copy_one_run_legacy(r.src[2], r.dst[2], r.len[2], b, sl);
    if (r.n > 3) copy_one_run_legacy(r.src[3], r.dst[3], r.len[3], b, sl);
}

__global__ void __launch_bounds__(256) copy_fast_kernel(KvStreamMap m, Runs r) {
    pdl_wait();
    const int need = m.ctl[2];
    if (need <= 0) return;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        copy_block_runs_fast(r, b, sl);
    }
}

// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    uint8_t mtp_share[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

__global__ void __launch_bounds__(RT) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size,
                                                            int page_shift) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_fast_body(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size,
                      page_shift, mg.mtp_share[g] != 0);
    __syncthreads();
    pdl_trigger();
}

__global__ void __launch_bounds__(256) copy_groups_fast_kernel(KvCopyGroups cg) {
    pdl_wait();
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        copy_block_runs_fast(r, b, sl);
    }
}

__global__ void copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        copy_block_runs_legacy(r, b, sl);
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    if (need <= 0) return;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        copy_block_runs_legacy(r, b, sl);
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvNvfp4) return rows * kv_nvfp4_bytes_per_head((int) s.head_dim) * 2;
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream, bool mtp_share) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    if (kv_stream_fast_on()) {
        const int pshift = kv_page_shift((int) s.page_size);
        resolve_fast_kernel<<<1, RT, 0, cs>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size, pshift,
                                              mtp_share);
        check("resolve fast");
        launch_pdl(copy_fast_kernel, dim3(96), dim3(256), 0, cs, m, runs_of(slots, host, fmt, s));
        check("copy fast");
        return;
    }
    resolve_kernel<<<1, RT, 0, cs>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size, mtp_share);
    check("resolve");
    copy_kernel<<<96, 128, 0, cs>>>(m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    kv_stream_resolve(m, slots, host, fmt, ids, steps, n_q, cap, s, stream, false);
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    KvResolveMapGroups mg{};
    KvCopyGroups cg{};
    mg.ng = cg.ng = g.ng;
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        mg.map[i] = g.map[i];
        mg.first[i] = g.first[i];
        mg.ntok[i] = g.ntok[i];
        mg.mtp_share[i] = g.mtp_share[i] ? 1 : 0;
        cg.ctl[i] = g.map[i].ctl;
        cg.miss_block[i] = g.map[i].miss_block;
        cg.miss_slot[i] = g.map[i].miss_slot;
        cg.runs[i] = runs_of(g.slots[i], g.host[i], g.fmt[i], s);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const int pshift = kv_page_shift((int) s.page_size);
    resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size, pshift);
    check("resolve groups");
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
    if (kv_stream_fast_on()) {
        launch_pdl(copy_groups_fast_kernel, dim3(copy_x, (unsigned) g.ng), dim3(256), 0, cs, cg);
    } else {
        copy_groups_kernel<<<dim3(copy_x, (unsigned) g.ng), 128, 0, cs>>>(cg);
    }
    check("copy groups");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    // Chunk copies along 16K-cell LazyHostKv registration slice boundaries so no single cudaMemcpyAsync spans
    // multiple cudaHostRegister allocations (required on Windows WDDM UVA).
    const int64_t slice_blocks = (std::max)(int64_t{1}, int64_t{16384} / (std::max)(s.page_size, int64_t{1}));
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots;
        const int64_t run_ring = (std::min)(b1 - b, n_slots - sl);   // up to the ring's end
        const int64_t run = (std::min)(run_ring, slice_blocks - (b % slice_blocks));
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    const int64_t slice_blocks = (std::max)(int64_t{1}, int64_t{16384} / (std::max)(s.page_size, int64_t{1}));
    for (int64_t b = 0; b < n_blocks;) {
        const int64_t run = (std::min)(n_blocks - b, slice_blocks - (b % slice_blocks));
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + b * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("stage");
        b += run;
    }
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    const int64_t slice_blocks = (std::max)(int64_t{1}, int64_t{16384} / (std::max)(s.page_size, int64_t{1}));
    for (int64_t b = b0; b < b1;) {
        const int64_t run = (std::min)(b1 - b, slice_blocks - (b % slice_blocks));
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync((void*) (r.src[a] + b * r.len[a]), r.dst[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("unstage");
        b += run;
    }
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

}  // namespace strata::kernels

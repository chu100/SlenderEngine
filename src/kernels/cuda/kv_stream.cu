// src/kernels/cuda/kv_stream.cu - see include/slender/kernels/kv_stream.hpp.
#include "slender/kernels/kv_stream.hpp"
#include "slender/kernels/kv_nvfp4.hpp"
#include "slender/kernels/kv_q4.hpp"
#include "slender/kernels/kv_q8.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/platform/slender_env.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace slender::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;             // the resolve & write-head claim block
constexpr int kCtlWhBlock     = 10;  // last write-head logical block
constexpr int kCtlWhSlot      = 11;  // last write-head physical slot
constexpr int kCtlMaxBlock    = 12;  // current sequence frontier block for recency pinning
constexpr int kCtlWhFlushLo   = 13;  // 64-bit bitmask of window tokens needing full-duplex D2H cell flush
constexpr int kCtlWhFlushHi   = 14;
constexpr int kKvSinkBlocks   = 16;  // first 64 tokens (16 x 4-cell blocks) protected from CLOCK eviction
constexpr int kKvTailBlocks   = 64;  // rolling 256-token recency tail (64 x 4-cell blocks) protected from CLOCK eviction

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

// Per-cell-per-head byte runs for coalesced VRAM -> pinned host RAM write-head flush.
struct CellRuns {
    const uint8_t* vram[4];
    uint8_t* host[4];
    int row_bytes[4];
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

CellRuns cell_runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    CellRuns r{};
    if (fmt == kKvHybrid) {
        const int codes = (int) s.head_dim;
        const int scales = (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.vram[0] = (const uint8_t*) slots.k_q;     r.host[0] = (uint8_t*) host.k_q;     r.row_bytes[0] = codes;
        r.vram[1] = (const uint8_t*) slots.k_scale; r.host[1] = (uint8_t*) host.k_scale; r.row_bytes[1] = scales;
        r.vram[2] = (const uint8_t*) slots.v_q4;    r.host[2] = (uint8_t*) host.v_q4;    r.row_bytes[2] = v;
        r.n = 3;
    } else if (fmt == kKvNvfp4) {
        const int bytes = (int) kv_nvfp4_bytes_per_head((int) s.head_dim);
        r.vram[0] = (const uint8_t*) slots.k_nvfp4; r.host[0] = (uint8_t*) host.k_nvfp4; r.row_bytes[0] = bytes;
        r.vram[1] = (const uint8_t*) slots.v_nvfp4; r.host[1] = (uint8_t*) host.v_nvfp4; r.row_bytes[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvQ4) {
        const int bytes = (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.vram[0] = (const uint8_t*) slots.k_q4; r.host[0] = (uint8_t*) host.k_q4; r.row_bytes[0] = bytes;
        r.vram[1] = (const uint8_t*) slots.v_q4; r.host[1] = (uint8_t*) host.v_q4; r.row_bytes[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = (int) s.head_dim;
        const int scales = (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.vram[0] = (const uint8_t*) slots.k_q;     r.host[0] = (uint8_t*) host.k_q;     r.row_bytes[0] = codes;
        r.vram[1] = (const uint8_t*) slots.v_q;     r.host[1] = (uint8_t*) host.v_q;     r.row_bytes[1] = codes;
        r.vram[2] = (const uint8_t*) slots.k_scale; r.host[2] = (uint8_t*) host.k_scale; r.row_bytes[2] = scales;
        r.vram[3] = (const uint8_t*) slots.v_scale; r.host[3] = (uint8_t*) host.v_scale; r.row_bytes[3] = scales;
        r.n = 4;
    } else {
        const int bytes = (int) s.head_dim * 2;
        r.vram[0] = (const uint8_t*) slots.k_pool; r.host[0] = (uint8_t*) host.k_pool; r.row_bytes[0] = bytes;
        r.vram[1] = (const uint8_t*) slots.v_pool; r.host[1] = (uint8_t*) host.v_pool; r.row_bytes[1] = bytes;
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

__device__ __forceinline__ int kv_offset_of(int cell_id, int page_size, int page_shift) {
    return page_shift >= 0 ? (cell_id & (page_size - 1)) : (cell_id % page_size);
}

__device__ __forceinline__ bool kv_block_pinned(int blk, int max_blk) {
    if (blk < 0) return false;
    if (blk < kKvSinkBlocks) return true;
    return (max_blk >= 0) && (blk + kKvTailBlocks > max_blk);
}

// Fallback physical slot translation matching qsa_translate_slots_kernel bit-for-bit (used for n_q > 1 or legacy).
__device__ __forceinline__ void translate_slots_block(const int32_t* __restrict__ page_table,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ steps,
                                                      int n_q, int cap, int n_kv_heads, int page_size,
                                                      int page_shift, int32_t* __restrict__ phys_slots) {
    const int stride_slots = n_kv_heads * page_size;
    for (int q = 0; q < n_q; ++q) {
        const int width = __ldg(steps + q * kStepCount + kStepWidth);
        const int32_t* qi = ids + (long long) q * cap;
        int32_t* po = phys_slots + (long long) q * cap;
        for (int i = (int) threadIdx.x; i < width; i += RT) {
            const int cell = __ldg(qi + i);
            const int pg_idx = kv_block_of(cell, page_size, page_shift);
            const int pg_off = kv_offset_of(cell, page_size, page_shift);
            const int32_t page = page_table[pg_idx];
            po[i] = (page >= 0) ? (int32_t) ((long long) page * stride_slots + pg_off) : -1;
        }
    }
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
                                                     const int32_t* __restrict__ steps, int n_q, int cap,
                                                     int n_kv_heads, int page_size, int page_shift,
                                                     bool mtp_share, int32_t* __restrict__ phys_slots) {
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
                if (i > 0 && qi[i - 1] / page_size == b) continue;
                resolve_probe_block(m, b, epoch, n, lookups, &s_nmiss);
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    if (threadIdx.x == 0 && s_nmiss > n) {
        s_nmiss = n;
        m.ctl[3] = 1;
    }
    __syncthreads();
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
        hand = (int) (((long long) hand + cut) % n);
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
    if (phys_slots != nullptr) {
        __syncthreads();
        translate_slots_block(m.page_table, ids, steps, n_q, cap, n_kv_heads, page_size, page_shift, phys_slots);
    }
}

__device__ __forceinline__ int resolve_probe_block_fast(const KvStreamMap& m, int b, int epoch, int n, int& lookups,
                                                        int* s_nmiss) {
    ++lookups;
    const int sl = m.page_table[b];
    if (sl >= 0) {
        if (m.slot_stamp[sl] != epoch) {
            m.slot_ref[sl] = 1;
            m.slot_stamp[sl] = epoch;
        }
        return sl;
    }
    if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
        const int idx = atomicAdd(s_nmiss, 1);
        if (idx < n) {
            m.miss_block[idx] = b;
        } else {
            atomicExch(&m.page_table[b], -1);
            m.ctl[3] = 1;
        }
    }
    return -1;
}

// L03 v3 1-pass resolve + warp-broadcast phys_slots translation + zero-launch write-head pre-claim +
// sink(16)/recency(64) CLOCK pinning + full-duplex D2H cell flush mask.
//
// For the T=1 (`n_q == 1`) hot path:
//   - Pass 1 reads each `ids[i]` ONCE, deduplicates blocks via `__shfl_up_sync`, probes `page_table` ONLY on block
//     leaders, broadcasts `sl` to sibling cells via `__ballot_sync` + `__shfl_sync` (4x fewer `page_table` loads!),
//     and writes `phys_slots[i]` directly in Pass 1 while keeping up to 3 (b, off, sl) entries in registers!
//   - On 0 misses (when not crossing a block boundary for pre-claim): ZERO extra `__syncthreads()`, ZERO second pass!
//   - On misses: Phase 3 updates `page_table`, and ONLY the missed entries (`sl < 0`) do a 1-load fixup into `phys_slots`!
__device__ void resolve_fast_body(KvStreamMap m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                  int n_q, int cap, int n_kv_heads, int page_size, int page_shift, bool mtp_share,
                                  int32_t* __restrict__ phys_slots, bool wh_preclaim, bool wh_flush) {
    __shared__ int s_nmiss, s_real_miss, s_lookups, s_cut, s_max_blk;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    const int n = (int) m.n_slots;
    const int lane = (int) (threadIdx.x & 31u);
    const int stride_slots = n_kv_heads * page_size;
    int lookups = 0;

    // Register cache for T=1 (n_q == 1, width <= 3 * RT = 3072) so hits NEVER re-read `ids`/`page_table`!
    int r_b0 = -1, r_off0 = 0, r_sl0 = 0;
    int r_b1 = -1, r_off1 = 0, r_sl1 = 0;
    int r_b2 = -1, r_off2 = 0, r_sl2 = 0;
    bool t1_cached = false;

    if (n_q == 1) {
        const int width = __ldg(steps + kStepWidth);
        const bool can_cache = (phys_slots != nullptr) && (width <= 3 * RT);
        t1_cached = can_cache;
        const unsigned lane_mask_le = (lane == 31) ? 0xffffffffu : ((2u << lane) - 1u);
        for (int pass = 0, base = 0; base < width; ++pass, base += RT) {
            const int i = base + (int) threadIdx.x;
            const bool active = i < width;
            const int cell = active ? __ldg(ids + i) : -1;
            const int b = active ? kv_block_of(cell, page_size, page_shift) : -1;
            const int off = active ? kv_offset_of(cell, page_size, page_shift) : 0;
            const int prev_b_warp = __shfl_up_sync(0xffffffffu, b, 1);
            const int prev_b = (lane == 0)
                                   ? ((i > 0 && active) ? kv_block_of(__ldg(ids + i - 1), page_size, page_shift) : -1)
                                   : prev_b_warp;
            const bool is_new_blk = active && (i == 0 || prev_b != b);
            int sl = -1;
            if (is_new_blk) {
                sl = resolve_probe_block_fast(m, b, epoch, n, lookups, &s_nmiss);
            } else if (active && lane == 0 && phys_slots != nullptr) {
                sl = m.page_table[b];
            }
            if (phys_slots != nullptr) {
                const bool is_leader = is_new_blk || (active && lane == 0);
                const unsigned lead_mask = __ballot_sync(0xffffffffu, is_leader);
                const unsigned mask_le = lead_mask & lane_mask_le;
                const int src_lane = mask_le ? (31 - __clz(mask_le)) : 0;
                sl = __shfl_sync(0xffffffffu, sl, src_lane);
                if (active) {
                    phys_slots[i] = (sl >= 0) ? (int32_t) ((long long) sl * stride_slots + off) : -1;
                    if (can_cache) {
                        if (pass == 0) { r_b0 = b; r_off0 = off; r_sl0 = sl; }
                        else if (pass == 1) { r_b1 = b; r_off1 = off; r_sl1 = sl; }
                        else { r_b2 = b; r_off2 = off; r_sl2 = sl; }
                    }
                }
            }
        }
    } else if (mtp_share && n_q > 1) {
        const int w0 = __ldg(steps + kStepWidth);
        for (int i = threadIdx.x; i < w0; i += RT) {
            const int b = kv_block_of(__ldg(ids + i), page_size, page_shift);
            if (i > 0 && kv_block_of(__ldg(ids + i - 1), page_size, page_shift) == b) continue;
            (void) resolve_probe_block_fast(m, b, epoch, n, lookups, &s_nmiss);
        }
        const int q_last = n_q - 1;
        const int w_last = __ldg(steps + q_last * kStepCount + kStepWidth);
        const int start = w_last > n_q ? (w_last - n_q) : 0;
        const int32_t* ql = ids + (long long) q_last * cap;
        for (int i = start + threadIdx.x; i < w_last; i += RT) {
            const int b = kv_block_of(__ldg(ql + i), page_size, page_shift);
            if (i > start && kv_block_of(__ldg(ql + i - 1), page_size, page_shift) == b) continue;
            (void) resolve_probe_block_fast(m, b, epoch, n, lookups, &s_nmiss);
        }
    } else {
        for (int q = 0; q < n_q; ++q) {
            const int width = __ldg(steps + q * kStepCount + kStepWidth);
            const int32_t* qi = ids + (long long) q * cap;
            for (int i = threadIdx.x; i < width; i += RT) {
                const int b = kv_block_of(__ldg(qi + i), page_size, page_shift);
                if (i > 0 && kv_block_of(__ldg(qi + i - 1), page_size, page_shift) == b) continue;
                (void) resolve_probe_block_fast(m, b, epoch, n, lookups, &s_nmiss);
            }
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lookups += __shfl_down_sync(0xffffffffu, lookups, o);
    if (lane == 0 && lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();

    // Ultra-fast zero-miss exit (no extra __syncthreads()! `phys_slots` already written in Pass 1 for T=1!):
    // Triggered when s_nmiss == 0 AND no upcoming block boundary needs write-head pre-claim.
    const int last_pos = __ldg(steps + (n_q - 1) * kStepCount + kStepPos);
    const bool may_preclaim = wh_preclaim && (n_q > 1 || kv_offset_of(last_pos + 1, page_size, page_shift) == 0);
    if (s_nmiss == 0 && !may_preclaim) {
        if (threadIdx.x == 0) {
            m.ctl[0] = epoch;
            m.ctl[2] = 0;
            m.ctl[kCtlMaxBlock] = kv_block_of(last_pos, page_size, page_shift);
            if (wh_flush) {
                const uint64_t fmask = (n_q >= 64) ? ~0ull : ((1ull << n_q) - 1ull);
                m.ctl[kCtlWhFlushLo] = (int32_t) (fmask & 0xffffffffu);
                m.ctl[kCtlWhFlushHi] = (int32_t) (fmask >> 32);
            }
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[1] += (unsigned long long) s_lookups;
            c[2] += 1ull;
        }
        if (phys_slots != nullptr && !t1_cached) {
            translate_slots_block(m.page_table, ids, steps, n_q, cap, n_kv_heads, page_size, page_shift, phys_slots);
        }
        return;
    }

    // Either real misses occurred, OR we crossed a block boundary and may pre-claim next block(s).
    if (threadIdx.x == 0) {
        int max_b = m.ctl[kCtlMaxBlock];
        const int w_last = __ldg(steps + (n_q - 1) * kStepCount + kStepWidth);
        if (w_last > 0) {
            const int last_cell = __ldg(ids + (long long) (n_q - 1) * cap + (w_last - 1));
            max_b = kv_block_of(last_cell, page_size, page_shift);
        }
        if (wh_flush) {
            uint64_t fmask = 0;
            const int nt = n_q < kKvWriteHeadMaxTok ? n_q : kKvWriteHeadMaxTok;
            for (int t = 0; t < nt; ++t) {
                const int pt = __ldg(steps + (long long) t * kStepCount + kStepPos);
                const int bt = kv_block_of(pt, page_size, page_shift);
                // Resident before resolve (`>= 0`) means kv_append wrote VRAM-only -> needs D2H flush.
                // Cold miss (`-2`) means kv_append already fell back to host UVA -> skip D2H flush.
                if (m.page_table[bt] >= 0) fmask |= (1ull << t);
            }
            m.ctl[kCtlWhFlushLo] = (int32_t) (fmask & 0xffffffffu);
            m.ctl[kCtlWhFlushHi] = (int32_t) (fmask >> 32);
        }
        if (s_nmiss > n) {
            s_nmiss = n;
            m.ctl[3] = 1;
        }
        s_real_miss = s_nmiss;
        if (may_preclaim) {
            const int b0 = kv_block_of(last_pos + 1, page_size, page_shift);
            if (b0 >= 0 && b0 < (int) m.n_blocks && m.page_table[b0] == -1 && s_nmiss < n) {
                m.page_table[b0] = -2;
                m.miss_block[s_nmiss] = b0;
                ++s_nmiss;
                if (b0 > max_b) max_b = b0;
            }
            if (n_q > 1) {
                const int b1 = kv_block_of(last_pos + n_q, page_size, page_shift);
                if (b1 != b0 && b1 >= 0 && b1 < (int) m.n_blocks && m.page_table[b1] == -1 && s_nmiss < n) {
                    m.page_table[b1] = -2;
                    m.miss_block[s_nmiss] = b1;
                    ++s_nmiss;
                    if (b1 > max_b) max_b = b1;
                }
            }
        }
        s_max_blk = max_b;
    }
    __syncthreads();

    const int max_blk = s_max_blk;
    if (s_nmiss == 0) {
        if (threadIdx.x == 0) {
            m.ctl[0] = epoch;
            m.ctl[2] = 0;
            m.ctl[kCtlMaxBlock] = max_blk;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[1] += (unsigned long long) s_lookups;
            c[2] += 1ull;
        }
        if (phys_slots != nullptr && !t1_cached) {
            translate_slots_block(m.page_table, ids, steps, n_q, cap, n_kv_heads, page_size, page_shift, phys_slots);
        }
        return;
    }

    const int need = s_nmiss;
    const int real_miss = s_real_miss;
    int hand = m.ctl[1], got = 0;
    // Pass 1..2 (scanned < 2 * n): protect `mine` (this epoch) AND pinned sink(16) + recency(64) blocks.
    // Pass 3..4 (scanned >= 2 * n, safety fallback): allow evicting pinned slots if non-pinned slots are exhausted.
    for (int scanned = 0; got < need && scanned < 4 * n; scanned += RT) {
        int j = hand + threadIdx.x;
        if (j >= n) j -= n;
        const bool mine = m.slot_stamp[j] == epoch;
        const int old_blk = m.slot_block[j];
        const bool pinned = (scanned < 2 * n) && kv_block_pinned(old_blk, max_blk);
        const bool cand = !mine && !pinned && (old_blk < 0 || (m.slot_ref[j] & 1) == 0);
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
        } else if (threadIdx.x < cut && !mine && !pinned) {
            m.slot_ref[j] &= ~1;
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
        const int real_placed = placed < real_miss ? placed : real_miss;
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = real_placed;
        m.ctl[kCtlMaxBlock] = max_blk;
        if (placed < need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) real_placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
    if (phys_slots != nullptr && (real_miss > 0 || !t1_cached)) {
        __syncthreads();
        if (t1_cached) {
            // Only the few missed entries (`r_sl* < 0`) need fixup! Hits already wrote final `phys_slots` in Pass 1!
            if (r_b0 >= 0 && r_sl0 < 0) {
                const int32_t pg = m.page_table[r_b0];
                phys_slots[threadIdx.x] = (pg >= 0) ? (int32_t) ((long long) pg * stride_slots + r_off0) : -1;
            }
            if (r_b1 >= 0 && r_sl1 < 0) {
                const int32_t pg = m.page_table[r_b1];
                phys_slots[threadIdx.x + RT] = (pg >= 0) ? (int32_t) ((long long) pg * stride_slots + r_off1) : -1;
            }
            if (r_b2 >= 0 && r_sl2 < 0) {
                const int32_t pg = m.page_table[r_b2];
                phys_slots[threadIdx.x + 2 * RT] = (pg >= 0) ? (int32_t) ((long long) pg * stride_slots + r_off2) : -1;
            }
        } else {
            translate_slots_block(m.page_table, ids, steps, n_q, cap, n_kv_heads, page_size, page_shift, phys_slots);
        }
    }
}

__global__ void __launch_bounds__(RT) resolve_fast_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int n_q, int cap,
                                                          int n_kv_heads, int page_size, int page_shift,
                                                          bool mtp_share, int32_t* __restrict__ phys_slots,
                                                          bool wh_preclaim, bool wh_flush) {
    resolve_fast_body(m, ids, steps, n_q, cap, n_kv_heads, page_size, page_shift, mtp_share, phys_slots, wh_preclaim,
                      wh_flush);
    __syncthreads();
    pdl_trigger();
}

// Generic 3/4-run pipelined uint4 host->VRAM block copy (INT8, K8V4). Constant indices 0..3 -> STACK:0 LOCAL:0.
__device__ __forceinline__ void copy_block_runs_generic(const Runs& r, long long b, long long sl) {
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
        const uint4 v0 = __ldg(sp0);
        const int i1 = i + step;
        if (i1 < total) {
            const uint4* sp1 = nullptr;
            uint4* dp1 = nullptr;
            resolve_ptr(i1, sp1, dp1);
            const uint4 v1 = __ldg(sp1);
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

__device__ __forceinline__ void flush_cell_one_run(const uint8_t* vram_base, uint8_t* host_base, int row_bytes,
                                                   long long sl, long long b, int off, int kv_heads, int page_size) {
    const int step = (int) blockDim.x;
    if ((row_bytes & 15) == 0) {
        const int n4 = row_bytes >> 4;
        const int total = kv_heads * n4;
        for (int i = (int) threadIdx.x; i < total; i += step) {
            const int h = i / n4;
            const int v = i - h * n4;
            const long long src_row = (sl * kv_heads + h) * page_size + off;
            const long long dst_row = (b * kv_heads + h) * page_size + off;
            const uint4* sp = reinterpret_cast<const uint4*>(vram_base + src_row * (long long) row_bytes);
            uint4* dp = reinterpret_cast<uint4*>(host_base + dst_row * (long long) row_bytes);
            dp[v] = sp[v];
        }
    } else if ((row_bytes & 7) == 0) {
        const int n2 = row_bytes >> 3;
        const int total = kv_heads * n2;
        for (int i = (int) threadIdx.x; i < total; i += step) {
            const int h = i / n2;
            const int v = i - h * n2;
            const long long src_row = (sl * kv_heads + h) * page_size + off;
            const long long dst_row = (b * kv_heads + h) * page_size + off;
            const uint2* sp = reinterpret_cast<const uint2*>(vram_base + src_row * (long long) row_bytes);
            uint2* dp = reinterpret_cast<uint2*>(host_base + dst_row * (long long) row_bytes);
            dp[v] = sp[v];
        }
    } else if ((row_bytes & 3) == 0) {
        const int n1 = row_bytes >> 2;
        const int total = kv_heads * n1;
        for (int i = (int) threadIdx.x; i < total; i += step) {
            const int h = i / n1;
            const int v = i - h * n1;
            const long long src_row = (sl * kv_heads + h) * page_size + off;
            const long long dst_row = (b * kv_heads + h) * page_size + off;
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(vram_base + src_row * (long long) row_bytes);
            uint32_t* dp = reinterpret_cast<uint32_t*>(host_base + dst_row * (long long) row_bytes);
            dp[v] = sp[v];
        }
    } else {
        const int total = kv_heads * row_bytes;
        for (int i = (int) threadIdx.x; i < total; i += step) {
            const int h = i / row_bytes;
            const int v = i - h * row_bytes;
            const long long src_row = (sl * kv_heads + h) * page_size + off;
            const long long dst_row = (b * kv_heads + h) * page_size + off;
            host_base[dst_row * (long long) row_bytes + v] = vram_base[src_row * (long long) row_bytes + v];
        }
    }
}

// L03 v3 specialized low-register 2-run (FP16, NVFP4, Q4_0) H2D miss copy + full-duplex trailing-CTA D2H cell flush!
// - Zero 4-run fallback bloat -> ~28 regs, max occupancy, STACK:0 LOCAL:0.
// - Trailing CTA(s) [gridDim.x - n_tok .. gridDim.x - 1] flush VRAM-only appended cell(s) over PCIe D2H concurrently
//   with CTAs [0 .. need - 1] fetching H2D misses (ZERO extra kernel launches!).
__global__ void __launch_bounds__(128) copy_fast_2run_kernel(
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ ctl,
    const int32_t* __restrict__ miss_block, const int32_t* __restrict__ miss_slot,
    const uint8_t* __restrict__ src0, uint8_t* __restrict__ dst0,
    const uint8_t* __restrict__ src1, uint8_t* __restrict__ dst1, int blk_bytes,
    int row_bytes, int kv_heads, int page_size, int page_shift,
    const int32_t* __restrict__ steps, int n_tok, bool do_wh_flush) {
    pdl_wait();
    if (do_wh_flush) {
        const int flush_idx = (int) (gridDim.x - 1u - blockIdx.x);
        if (flush_idx < n_tok) {
            const uint32_t fmask = (flush_idx < 32) ? (uint32_t) ctl[kCtlWhFlushLo]
                                                    : (uint32_t) ctl[kCtlWhFlushHi];
            if ((fmask >> (flush_idx & 31)) & 1u) {
                const int pos = __ldg(steps + (long long) flush_idx * kStepCount + kStepPos);
                const long long b = (long long) kv_block_of(pos, page_size, page_shift);
                const int off = kv_offset_of(pos, page_size, page_shift);
                const long long sl = (long long) page_table[b];
                if (sl >= 0) {
                    const int n4 = row_bytes >> 4;
                    const int t = (int) threadIdx.x;
                    if (kv_heads == 2 && n4 <= 32) {
                        // Zero-division 1-wave coalesced burst for K h0, K h1, V h0, V h1 (FP16 n4=32, NVFP4/Q4 n4=9).
                        if (t < 4 * n4) {
                            const bool is_v = t >= 2 * n4;
                            const int loc = is_v ? (t - 2 * n4) : t;
                            const int h = loc >= n4 ? 1 : 0;
                            const int v = h ? (loc - n4) : loc;
                            const long long src_row = (sl * 2 + h) * page_size + off;
                            const long long dst_row = (b * 2 + h) * page_size + off;
                            const uint8_t* vb = is_v ? dst1 : dst0;
                            uint8_t* hb = const_cast<uint8_t*>(is_v ? src1 : src0);
                            reinterpret_cast<uint4*>(hb + dst_row * (long long) row_bytes)[v] =
                                reinterpret_cast<const uint4*>(vb + src_row * (long long) row_bytes)[v];
                        }
                    } else {
                        for (int h = 0; h < kv_heads; ++h) {
                            const long long src_row = (sl * kv_heads + h) * page_size + off;
                            const long long dst_row = (b * kv_heads + h) * page_size + off;
                            const uint4* sp0 = reinterpret_cast<const uint4*>(dst0 + src_row * (long long) row_bytes);
                            uint4* dp0 = reinterpret_cast<uint4*>(const_cast<uint8_t*>(src0) + dst_row * (long long) row_bytes);
                            const uint4* sp1 = reinterpret_cast<const uint4*>(dst1 + src_row * (long long) row_bytes);
                            uint4* dp1 = reinterpret_cast<uint4*>(const_cast<uint8_t*>(src1) + dst_row * (long long) row_bytes);
                            for (int v = t; v < n4; v += 128) {
                                dp0[v] = sp0[v];
                                dp1[v] = sp1[v];
                            }
                        }
                    }
                }
            }
        }
    }
    const int need = ctl[2];
    if (need <= 0 || (int) blockIdx.x >= need) return;
    const int n4 = blk_bytes >> 4;
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        const uint4* __restrict__ s0 = reinterpret_cast<const uint4*>(src0 + b * blk_bytes);
        uint4* __restrict__ d0 = reinterpret_cast<uint4*>(dst0 + sl * blk_bytes);
        const uint4* __restrict__ s1 = reinterpret_cast<const uint4*>(src1 + b * blk_bytes);
        uint4* __restrict__ d1 = reinterpret_cast<uint4*>(dst1 + sl * blk_bytes);
        for (int i = (int) threadIdx.x; i < n4; i += 128) {
            const uint4 v0 = __ldg(s0 + i);
            const uint4 v1 = __ldg(s1 + i);
            d0[i] = v0;
            d1[i] = v1;
        }
    }
}

__global__ void __launch_bounds__(256) copy_fast_generic_kernel(
    KvStreamMap m, Runs r, CellRuns cr, int kv_heads, int page_size, int page_shift,
    const int32_t* __restrict__ steps, int n_tok, bool do_wh_flush) {
    pdl_wait();
    if (do_wh_flush) {
        const int flush_idx = (int) (gridDim.x - 1u - blockIdx.x);
        if (flush_idx < n_tok) {
            const uint32_t fmask = (flush_idx < 32) ? (uint32_t) m.ctl[kCtlWhFlushLo]
                                                    : (uint32_t) m.ctl[kCtlWhFlushHi];
            if ((fmask >> (flush_idx & 31)) & 1u) {
                const int pos = __ldg(steps + (long long) flush_idx * kStepCount + kStepPos);
                const long long b = (long long) kv_block_of(pos, page_size, page_shift);
                const int off = kv_offset_of(pos, page_size, page_shift);
                const long long sl = (long long) m.page_table[b];
                if (sl >= 0) {
                    if (cr.n > 0) flush_cell_one_run(cr.vram[0], cr.host[0], cr.row_bytes[0], sl, b, off, kv_heads, page_size);
                    if (cr.n > 1) flush_cell_one_run(cr.vram[1], cr.host[1], cr.row_bytes[1], sl, b, off, kv_heads, page_size);
                    if (cr.n > 2) flush_cell_one_run(cr.vram[2], cr.host[2], cr.row_bytes[2], sl, b, off, kv_heads, page_size);
                    if (cr.n > 3) flush_cell_one_run(cr.vram[3], cr.host[3], cr.row_bytes[3], sl, b, off, kv_heads, page_size);
                }
            }
        }
    }
    const int need = m.ctl[2];
    if (need <= 0 || (int) blockIdx.x >= need) return;
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        copy_block_runs_generic(r, b, sl);
    }
}

// Standalone writehead_prepare / writehead_flush kernels kept for direct API callers / tests.
__global__ void __launch_bounds__(RT, 1) writehead_prepare_kernel(KvStreamMap m, Runs r,
                                                                  const int32_t* __restrict__ steps,
                                                                  int step_stride, int n_tok,
                                                                  int page_size, int page_shift) {
    if (n_tok == 1) {
        const int pos = __ldg(steps + kStepPos);
        const int b = kv_block_of(pos, page_size, page_shift);
        const int sl = m.page_table[b];
        if (sl >= 0) {
            if (threadIdx.x == 0) {
                m.slot_ref[sl] |= 1;
                m.ctl[kCtlWhBlock] = b;
                m.ctl[kCtlWhSlot] = sl;
                m.ctl[kCtlMaxBlock] = b;
            }
            pdl_trigger();
            return;
        }
    }

    __shared__ int s_miss_blk[kKvWriteHeadMaxTok];
    __shared__ int s_need_h2d[kKvWriteHeadMaxTok];
    __shared__ int s_vic_slot[kKvWriteHeadMaxTok];
    __shared__ int s_nneed, s_cut, s_max_blk;
    __shared__ int warp_sums[32];

    const int epoch = m.ctl[0] + 1;
    const int n = (int) m.n_slots;
    if (threadIdx.x == 0) {
        int nneed = 0;
        int max_b = m.ctl[kCtlMaxBlock];
        for (int t = 0; t < n_tok; ++t) {
            const int pos = __ldg(steps + (long long) t * step_stride + kStepPos);
            const int b = kv_block_of(pos, page_size, page_shift);
            const int off = kv_offset_of(pos, page_size, page_shift);
            max_b = b;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] |= 1;
                m.ctl[kCtlWhBlock] = b;
                m.ctl[kCtlWhSlot] = sl;
            } else {
                bool seen = false;
                for (int k = 0; k < nneed; ++k) {
                    if (s_miss_blk[k] == b) { seen = true; break; }
                }
                if (!seen && nneed < kKvWriteHeadMaxTok) {
                    s_miss_blk[nneed] = b;
                    s_need_h2d[nneed] = (off != 0) ? 1 : 0;
                    ++nneed;
                }
            }
        }
        s_nneed = nneed;
        s_max_blk = max_b;
    }
    __syncthreads();

    const int need = s_nneed;
    if (need == 0) {
        if (threadIdx.x == 0) {
            m.ctl[0] = epoch;
            m.ctl[kCtlMaxBlock] = s_max_blk;
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    const int max_blk = s_max_blk;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 4 * n; scanned += RT) {
        int j = hand + threadIdx.x;
        if (j >= n) j -= n;
        const bool mine = m.slot_stamp[j] == epoch;
        const int old_blk = m.slot_block[j];
        const bool pinned = (scanned < 2 * n) && kv_block_pinned(old_blk, max_blk);
        const bool cand = !mine && !pinned && (old_blk < 0 || (m.slot_ref[j] & 1) == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            s_vic_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine && !pinned) {
            m.slot_ref[j] &= ~1;
        }
        got += total < want ? total : want;
        hand += cut;
        if (hand >= n) hand -= n;
        __syncthreads();
    }

    const int placed = got < need ? got : need;
    if ((int) threadIdx.x < placed) {
        const int k = (int) threadIdx.x;
        const int b = s_miss_blk[k];
        const int sl = s_vic_slot[k];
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
        m.ctl[kCtlMaxBlock] = max_blk;
        if (placed > 0) {
            m.ctl[kCtlWhBlock] = s_miss_blk[placed - 1];
            m.ctl[kCtlWhSlot] = s_vic_slot[placed - 1];
        }
        if (placed < need) m.ctl[3] = 1;
    }
    __syncthreads();

    for (int k = 0; k < placed; ++k) {
        if (s_need_h2d[k] != 0) {
            copy_block_runs_generic(r, (long long) s_miss_blk[k], (long long) s_vic_slot[k]);
        }
    }
    __syncthreads();
    pdl_trigger();
}

__global__ void __launch_bounds__(128) writehead_flush_kernel(const int32_t* page_table_, CellRuns r,
                                                              const int32_t* __restrict__ steps,
                                                              int step_stride, int kv_heads, int page_size,
                                                              int page_shift) {
    pdl_wait();
    const int32_t* SLENDER_PDL_RESTRICT page_table = page_table_;
    const int tok = (int) blockIdx.x;
    const int pos = __ldg(steps + (long long) tok * step_stride + kStepPos);
    const long long b = (long long) kv_block_of(pos, page_size, page_shift);
    const int off = kv_offset_of(pos, page_size, page_shift);
    const long long sl = (long long) page_table[b];
    if (sl < 0) return;

    if (r.n == 2 && r.row_bytes[0] == r.row_bytes[1] && (r.row_bytes[0] & 15) == 0) {
        const int rb = r.row_bytes[0];
        const int n4 = rb >> 4;
        const int per_plane = kv_heads * n4;
        const int total = 2 * per_plane;
        for (int i = (int) threadIdx.x; i < total; i += 128) {
            const bool is_v = i >= per_plane;
            const int loc = is_v ? (i - per_plane) : i;
            const int h = loc / n4;
            const int v = loc - h * n4;
            const long long src_row = (sl * kv_heads + h) * page_size + off;
            const long long dst_row = (b * kv_heads + h) * page_size + off;
            const uint8_t* vb = is_v ? r.vram[1] : r.vram[0];
            uint8_t* hb = is_v ? r.host[1] : r.host[0];
            const uint4* sp = reinterpret_cast<const uint4*>(vb + src_row * (long long) rb);
            uint4* dp = reinterpret_cast<uint4*>(hb + dst_row * (long long) rb);
            dp[v] = sp[v];
        }
        return;
    }

    if (r.n > 0) flush_cell_one_run(r.vram[0], r.host[0], r.row_bytes[0], sl, b, off, kv_heads, page_size);
    if (r.n > 1) flush_cell_one_run(r.vram[1], r.host[1], r.row_bytes[1], sl, b, off, kv_heads, page_size);
    if (r.n > 2) flush_cell_one_run(r.vram[2], r.host[2], r.row_bytes[2], sl, b, off, kv_heads, page_size);
    if (r.n > 3) flush_cell_one_run(r.vram[3], r.host[3], r.row_bytes[3], sl, b, off, kv_heads, page_size);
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
                                                            const int32_t* __restrict__ steps, int cap,
                                                            int n_kv_heads, int page_size, int page_shift) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_fast_body(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, n_kv_heads,
                      page_size, page_shift, mg.mtp_share[g] != 0, nullptr, false, false);
    __syncthreads();
    pdl_trigger();
}

__global__ void __launch_bounds__(256) copy_groups_fast_kernel(KvCopyGroups cg) {
    pdl_wait();
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0 || (int) blockIdx.x >= need) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        copy_block_runs_generic(r, b, sl);
    }
}

__global__ void copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0 || (int) blockIdx.x >= need) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        copy_block_runs_legacy(r, b, sl);
    }
}

__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    if (need <= 0 || (int) blockIdx.x >= need) return;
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
    if (i0 < kKvCtlInts) {
        m.ctl[i0] = (i0 == kCtlWhBlock || i0 == kCtlWhSlot) ? -1 : 0;
    }
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

bool kv_stream_writehead_enabled() {
    static const bool on = [] {
        const char* v = slender::env_get("KV_WRITEHEAD");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

void kv_stream_writehead_prepare(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                                 const int32_t* steps, int step_stride, int n_tok, const QsaShapes& s, void* stream) {
    if (n_tok <= 0) return;
    if (n_tok > kKvWriteHeadMaxTok) {
        std::fprintf(stderr, "kv_stream_writehead_prepare: n_tok %d exceeds %d\n", n_tok, kKvWriteHeadMaxTok);
        std::exit(1);
    }
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream_writehead_prepare: %lld slots < %d\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    const int pshift = kv_page_shift((int) s.page_size);
    const cudaStream_t cs = (cudaStream_t) stream;
    writehead_prepare_kernel<<<1, RT, 0, cs>>>(m, runs_of(slots, host, fmt, s), steps, step_stride, n_tok,
                                               (int) s.page_size, pshift);
    check("writehead prepare");
}

void kv_stream_writehead_flush(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                               const int32_t* steps, int step_stride, int n_tok, const QsaShapes& s, void* stream) {
    if (n_tok <= 0) return;
    const int pshift = kv_page_shift((int) s.page_size);
    const cudaStream_t cs = (cudaStream_t) stream;
    launch_pdl(writehead_flush_kernel, dim3((unsigned) n_tok), dim3(128), 0, cs,
               m.page_table, cell_runs_of(slots, host, fmt, s), steps, step_stride,
               (int) s.n_head_kv, (int) s.page_size, pshift);
    check("writehead flush");
}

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
                       void* stream, bool mtp_share, int32_t* phys_slots, bool wh_preclaim, bool wh_flush) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const int pshift = kv_page_shift((int) s.page_size);
    const Runs r = runs_of(slots, host, fmt, s);
    if (kv_stream_fast_on()) {
        // the fast copy moves 16 B words: a run that is not a multiple of 16 B would lose its tail silently
        for (int i = 0; i < r.n; ++i)
            if ((r.len[i] & 15) != 0) {
                std::fprintf(stderr, "kv_stream: run %d (%d B per block) is not a multiple of 16 bytes\n", i, r.len[i]);
                std::exit(1);
            }
        const bool do_flush = wh_flush && (n_q <= kKvWriteHeadMaxTok);
        resolve_fast_kernel<<<1, RT, 0, cs>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.n_head_kv,
                                              (int) s.page_size, pshift, mtp_share, phys_slots, wh_preclaim,
                                              do_flush);
        check("resolve fast");
        const CellRuns cr = cell_runs_of(slots, host, fmt, s);
        if (r.n == 2 && r.len[0] == r.len[1] && (cr.row_bytes[0] & 15) == 0) {
            launch_pdl(copy_fast_2run_kernel, dim3(72), dim3(128), 0, cs,
                       m.page_table, m.ctl, m.miss_block, m.miss_slot,
                       r.src[0], r.dst[0], r.src[1], r.dst[1], r.len[0],
                       cr.row_bytes[0], (int) s.n_head_kv, (int) s.page_size, pshift,
                       steps, (int) n_q, do_flush);
        } else {
            launch_pdl(copy_fast_generic_kernel, dim3(72), dim3(256), 0, cs,
                       m, r, cr, (int) s.n_head_kv, (int) s.page_size, pshift,
                       steps, (int) n_q, do_flush);
        }
        check("copy fast");
        return;
    }
    resolve_kernel<<<1, RT, 0, cs>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.n_head_kv, (int) s.page_size,
                                     pshift, mtp_share, phys_slots);
    check("resolve");
    copy_kernel<<<72, 128, 0, cs>>>(m, r);
    check("copy");
    if (wh_flush) {
        kv_stream_writehead_flush(m, slots, host, fmt, steps, kStepCount, (int) n_q, s, stream);
    }
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream, bool mtp_share) {
    kv_stream_resolve(m, slots, host, fmt, ids, steps, n_q, cap, s, stream, mtp_share, nullptr, false, false);
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    kv_stream_resolve(m, slots, host, fmt, ids, steps, n_q, cap, s, stream, false, nullptr, false, false);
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
    resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.n_head_kv,
                                                          (int) s.page_size, pshift);
    check("resolve groups");
    const unsigned copy_x = g.ng <= 1 ? 72u : (g.ng == 2 ? 48u : 32u);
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
    const int64_t slice_blocks = (std::max)(int64_t{1}, int64_t{16384} / (std::max)(s.page_size, int64_t{1}));
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots;
        const int64_t run_ring = (std::min)(b1 - b, n_slots - sl);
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
    const Runs r = runs_of(stage, host, fmt, s);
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

}  // namespace slender::kernels

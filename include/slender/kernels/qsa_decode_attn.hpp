// include/slender/kernels/qsa_decode_attn.hpp - plan v0.3 P3/P7: split-K decode attention over the selected cells.
//
// The first attention kernel runs one block per query head (24 blocks on a 48-SM part), reads each key row with one
// thread (uncoalesced) and walks every selected cell serially for the values; at a 4K context (2,051 selected
// cells) that costs ~0.3-0.5 ms per QSA layer.  This one reads the KV POOLS directly through the page table and the
// selection ids (no gather copy), in chunks of CHUNK cells per block, and serves all `n_head / n_head_kv` query
// heads that share a KV head from one read of the chunk:
//
//     grid (ceil(cap / CHUNK), n_head_kv):  s = q.k * scale for 12 heads x CHUNK cells, chunk max m and sum l,
//                                           acc = p . V  ->  partials
//     grid (n_head):                        merge the chunks with the usual log-sum-exp rescale
//
// FP16 pools or INT8 pools (codes + fp16 scale per 64 values, `kv_q8.hpp`).  The grid is sized by the capacity;
// the real count comes from `step[kStepWidth]` as for every other capturable QSA kernel.
#pragma once

#include "slender/kernels/qsa.hpp"
#include "slender/kernels/window_limits.hpp"

#include <cstdint>

namespace slender::kernels {

struct QsaAttnPools {
    const uint16_t* k_pool = nullptr;   ///< fp16 [page][kv_head][page_size][head_dim], or null when int8
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;        ///< int8 codes, same layout
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;  ///< fp16 [page][kv_head][page_size][head_dim / 64]
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;      ///< q4_0 block_q4_0 [page][kv_head][page_size][head_dim / 32 * 18]
    const uint8_t* v_q4 = nullptr;
    const uint8_t* k_nvfp4 = nullptr;   ///< nvfp4 Nvfp4KvRow [page][kv_head][page_size][head_dim / 16 * 9]
    const uint8_t* v_nvfp4 = nullptr;
    const int32_t* page_table = nullptr;
};

/// Batch windows: every query's own K/V pools - query z reads p[z] (z < n).  n = 0: the call's one `pools`.
inline constexpr int kAttnRowsMax = kWindowMaxT < 16 ? kWindowMaxT : 16;
struct QsaAttnPoolsRows {
    QsaAttnPools p[kAttnRowsMax];
    int n = 0;
};

/// Scratch floats for `cap` selected cells: partial accumulators, maxima and sums.
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream);
/// Queue 6.15: same as above, accepting optional pre-translated physical base-row slots `phys_slots` (from
/// `qsa_translate_slots`, [cap] int32; nullptr falls back to page-table lookup).
/// On sm_120 CUDA, uses 8 warps with CHUNK=32 when `base_programs <= 24` (`SLENDER_QSA_SM120_8W=0` opts out);
/// on sm_80+ CUDA with `--kv int8`, uses FP16 half2 `P@V` dot with FP32 tile reduction (`SLENDER_QSA_FP16_PV=0` opts out).
void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream,
                          const int32_t* phys_slots);

/// Plan v0.3 P5: `n_q` queries at once, each with its own selection: q [n_q, n_head, 256], ids [n_q, cap], steps
/// [n_q, kStepCount], attn [n_q, n_head, 256]; scratch is `n_q` times the single-query size.
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);
/// Queue 6.15: same as above, accepting optional pre-translated physical base-row slots `phys_slots [n_q, cap]`
/// (from `qsa_translate_slots`; nullptr falls back to page-table lookup).
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                           const int32_t* phys_slots);

/// Shared-KV multi-query QSA decode attention for contiguous speculative decode chains (`n_q = 2..6`) whose
/// selections were built by `qsa_share_selection_tail` (`mtp_share` active).  Reads every shared K/V cell from HBM
/// once per chunk across all `n_q` queries, using exact per-cell query bitmasks for the dropped interior boundary
/// (`[sink, sink + drop)`) and newly appended causal tail tokens (`pos0 + 1 .. pos0 + n_q - 1`), and merges via the
/// existing merge pass.  Writes each query's partials into `scratch + qi * scratch_stride_floats`.
/// Returns `false` (nothing launched) when unsupported (HIP/Metal, `kv_mode` not int8/fp16, `n_q` outside `2..6`,
/// `SLENDER_QSA_SHARED_KV=0` / `SLENDER_QSA_SHARED_KV=0`, `SLENDER_ATTN_LANECELL=1`, `SLENDER_QSA_FP16_PV=1`, or
/// insufficient `scratch_stride_floats`); the caller then falls back to `qsa_decode_attn_batch`.
/// Capturable: reads positions and selection widths on-device from `steps`, and falls back per-query on-device if
/// `steps` is not a contiguous `pos_q == pos0 + q` chain.
#if defined(SLENDER_GPU_METAL)
inline bool qsa_decode_attn_batch_shared(const float*, const QsaAttnPools&, const int32_t*, const int32_t*,
                                         int64_t, const QsaShapes&, float*, uint64_t, float*,
                                         int64_t, void*, const int32_t* = nullptr) {
    return false;
}
inline bool qsa_decode_attn_batch_gated_q8(const float*, const QsaAttnPools&, const int32_t*, const int32_t*,
                                           int64_t, const QsaShapes&, float*, const float*, float*, void*,
                                           int64_t, void*, const int32_t* = nullptr, bool = false) {
    return false;
}
inline bool qsa_decode_attn_batch_shared_gated_q8(const float*, const QsaAttnPools&, const int32_t*, const int32_t*,
                                                  int64_t, const QsaShapes&, float*, uint64_t, const float*, float*,
                                                  void*, int64_t, void*, const int32_t* = nullptr, bool = false) {
    return false;
}
#else
bool qsa_decode_attn_batch_shared(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                  const int32_t* steps, int64_t cap, const QsaShapes& s,
                                  float* scratch, uint64_t scratch_stride_floats, float* out,
                                  int64_t n_q, void* stream, const int32_t* phys_slots = nullptr);
/// Pillar L05: Fused QSA decode attention + sigmoid attention gate + direct Q8_1 quantization for out_proj.
/// Writes Q8_1 blocks to `out_q8_1`, and optionally FP32 gated output to `out_f32` (pass nullptr to skip FP32
/// stores when no downstream FP32 consumer such as attn_output LoRA needs them).  `identity_pt == true` denotes
/// `kv_mode == 0` (all KV resident, identity page_table[p] == p), bypassing page_table loads.
/// Returns `false` (nothing launched) when unsupported (HIP/Metal, lane-cell mode, invalid geometry/buffers).
bool qsa_decode_attn_batch_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const QsaShapes& s,
                                    float* scratch, const float* q_full, float* out_f32, void* out_q8_1,
                                    int64_t n_q, void* stream, const int32_t* phys_slots = nullptr,
                                    bool identity_pt = false);
/// Pillar L05: Shared-KV multi-query variant of `qsa_decode_attn_batch_gated_q8` (contiguous speculative chain).
bool qsa_decode_attn_batch_shared_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                           const int32_t* steps, int64_t cap, const QsaShapes& s,
                                           float* scratch, uint64_t scratch_stride_floats, const float* q_full,
                                           float* out_f32, void* out_q8_1, int64_t n_q, void* stream,
                                           const int32_t* phys_slots = nullptr, bool identity_pt = false);
#endif

/// Up to this many queries of different slots in one qsa_decode_attn_slots call.
constexpr int kQsaAttnMaxSlots = 16;

/// One KV pool set per query of a qsa_decode_attn_slots call (passed by value as a kernel argument).
struct QsaAttnSlotPools {
    QsaAttnPools p[kQsaAttnMaxSlots];
};

/// qsa_decode_attn_batch for `n_q` queries that each attend over their OWN pools (`pools.p[i]`, one KV cache per batch
/// slot): one launch instead of one call per query, every block computing exactly what the per-query call computes.
/// The pools must all have one KV format. False (nothing launched) where the per-query call would run another kernel
/// (n_q > kQsaAttnMaxSlots, mixed formats, the pre-sm_75 / gfx103x or gfx906 variants): the caller loops instead.
bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);
/// For src/kernels/qsa_merge_daily_parity.cpp only: qsa_decode_attn_batch's two passes apart, whatever the environment
/// says.  `chunks_only` runs the chunk pass into `scratch` with `daily_chunk` 0: attn_chunk_kernel (upstream's default),
/// 1: the Daily's (attn_chunk_kernel_pre75, what SLENDER_ATTN_DAILY=1 picks on CUDA).  `merge_only` merges those
/// partials with `v2` 0: attn_merge_kernel, 1: attn_merge_v2_kernel (SLENDER_ATTN_MERGE_V2, on with SLENDER_ATTN_DAILY).
/// Width must not exceed an unaligned cap (the chunk pass keeps its upstream contract); for aligned caps the grid
/// bounds widths above cap.  One input can go through every pair and the outputs be compared bit for bit.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream);
void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream);
/// qsa_decode_attn_batch for up to kAttnRowsMax queries of DIFFERENT sequences (batch slots), query z attending
/// over rows.p[z] - one launch instead of one per query, the same per-query arithmetic (bit-identical outputs).
void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

}  // namespace slender::kernels

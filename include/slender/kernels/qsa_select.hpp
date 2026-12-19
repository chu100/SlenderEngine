// include/slender/kernels/qsa_select.hpp - plan v0.3 P5/P7: the QSA indexer's block scores and top-k selection,
// for many queries at once and at long context.
//
// The per-token path scores every pooled block with one FP64 block per row (qsa_index_kernel) and selects with a
// single-block kernel that makes 32 bit-serial passes over every CELL (topk_kernel): ~0.1-0.2 ms per query at 32K,
// once per QSA layer and token - 1-2 ms of a decode token and most of a 32K prompt's time.  Here:
//
//   qsa_block_scores : one warp per (query, block), FP32; relu per indexer head, summed; block n_bid (the
//                      incomplete tail) scores the `dead` key and gets +1e9 when it has cells - which is exactly
//                      what the per-token path reads there, because pooled[n_bid] holds `dead` at that time (in
//                      a chunk it may already hold a block completed later, so it is not read).
//   qsa_block_topk   : one block per query; a 4-pass radix select over the query's n_bid + 1 blocks, each
//                      weighted by its cell count, then the cells emitted in ascending order with ties to the
//                      lowest index - the same selection as topk_kernel, over a quarter of the elements.  On sm_90+
//                      a call of up to 16 queries runs it on a cluster of 8 CTAs per query: the same ids.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "slender/kernels/qsa.hpp"
#include "slender/kernels/rope_scaling.hpp"

#include <cstdint>

namespace slender::kernels {

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount].
/// Batch windows: query q's own indexer keys - pooled[q], dead[q] (q < n <= 8).
struct QsaScoreRows {
    const float* pooled[8] = {};
    const float* dead[8] = {};
    int n = 0;
    bool pooled_fp16 = false;
};
/// qsa_block_scores for up to 8 queries of DIFFERENT sequences in one launch (the multi kernel, per query its own
/// keys; the same arithmetic in the same order: bit-identical scores).
void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1,    ///< perf-review C-1: > 0 launches only this many blocks (the
                                                     ///< batch's largest n_bid + 1; not for a captured graph)
                      bool pooled_fp16 = false);

/// qsa_block_scores for `nq` queries of different slots, query i scoring its own slot's keys (pooled[i], dead[i]; host
/// arrays of device pointers): one launch whose blocks each compute exactly what the single-query call computes.
/// False (nothing launched) where that call would run another kernel (nq > 8, SLENDER_SCORES_MULTI=0): loop instead.
bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream, bool pooled_fp16 = false);
/// QSAROWS (docs/QSAROWS.md): block_scores_multi_kernel's scores for a call of up to 4 queries, bit for bit, with the
/// queries in registers and the four heads reduce-scattered (six shuffles instead of twenty a block and query).
/// qsa_block_scores takes it with SLENDER_QSA_ROWS=1; false (nothing launched) above 4 queries or on another geometry.
/// For qsa_rows_bench's parity and timing it is callable on its own.
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                           bool pooled_fp16 = false);

/// The same scores on tensor cores (3xTF32, FP32-level accuracy but another summation order: not bitwise; the tail
/// block n_bid is the warp kernel's arithmetic). For the prompt path; false (nothing launched) on another geometry.
/// On AMD it is the gfx12 (RDNA4) WMMA kernel (a three-way bf16 split, six products); false on any other AMD target.
/// On CUDA below sm_80 (no TF32 tensor cores) it is an FP32 tiled kernel, also not bitwise, and only with SLENDER_SELECT_SIMT=1 (otherwise false).
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         bool pooled_fp16 = false);

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1);   ///< > 0: no query of the call has more than this many blocks (n_bid + 1;
                                                   ///< the same contract as qsa_block_scores's). The register kernel is
                                                   ///< chosen by this, not by the capacity max_blocks (a long
                                                   ///< --max-context otherwise sends every short prompt to the slow one).
                                                   ///< CUDA uses the bound only on sm_75; HIP keeps its existing policy.
                                                   ///< Omit it for captured graphs whose context can grow after capture.
/// The same ids on a thread-block cluster of 8 CTAs per query (sm_90+, CUDA; S19). qsa_block_topk takes it for calls
/// of up to 16 queries unless SLENDER_QSA_CLUSTER=0. False (nothing launched) where it cannot run: HIP, a card or a
/// build below sm_90, or a capacity whose keys do not fit one cluster's shared memory. Capturable.
bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream);
/// The original kernel (256 threads, one shared histogram, keys read from memory on every radix pass), for tests and
/// SLENDER_TOPK_OLD=1: the same ids.
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

/// The long-context decode select (the verifier's SLENDER_SELECT_LONG=1 windows; CUDA builds with
/// SLENDER_EXPERIMENTAL_SM60, elsewhere the plain calls).  qsa_block_topk_long: qsa_block_topk's ids; a call with
/// `multi_scratch` (qsa_topk_multi_scratch_ints(nq) device ints, one call at a time per scratch, no initial value), no
/// active count and <= 16 queries runs several CTAs per query (block_topk_multi_*: SLENDER_TOPK_MULTI=0 off, =1 on any
/// card, default compute capability 6.x past the register kernel's reach); otherwise it is qsa_block_topk.
/// qsa_block_scores_long: qsa_block_scores's bits; a call of <= 8 queries with no active count runs
/// block_scores_dx_kernel (SLENDER_SCORES_DX=0 off, =1 on any card, default compute capability 6.x); otherwise it is
/// qsa_block_scores.
void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch);
void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           bool pooled_fp16 = false);
/// Device ints a qsa_block_topk_long call of `nq` queries may use as multi_scratch (0 on a build without the multi-CTA
/// path: pass null).
int64_t qsa_topk_multi_scratch_ints(int64_t nq);

/// Queue 6.15 (SLENDER_QSA_MTP_SHARE): share row 0's selected KV indices across rows 1..n_q-1 of the same
/// contiguous speculative verify chain, preserving causal visibility of the newly appended window positions
/// `pos_0 + 1 .. pos_0 + r` (and writing the exact identity `[0..n_kv_r-1]` when `n_kv_r <= width_r`).
/// `ids` is [n_q, cap] (row 0 already populated by `qsa_block_topk`), `steps` is [n_q, kStepCount].
/// Capturable: reads positions and selection widths on-device from `steps`.
void qsa_share_selection_tail(int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, void* stream);

/// Queue 6.15: translate logical selected token indices `ids [n_q, cap]` through `page_table` into flat physical
/// base-row slots `phys_slots [n_q, cap]` once per QSA layer before attention:
///   phys_slots[q, j] = (page >= 0) ? (page * n_head_kv * page_size + cell % page_size) : -1
/// so decode attention resolves KV head `kvh` as `base_row + kvh * page_size` without per-head / per-split
/// page-table indirections or integer divisions. Capturable: reads widths from `steps [n_q, kStepCount]`.
void qsa_translate_slots(const int32_t* ids, const int32_t* page_table, const int32_t* steps, int64_t n_q,
                         int64_t cap, const QsaShapes& s, int32_t* phys_slots, void* stream);

/// L2-resident chunk-reach selection window: tightens the score-row stride from session capacity `max_blocks` to
/// `align64(chunk_last_block + 2)` (clamped to `max_blocks`) and chooses a query batch window (multiple of 16,
/// <= 4096) so the score matrix stays L2-resident (<= 24 MiB) and fits within `sel_batch * max_blocks` floats
/// (and within `scratch_bytes` for two-pass scratch when non-zero).
struct QsaSelectWindow {
    int64_t batch = 256;
    int64_t stride = 0;
};
QsaSelectWindow qsa_select_window(int64_t nq_total, int64_t sel_batch, int64_t max_blocks, int64_t chunk_last_block,
                                  uint64_t scratch_bytes = 0);

/// Exact 2-pass QSA block scoring (CUDA sm_80+, default on unless SLENDER_SELECT_TWO_PASS=0; see qsa_two_pass.hpp).
/// Produces a score row that qsa_block_topk turns into bit-identical ids in identical order as qsa_block_scores_tc:
/// every block is scored once in single-pass TF32 (3x fewer MMAs), certified Cauchy-Schwarz + MMA error enclosures
/// [S1 - eps, S1 + eps] identify the narrow top-k cut-off band, and only those boundary blocks are re-scored bit for
/// bit with block_scores_tc_kernel's 3xTF32 arithmetic (any unsettled query falls back to full 3xTF32 on its 16-query
/// tile).  `scratch` (qsa_two_pass_scratch_bytes(nq_cap, stride), 16-byte aligned) holds the key norms written by
/// qsa_two_pass_keys for this layer and chunk.
bool qsa_two_pass_on();             ///< default true on CUDA sm_80+; SLENDER_SELECT_TWO_PASS=0 turns it off (HIP: false)
bool qsa_two_pass_check_on();       ///< SLENDER_SELECT_TWO_PASS_CHECK=1 (diagnostic, see qsa_two_pass_check)
int64_t qsa_two_pass_min_blocks();  ///< SLENDER_SELECT_TWO_PASS_MIN (blocks); default two_pass::kMinBlocksDefault (4096)
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks);
/// Once per layer and chunk, after the indexer appends and before the calls: the norms of the pooled keys [0, n_blocks).
bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream);
bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks);
/// SLENDER_SELECT_TWO_PASS_CHECK=1: verify two-pass scores and ids against 3xTF32 reference row and ids.
void qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream);
/// Read (and optionally reset) the two_pass::kStatCount device counters on `stream`.
bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream);

/// Pillar 09: Fused 1-pass streaming QSA prefill selection (CUDA sm_80+, default ON unless SLENDER_SELECT_1PASS=0
/// or SLENDER_SELECT_TWO_PASS=0). Eliminates global S1 materialization, tp_band_kernel, and the redundant 2nd
/// block_topk_radix_part_kernel while emitting 0-ULP bit-identical `ids` (memcmp == 0) vs exact IEEE FP32
/// `qsa_block_scores` + `qsa_block_topk`.
bool qsa_select_1pass_on();
uint64_t qsa_select_1pass_key_bytes(int64_t n_blocks);
uint64_t qsa_select_1pass_batch_bytes(int64_t nq_batch);
int64_t qsa_select_1pass_batch_size(int64_t nq_total, int64_t n_blocks, uint64_t scratch_bytes);
bool qsa_select_1pass_pack_keys(const float* pooled, int64_t n_blocks, void* key_scratch, uint64_t key_bytes,
                                void* stream, bool pooled_fp16 = false);
bool qsa_select_1pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, const void* key_scratch,
                      uint64_t key_bytes, void* batch_scratch, uint64_t batch_bytes, void* stream,
                      int64_t active_blocks, bool pooled_fp16 = false);

/// Pillar 09: 0-ULP IEEE FP32 Bit-Plane Split Indexer for long-context decode (`idx_hi16` truncated BF16 + `idx_lo16`).
/// Each 512 B block stores `[hi16[128], lo16[128]]` (0 extra VRAM vs FP32). Scans only `hi16` (2x less DRAM BW) with
/// certified Cauchy-Schwarz bound `err <= (2^-7 + 2^-18) * (sum_h ||q_h||_2) * ||k_hi||_2 + 2^-100`, reconstructing
/// exact FP32 `(hi16 << 16) | lo16` only for borderline blocks -> 0-ULP bit-identical `ids` vs exact IEEE FP32.
void qsa_pooled_pack_bitplane(const float* pooled_fp32, uint16_t* pooled_split, int64_t n_blocks, const QsaShapes& s,
                              void* stream);
bool qsa_select_decode_bitplane(const uint16_t* pooled_split, const float* dead, const float* q_idx,
                                const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s,
                                float* scores_scratch, float* eps_scratch, int32_t* ids, void* stream);

/// Pillar L02: Universal sm_80+ 2-launch streaming histogram-filter + L2-survivor exact top-k decode selector
/// (SLENDER_QSA_TOPK_2LAUNCH=1 default ON on sm_80+, =0 for A/B). Zero static __device__ globals, zero cudaMemsetAsync,
/// multi-stream & CUDA-graph safe, 0-ULP bit-identical to qsa_block_scores + qsa_block_topk.
bool qsa_topk_2launch_on();

/// Fused 2-launch decode selector:
///   Launch 1: scores `pooled` (FP32/FP16) + accumulates per-query 10-bit histogram into stream-private workspace.
///   Launch 2: 1024-thread CTA (PDL-chained on sm_90+) finds exact cutoff bin, scans L2 scores once, resolves
///             borderline exact (0-ULP), resets histogram to 0, and emits strictly ascending cell IDs.
bool qsa_select_decode_2launch(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, float* scores_scratch,
                               int32_t* ids, void* stream, bool pooled_fp16 = false);

/// Pillar L02: Fused QSA Indexer Prologue (SLENDER_QSA_FUSED_PROLOGUE=1 default ON on CUDA, =0 for A/B):
/// cuts side_ prologue from 4 launches (wik, append, wiq, norm_rope) -> 2 launches (-20 graph nodes/tok).
bool qsa_fused_prologue_on();

/// Launch 1 of fused indexer prologue: computes wiq (512 rows x n_q tokens) and wik (128 rows x n_k tokens) in ONE
/// launch reading `x` once per 4 rows, 0-ULP bit-identical to bf16_gemv_fp32_mmvf(_multi).
bool qsa_idx_qk_proj_bf16(const float* x, int64_t ldx, const uint16_t* wiq, const uint16_t* wik,
                          float* q_out, float* k_out, int64_t n_in, int n_q, int n_k, void* stream);

/// Launch 2 of fused indexer prologue: 4*n_q CTAs run 0-ULP exact q_idx RMSNorm+RoPE in-place + 1 CTA runs optional
/// tail snapshot copy and 0-ULP exact idx_append (n_k steps).
bool qsa_idx_prep_append(float* q_idx, const float* q_gamma, const int32_t* q_pos, int n_q,
                         const float* k_raw, const int32_t* k_pos_dev, int k_pos_stride, int n_k, int32_t pos_base,
                         const float* k_gamma, float epsilon, const QsaIndexerBuffers& b, float* tail_snap_dst,
                         const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream);

}  // namespace slender::kernels

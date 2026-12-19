// include/slender/kernels/verify_kernels.hpp - plan v0.3 P6: kernels for the speculative VERIFY window, where T
// tokens (the last accepted token and T-1 drafts) go through a layer at once.
//
// The GDN recurrence is the one piece of state that cannot simply be overwritten by the next window, so its
// kernels come in two halves:
//
//   * the verify half reads the conv history and the recurrent state, runs all T tokens in order (bitwise the
//     single-token kernels' arithmetic per token) and writes ONLY the per-token outputs - the state is left
//     untouched;
//   * the commit half, launched once acceptance is known, replays the first `n_keep` tokens from the inputs the
//     verify half stored and writes the state.  Rejected tokens therefore never touch the state and there is no
//     snapshot of the 113 MB recurrent state to keep.
//
// Everything that varies per window (token ids, `n_keep`) is read from DEVICE memory so the kernels can be captured.
#pragma once

#include "slender/kernels/window_limits.hpp"

#include <cstdint>

namespace slender::kernels {

struct QsaShapes;
struct RopeScaling;
struct PleWeights;

/// The most rows one verify / batch window holds (8; 16 in the CUDA / HIP builds, window_limits.hpp).  A window of up to
/// kVerifyNarrowT rows runs the kernels it always ran.
inline constexpr int kVerifyMaxT = kWindowMaxT;
/// --lookup-max-t: the longest one-conversation window (a prompt-lookup window).  In a build whose windows hold 8 rows, a
/// window past kVerifyMaxT tokens runs as two token groups of at most kVerifyMaxT each (the --spec-split layout), so every
/// per-group kernel, the CPU experts and the drafter keep their kVerifyMaxT rows; only the window-wide parts (staging,
/// head, commit) take more.  A build whose windows already hold 16 rows runs the 16 as one group.
/// Batch and pipelined windows stay at kVerifyMaxT.
inline constexpr int kVerifyLongT = kVerifyMaxT > kVerifyNarrowT ? kVerifyMaxT : 2 * kVerifyMaxT;

/// For token t of T: conv over [history(3) | qkv_0 .. qkv_t] -> SiLU -> L2 norm of the q/k heads -> h[t].
/// `history` is NOT written, but with `commit` (one token): it then keeps the token, as gdn_conv_commit.  Bitwise
/// `fused_gdn_conv_l2` per token.
void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin = 0, bool commit = false);
/// history <- the last 3 entries of [history | qkv_0 .. qkv_{n-1}], n = *n_keep (0 leaves it as it was).
void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream);
/// alpha/beta for T columns of x (T, n_embd): gate (T, h_v), beta (T, h_v).  Bitwise `fused_gdn_ab` per column.
/// gdn_conv_l2_multi and gdn_ab_multi in one launch (143-amdk)
void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream);
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream);
/// The recurrence + output norm for T tokens (h = (T, conv_channels) as q|k|v, gate/beta (T, h_v), z/y
/// (T, value_dim)).  With `n_keep == nullptr` the state is read and NOT written (verify); otherwise the first
/// *n_keep tokens are run and the state is written (commit; `y` may be scratch).  Bitwise `fused_gdn_step_norm`.
/// Batch windows: up to kGdnMaxGroups (16) slot groups in one launch - group i is rows [first[i], first[i] + ntok[i]) of the
/// window's buffers, recurring over its own slot's state[i] (and committing keep[i] tokens when keep is given).
inline constexpr int kGdnMaxGroups = 16;
struct GdnGroups {
    float* state[kGdnMaxGroups] = {};
    const int32_t* keep[kGdnMaxGroups] = {};
    int first[kGdnMaxGroups] = {};
    int ntok[kGdnMaxGroups] = {};
    int n = 0;
};
/// gdn_step_norm_multi over several slots' groups at once (the generic kernel, grid.y = group; per group the
/// same arithmetic as one call each: bit-identical).  `commit`: every group keeps *keep[i] tokens, no outputs used.
/// `state_bf16`: true when each group's recurrent state S is stored as BF16 (`uint16_t`).
/// `corr_out`: optional [total_rows, h_v, 128] FP32 output buffer capturing per-step delta vectors for RecoverSSM.
void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream, bool state_bf16 = false, float* corr_out = nullptr);
/// Batch windows: conv + SiLU + L2 norm for up to kGdnMaxGroups (16) slot groups in ONE launch (passed by value: zero
/// device allocation, zero H2D copy, 100% CUDA Graph capture safe).  Group gi runs rows [row0[gi], row0[gi] + n_rows[gi])
/// against its own slot's conv_state[gi], calling gdn_conv_l2_body directly: 0-ULP bit-identical to gdn_conv_l2_multi.
struct GdnConvL2BatchArgs {
    float* conv_state[kGdnMaxGroups] = {};
    int row0[kGdnMaxGroups] = {};
    int n_rows[kGdnMaxGroups] = {};
    int n_groups = 0;
};
void gdn_conv_l2_batch(const GdnConvL2BatchArgs& args, const float* qkv, const float* conv_w, float* h,
                       int channels, int qk_heads, float eps, bool commit, void* stream);
/// Batch commit: gdn_conv_commit across up to kGdnMaxGroups (16) slot groups in ONE launch.
struct GdnConvCommitBatchArgs {
    float* conv_state[kGdnMaxGroups] = {};
    const int32_t* n_keep[kGdnMaxGroups] = {};
    int row0[kGdnMaxGroups] = {};
    int n_groups = 0;
};
void gdn_conv_commit_batch(const GdnConvCommitBatchArgs& args, const float* qkv, int channels, void* stream);
/// Batch windows: QSA KV append across up to kGdnMaxGroups (16) rows belonging to distinct slots in ONE launch per pool
/// (bit-identical to per-slot kv_append_q8_step / kv_append_q4_step / kv_append_step).
struct KvAppendQ8BatchArgs {
    int8_t* k_q[kGdnMaxGroups] = {};
    int8_t* v_q[kGdnMaxGroups] = {};
    uint16_t* k_scale[kGdnMaxGroups] = {};
    uint16_t* v_scale[kGdnMaxGroups] = {};
    const int32_t* page_table[kGdnMaxGroups] = {};
    int8_t* host_k_q[kGdnMaxGroups] = {};
    int8_t* host_v_q[kGdnMaxGroups] = {};
    uint16_t* host_k_scale[kGdnMaxGroups] = {};
    uint16_t* host_v_scale[kGdnMaxGroups] = {};
    int n = 0;
};
void kv_append_q8_batch(const KvAppendQ8BatchArgs& args, const int32_t* step, int step_stride,
                        const float* kcur, const float* vcur, int cur_stride, const QsaShapes& s,
                        int planes, void* stream);
struct KvAppendQ4BatchArgs {
    uint8_t* k_q4[kGdnMaxGroups] = {};
    uint8_t* v_q4[kGdnMaxGroups] = {};
    const int32_t* page_table[kGdnMaxGroups] = {};
    uint8_t* host_k_q4[kGdnMaxGroups] = {};
    uint8_t* host_v_q4[kGdnMaxGroups] = {};
    int n = 0;
};
void kv_append_q4_batch(const KvAppendQ4BatchArgs& args, const int32_t* step, int step_stride,
                        const float* kcur, const float* vcur, const QsaShapes& s, int planes, void* stream);
struct KvAppendNvfp4BatchArgs {
    uint8_t* k_nvfp4[kGdnMaxGroups] = {};
    uint8_t* v_nvfp4[kGdnMaxGroups] = {};
    const int32_t* page_table[kGdnMaxGroups] = {};
    uint8_t* host_k_nvfp4[kGdnMaxGroups] = {};
    uint8_t* host_v_nvfp4[kGdnMaxGroups] = {};
    int n = 0;
};
void kv_append_nvfp4_batch(const KvAppendNvfp4BatchArgs& args, const int32_t* step, int step_stride,
                           const float* kcur, const float* vcur, const QsaShapes& s, int planes, void* stream);
struct KvAppendF16BatchArgs {
    uint16_t* k_pool[kGdnMaxGroups] = {};
    uint16_t* v_pool[kGdnMaxGroups] = {};
    const int32_t* page_table[kGdnMaxGroups] = {};
    uint16_t* host_k_pool[kGdnMaxGroups] = {};
    uint16_t* host_v_pool[kGdnMaxGroups] = {};
    int n = 0;
};
void kv_append_f16_batch(const KvAppendF16BatchArgs& args, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, const QsaShapes& s, void* stream);
/// Batch windows: QSA indexer key append across up to kGdnMaxGroups (16) slot groups in ONE launch (one block per slot
/// group, stepping sequentially over each group's rows; optional tail_src[gi] restores the tail snapshot for commits).
/// Bit-identical to per-slot native_qsa_indexer_append.
struct QsaIdxAppendBatchArgs {
    float* tail[kGdnMaxGroups] = {};
    float* dead[kGdnMaxGroups] = {};
    float* pooled[kGdnMaxGroups] = {};
    int32_t* block_pos[kGdnMaxGroups] = {};
    const float* tail_src[kGdnMaxGroups] = {};
    const int32_t* pos_dev[kGdnMaxGroups] = {};
    int row0[kGdnMaxGroups] = {};
    int n_rows[kGdnMaxGroups] = {};
    int max_cells[kGdnMaxGroups] = {};
    int n_groups = 0;
};
void qsa_idx_append_batch(const QsaIdxAppendBatchArgs& args, const float* raw, int pos_stride,
                          int32_t pos_base, const float* gamma, float epsilon, const QsaShapes& s,
                          const RopeScaling& scaling, void* stream);
/// Batch windows: Layer 1 PLE post-projection norms, gate, broadcast, dilated conv + residual, history advance and
/// optional history snapshot across up to kGdnMaxGroups (16) slot groups in 6 launches total (vs 7 * B + B copies).
/// `row0[gi]` is relative to the `key`/`hidden`/`value` base passed in.  Bit-identical to per-slot ple_block_projected
/// + ple_history_advance.
struct PleHistBatchArgs {
    float* hist[kGdnMaxGroups] = {};
    int row0[kGdnMaxGroups] = {};
    int n_rows[kGdnMaxGroups] = {};
    int n_groups = 0;
};
void ple_postops_batch_slots(const PleHistBatchArgs& args, float* key, float* hidden, const float* value,
                             const PleWeights& w, float* query_norm, float* gated, float* gate,
                             int n_tok, float* snap, void* stream);
void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin = 0, void* xq_out = nullptr,
                         bool state_bf16 = false, float* corr_out = nullptr);
/// The commit of `n_layers` GDN layers in two launches (engine-latency): layer i's conv history is
/// `state + i * state_stride + conv_off` and its qkv rows `qkv + i * qkv_stride`, as gdn_conv_commit; its recurrence
/// state `state + i * state_stride` over the first *n_keep rows of `h + i * h_stride` / `gate|beta + i * gb_stride`, as
/// gdn_step_norm_multi's commit (n_keep set, no outputs).  Every layer's arithmetic is the per-layer call's, so the result
/// is bitwise the loop of per-layer calls.  Returns false (nothing launched) when the per-layer commit would not take the
/// state-only kernel (SLENDER_GDN_SPLIT=1, SLENDER_GDN_COMMIT_SPLIT=0, SLENDER_DBG_GDN=1): the caller then keeps the loop.
/// When `state_bf16 == true`, `state_stride` and `conv_off` are still in 4-byte `float` units (exact for S=128).
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream,
                       bool state_bf16 = false);

/// GDN RecoverSSM zero-barrier outer-product commit (single layer, CUDA-Graph capturable).
/// Updates `state` ([128, h_v, 128], F32 or BF16 when `state_bf16 == true`) directly from the committed pre-window
/// state S_0 using the per-step vectors saved during speculative verify:
///   S <- (prod_{j=0}^{n-1} g_j) S + sum_{t=0}^{n-1} (prod_{j=t+1}^{n-1} g_j) k_t corr_t^T
/// where n = *n_acc_dev (0 <= n <= n_max). Halves commit FLOPs and eliminates intra-loop __syncthreads() and
/// full-matrix state snapshot copies.
/// - `corr`:   [T, h_v, 128] FP32 delta vectors saved during verify (`corr_out` of `gdn_step_norm_multi`)
/// - `k_norm`: [T, k_stride] FP32; token t, key head qh lives at `k_norm + t * k_stride + k_offset + qh * 128`
///             (pass `hbuf` with `k_stride = conv_channels, k_offset = 128 * h_k`, or standalone `[T, h_k, 128]`
///              with `k_stride = 128 * h_k, k_offset = 0`)
/// - `decay`:  [T, h_v] FP32; raw pre-exp log-decay `gate` when `decay_is_log == true` (g_t = exp(decay[t, h])),
///             or pre-exponentiated decay factor when `decay_is_log == false`.
void verify_gdn_recover_commit(void* state, const float* corr, const float* k_norm, int k_stride, int k_offset,
                               const float* decay, int h_k, int h_v, int n_max, const int32_t* n_acc_dev,
                               void* stream, bool state_bf16 = false, bool decay_is_log = true);

/// Batched GDN RecoverSSM commit across `n_layers` GDN layers (conv history + zero-barrier outer-product fold)
/// in 2 launches. `state_stride_bytes` and `conv_off_bytes` are in BYTES (must be multiples of 4) so F32 and BF16
/// state layouts use the exact same interface.
void verify_gdn_recover_commit_layers(void* state, int64_t state_stride_bytes, int64_t conv_off_bytes,
                                      const float* qkv, int64_t qkv_stride,
                                      const float* corr, int64_t corr_stride,
                                      const float* k_norm, int64_t k_layer_stride, int k_row_stride, int k_offset,
                                      const float* decay, int64_t decay_stride,
                                      int conv_channels, int h_k, int h_v, int n_max, int n_layers,
                                      const int32_t* n_acc_dev, void* stream,
                                      bool state_bf16 = false, bool decay_is_log = true);
/// (xq_out, S26 SLENDER_QFUSE: also write the q8_1 image of output rows [t_out_begin, n_tok) there - the bytes
/// native_quantize_q8_1(y + t_out_begin * value_dim, xq_out, value_dim, n_tok - t_out_begin) would write.)
/// Spin until *flag >= value (a mapped host flag).  The value is fixed at capture, so several rings can be
/// outstanding at once (the split verify window keeps two).
void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream);
/// wait_flag_ge and copy_i32_from_mapped in ONE launch (143-amdk): thread 0 spins on *flag >= value, the block then
/// copies dst[0, n) = src[0, n) (mapped host memory, volatile reads).  One kernel node fewer per layer: a dependent
/// kernel costs ~2.4 us on a gfx1201 graph whatever it does.  n <= 128 * k for any k (a strided loop).
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream, unsigned long long* t_out = nullptr);

/// Layer split, overlapped hand-off (SLENDER_SPLIT_OVERLAP): dst (mapped) = [a (na) | b (nb) | c (nc)] with volatile
/// stores, then the LAST block to finish raises *flag = 1 (mapped) after a system fence, so the next stage's GPU can
/// start (wait_flag_ge(flag, 1)) without the host syncing this stage first.  `counter` is one device word, 0 between
/// calls (the last block resets it).  Volatile because on RDNA a plain store to mapped memory can sit in the L2.
/// `drop` (mapped, may be null): a test hook - nonzero leaves the flag down, as if the publish were lost.
void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop = nullptr);
/// The reading stage's hand-off wait, bounded: spin until *flag >= value, or after timeout_ns (0: no bound) set
/// *err = 1 (mapped) and return, so the window's graph completes and the host fails the window cleanly.
void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream);
/// wait_flag_ge, also writing the GPU's clock (ns, gpu_stamp's) as the kernel starts into *t_in and as it returns
/// into *t_out (either may be null): the verify window's PCIe-share balance, at no extra launch.
void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream);
/// the GPU's %globaltimer (ns) into buf[i] (a one-thread kernel: the verify window's stage profiler).  Inside a PDL
/// stretch (pdl.hpp) the stamp passes the early launch on, so a profiled window keeps the chain it measures.
void gpu_stamp(unsigned long long* buf, int i, void* stream);
/// an empty one-thread kernel (a graph node that does nothing: SLENDER_DUMMY_NODES measures what a node costs in a window)
void gpu_noop(void* stream);
/// dst[r][0, w) = src[r][0, w) for `rows` rows of source stride `src_w` floats (the query half of each q/gate head
/// pair): the strided device-to-device cudaMemcpy2DAsync as a kernel, so the window's chain stays kernel to kernel.
/// w and src_w multiples of 4 floats, both pointers 16-byte aligned.
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream);

// ---- perf-review E-6: a layer whose routed experts are all in VRAM needs nothing from the host
/// One group's plan, built on the device when every routed expert of its n*k entries is resident: the host pool's
/// layout (counts | start | dst | tok | pad | ptr | ptr2 | start2, `capx` entries) and order (distinct experts in
/// routing order, their entries ascending), no PCIe groups.  *skip = ring when it did, else 0.
/// #871: without `skip` (the all-resident graph) an entry whose expert is not in VRAM cannot be planned: the plan is
/// left empty and *plan_err (mapped host memory) is set to 1, so the host sees it instead of running a stale plan.
void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err = nullptr);
/// Fused router top-8 (256 experts) + all-resident plan in a single launch (n_tok in 1..8); CUDA sm_70+ only.
/// `route_and_plan_256x8_supported()` says whether the device takes it (false on HIP and on Pascal).
bool route_and_plan_256x8_supported();
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err = nullptr);
/// wait_flag_ge that also returns when *skip == value (device memory).
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream);
/// copy_i32_from_mapped unless *skip == value.
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream);
/// copy_from_mapped, or zeros when *skip == value (n a multiple of 4, 16-byte aligned).
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream);

/// Rows of the S2/S4/S8 embedding for T token ids read from DEVICE memory; out (T, n).  Bitwise `embedding_gather`.
void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream);
/// R[t][c][:] = x[t][:] for the hc streams.
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
/// out[:n_embd] = the mean of the hc streams of ONE row R[hc][n_embd] (the DFlash2 drafter's target features; only the
/// SLENDER_TAP_FILE hook calls it).
void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream);
/// SLENDER_ROUTE_STATS only: acc[r] += the number of ids of row r (k per row, n rows <= 8) that no earlier row of the window holds
/// (duplicates inside a row count once).
void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream);
/// dst[:n] = src[(*index) * stride + :n]  (index read from device memory; a negative index copies nothing).
void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream);

/// Plan v0.3 P6: copy *n (device memory) blobs of `blob_bytes` from mapped host memory (src[k], device aliases)
/// into dst + k * blob_bytes with coalesced 16-byte loads - the PCIe share of a layer's missed experts, staged
/// into VRAM before the grouped expert kernel reads them.  Launched for a capacity of `cap` blobs.
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream);
/// The same with `dst2` (device memory, may be null): blob k goes to dst2[k] instead where that is not 0
/// (SLENDER_ADAPT_FETCH: a VRAM cache slot).  Optional `bytes_per` (device memory, may be null) copies exact per-blob
/// byte counts (mixed per-expert quant) while keeping `blob_bytes` as the staging slot stride.
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream, const unsigned long long* dst2, const uint32_t* bytes_per = nullptr);
/// Queue 9.1 (SLENDER_PCIE_OVERLAP): narrow-grid variant of fetch_blobs launching `grid_blocks` blocks of 256 threads
/// on a side stream so PCIe blob staging overlaps with VRAM grouped experts without saturating all SMs.
/// Optional `unify_*` pointers fuse pointer rebasing + append onto the routed VRAM hit list directly inside
/// `fetch_blobs_narrow` (zero separate `rebase_ptrs` launch!).
/// Optional `rebase_ptr` + `done_cnt` (device u32 initialized to 0) fuse in-place `p_ptr2` rebasing from the last
/// finishing block when `!unified_moe` (zero separate `rebase_ptrs` launch, zero race!).
void fetch_blobs_narrow(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                        int grid_blocks, void* stream, const unsigned long long* dst2 = nullptr,
                        const uint32_t* bytes_per = nullptr,
                        unsigned long long* unify_ptr = nullptr, int32_t* unify_start = nullptr,
                        int32_t* unify_counts = nullptr, const int32_t* unify_start2 = nullptr,
                        unsigned long long* rebase_ptr = nullptr, uint32_t* done_cnt = nullptr);
/// S04: Fused lookahead-match + narrow-grid PCIe/D2D blob fetch + unified append (or last-block in-place rebase)
/// in ONE launch! Eliminates separate `lookahead_match` + `rebase_ptrs` launches and exits immediately when `*p_n2 <= 0`.
void fetch_blobs_lookahead_unified(const unsigned long long* p_ptr2, const unsigned long long* p_dst2,
                                   const int32_t* p_n2, const unsigned long long* la_src, const int32_t* la_n,
                                   const uint8_t* la_stage, uint8_t* stage, int64_t blob_bytes,
                                   int staging_cap, int la_cap, int grid_blocks,
                                   const uint32_t* p_bytes2, unsigned long long* la_stats,
                                   unsigned long long* unify_ptr, int32_t* unify_start,
                                   int32_t* unify_counts, const int32_t* unify_start2,
                                   const int32_t* la_cap_dev, void* stream,
                                   unsigned long long* rebase_ptr = nullptr, uint32_t* done_cnt = nullptr);
/// Queue 9.4 (SLENDER_GPU_HIT_PLAN): 1-block GPU-side partial-hit planner. Reads routed `ids[0..n_entries)` and
/// `res_layer`, emitting ONLY resident hits (`slot >= 0`, deduped in first-occurrence routing order) into `hit_plan`
/// without aborting on misses and without waiting on the host pool.
void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                        int32_t* hit_plan, long long capx, void* stream);
/// Queue 9.2 + Wave 2D (SLENDER_EXPERT_LOOKAHEAD): 1-block GPU-side lookahead predictor. Computes router dot products
/// `x @ w_router_next^T` (w_dtype: 0=BF16, 1=F32, 2=F16) for `n_tok <= 8`, performs exact per-token Top-`k_eff` voting
/// over all experts (for `n_expert <= 512`, with fallback for `n_expert > 512`), filters to non-resident pinned experts
/// (`res_next[e] < 0 && host_ptrs_next[e] != 0`) with at least `min_votes` votes, scales cap by `pcie_num_hint` (/256),
/// and emits up to `eff_cap` UVA pointers into `la_src[0..*la_n)`. Optional `la_stats` accumulates `[0] = precopied`.
void lookahead_plan(const float* x, const void* w_router_next, int w_dtype, const int32_t* res_next,
                    const unsigned long long* host_ptrs_next, int n_tok, int n_embd, int n_expert,
                    int k_eff, int cap, int pcie_num_hint, int min_votes,
                    float* la_logits, unsigned long long* la_src, int32_t* la_n,
                    unsigned long long* la_stats, void* stream,
                    const uint8_t* expert_tier_next = nullptr, const uint32_t* tier_bytes_next = nullptr,
                    uint32_t* la_bytes = nullptr, const int32_t* la_cap_dev = nullptr);
/// Queue 9.2 + Wave 2D (SLENDER_EXPERT_LOOKAHEAD): match layer's PCIe miss UVA pointers `p_ptr2[0..*p_n2)` against
/// pre-copied `la_src[0..*la_n)`. Exact UVA pointer matches rewrite `p_ptr2[i]` straight to `la_stage + s * blob_bytes`
/// when `p_dst2[i] == 0` (zero copy), or enqueue a VRAM D2D copy (`la_stage + s * blob_bytes -> p_dst2[i]`) when
/// `ADAPT_FETCH` admits into a cache slot; misses compact into `fetch_src_tmp` / `fetch_dst_tmp` (`[0..*fetch_n_tmp)`).
/// Optional `p_bytes2`/`fetch_bytes_tmp` propagate exact per-blob byte counts for mixed-expert packs.
/// Optional `unify_ptr`/`unify_start`/`unify_counts`/`unify_start2` append PCIe groups directly onto the routed
/// VRAM hit pointer list (`unify_ptr[0..n_hit+n_pcie)`) for unified single-launch MoE dispatch.
/// Optional `la_stats` accumulates `[1] = hits, [2] = actual_pcie, [3] = d2d_admits`.
void lookahead_match(unsigned long long* p_ptr2, const unsigned long long* p_dst2, const int32_t* p_n2,
                     const unsigned long long* la_src, const int32_t* la_n, const uint8_t* la_stage,
                     uint8_t* stage, int64_t blob_bytes, int staging_cap, int la_cap,
                     unsigned long long* fetch_src_tmp, unsigned long long* fetch_dst_tmp,
                     int32_t* fetch_n_tmp, unsigned long long* la_stats, void* stream,
                     const uint32_t* p_bytes2 = nullptr, uint32_t* fetch_bytes_tmp = nullptr,
                     unsigned long long* unify_ptr = nullptr, int32_t* unify_start = nullptr,
                     int32_t* unify_counts = nullptr, const int32_t* unify_start2 = nullptr);
/// Queue 9.5 (SLENDER_ZERO_DOORBELL): 1-block all-GPU device-paged planner. Splits routed `ids[0..n_entries)` into
/// resident hits (`p_ptr`/`p_start`/`counts[0]`) and pinned misses (`p_ptr2`/`p_start2`/`counts[2]`). When EVERY miss
/// is pinned (`host_ptrs_layer[e] != 0`) and unique misses <= `staging_cap`, sets `*skip = ring` and `counts[1] = n_entries`;
/// otherwise sets `*skip = 0` so the graph seamlessly falls back to the host doorbell.
/// Optional `expert_tier`/`tier_bytes`/`bytes2` populate per-miss exact byte sizes for mixed-expert packs.
void device_paged_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer,
                       const unsigned long long* host_ptrs_layer, int n_expert, const uint8_t* cache_base,
                       const unsigned long long* slot_off, long long blob, int32_t* plan, long long capx,
                       int staging_cap, uint32_t* skip, uint32_t ring, void* stream,
                       const uint8_t* expert_tier = nullptr, const uint32_t* tier_bytes = nullptr,
                       uint32_t* bytes2 = nullptr);
/// Queue 9.5 (SLENDER_ZERO_DOORBELL): doorbell publish paired with `device_paged_plan`. When `*skip == ring`, skips
/// copying `x`/`ids` over PCIe, marks `gpu_handled[ring - 1] = 1` (mapped host), and raises `*d_seq = ring`; otherwise
/// copies `x` and `ids`, marks `gpu_handled[ring - 1] = 0`, and raises `*d_seq = ring`.
void doorbell_publish_skip(const float* x, const int32_t* ids, int64_t n, int64_t k, float* x_out, int32_t* ids_out,
                           uint32_t* d_seq, const uint32_t* skip, uint32_t* gpu_handled, uint32_t ring, void* stream);
/// Queue 9.5 (SLENDER_ZERO_DOORBELL): when `*skip == value`, zeroes all `rows` of `dst` in VRAM (zero PCIe traffic);
/// otherwise zeroes the GPU-computed rows listed in `hit_rows[0..*n_hits)` and copies only CPU rows from mapped `src`.
void copy_rows_or_zero_from_mapped(float* dst, const float* src, int64_t rows, int64_t width,
                                   const int32_t* hit_rows, const int32_t* n_hits,
                                   const uint32_t* skip, uint32_t value, void* stream);
/// table[pairs[2k]] = pairs[2k + 1] for k < n, `pairs` in mapped host memory: a residency table's changed entries,
/// stream-ordered before the window that reads it, without the copy engine (where the tier's swaps may queue).
void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream);
/// table[idx[k]] = vals[k] for k < n, `idx`/`vals` in mapped host memory: stream-ordered dynamic UVA pointer patches.
void u64_patch(unsigned long long* table, const int32_t* idx, const unsigned long long* vals, int n, void* stream);
/// ptr[k] = base + k * blob_bytes for k < *n (the staged copies `fetch_blobs` made).
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream);
/// The same, or dst2[k] where `dst2` (may be null) is not 0 (fetch_blobs' second target).
/// Optional `unify_*` pointers append PCIe groups directly onto the routed VRAM hit pointer list
/// (`unify_ptr[0..n_hit+n_pcie)`) for unified single-launch MoE dispatch.
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2,
                 unsigned long long* unify_ptr = nullptr, int32_t* unify_start = nullptr,
                 int32_t* unify_counts = nullptr, const int32_t* unify_start2 = nullptr);

// ---- the MTP draft layer (src/core/mtp.cpp)
/// R[t][c][:] = h[t][c][:] + e[t][:]  (the embedding branch added to every stream).
void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
/// Every routed expert is resident (slot = expert id): slot[i] = ids[i], dst[i] = i, *count = n.
void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream);
/// The draft chain's next input: R_dst[:] = R_src[row] (skipped when R_dst == nullptr), tok_dst[0] = tok (skipped
/// when tok_dst == nullptr), out[j] = tok, with row = *row_dev (device memory).  `out` may be mapped host memory.
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs = nullptr,
                float* out_p = nullptr);
/// Extended overload (separate from the 11-arg form so SYCL/Metal keep their stub): optional `dvocab_map` lookup
/// (`tok = dvocab_map[ids[row]]`, folding `map_ids` into `mtp_select`), and optional CUDA >= 12.4 conditional graph
/// handle (`cond_handle != 0 && min_p_dev != nullptr` sets `cond_handle` to 1 iff `*min_p_dev <= 0 || probs[row] >= *min_p_dev`).
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p,
                const int32_t* dvocab_map, unsigned long long cond_handle = 0, const float* min_p_dev = nullptr);
/// --pipeline-windows, the drafter's chain teacher forced: `*tok = force[j]` when force[j] >= 0 (`force` is mapped
/// host memory, read when the kernel runs), else `*tok` is left as it is.
void force_token(int32_t* tok, const int32_t* force, int j, void* stream);
/// Row *row_dev of a, b and c (a_n, b_n, c_n floats a row) copied to their row 0 (the draft layer's rest runs on
/// row 0).  Graph-capturable: the row is read on the device.
void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream);
/// dst row i = src row ids[i] (row_bytes each, multiple of 16), for n rows.
void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream);
/// ids[t] = table[ids[t]] for n entries (a subset index back to a token id).
void map_ids(int32_t* ids, const int32_t* table, int n, void* stream);
/// probs[t] = softmax(logits[t])[ids[t]] for n_rows rows of n_vocab (the probability of each row's argmax).
void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream);
/// out[t] = the argmax of row t (n floats a row; ties to the lowest index, NaN never picked, 0 when no value is above
/// -inf): bitwise sample_tokens' greedy pick.  Up to 128 blocks a row scan slices of it, the row's last block merges
/// their picks.  `scratch`: argmax_rows_scratch_bytes(n_rows), zero before the first launch (each launch leaves it
/// so).  Graph-capturable.
uint64_t argmax_rows_scratch_bytes(int n_rows);
void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream);
/// row_top_prob over 8 blocks a row, each computing 4 of its 32 warps' sums, the row's last block adding the 32 in
/// order: bitwise row_top_prob.  `scratch`: row_top_prob_scratch_bytes(n_rows), zero before the first launch.
uint64_t row_top_prob_scratch_bytes(int n_rows);
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream);
/// #879 guard: flags[t * kNonfiniteBlocks + b] = 1 when slice b of row t (n floats a row) holds a NaN or an infinity,
/// else 0, for n_rows rows.  Every word is written on every launch (nothing to clear between windows), so `flags` can
/// be mapped host memory read after the window's own sync.  Graph-capturable; CUDA and HIP.
inline constexpr int kNonfiniteBlocks = 16;
void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream);
/// True where row_top_prob_split runs as its own kernel (CUDA; AMD keeps the one-block row_top_prob, so it calls
/// that).  SLENDER_MULTI_BLOCK_ARGMAX=0: off.
bool multi_block_head_ops();
/// True where the verify head's and the draft's greedy pick should be argmax_rows: sm_80 to sm_89 (the one-block
/// kernel is slow there; sm_90+ has sample_tokens' cluster kernel, other cards keep sample_tokens).
bool argmax_rows_wanted();
/// Dense-attention step records for `n` cells: [cell, cell+1, (cell+1)/4, cell+1] from cells[i] (device memory).
void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream);
/// A sliding attention window: for `n` step records (kStepCount ints each, n_kv at [1]) the selection becomes the
/// last `window` cells: ids[q * ids_stride + j] = max(0, n_kv - window) + j and the record's width = the count.
void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream);
/// window_ids whose window starts no lower than the cell `*floor_cell` (device-visible memory, read when the kernel
/// runs; KVA: the first draft cell built from a real row).  `window` may be INT_MAX for "every cell".  A floor of 0
/// selects exactly what window_ids selects.  CUDA / HIP only.
void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                      void* stream);

// ---- Wave-2 Pillar S07: Fused 1-Kernel 256-CTA GDN Core (L2::evict_last) + Fused 1-Kernel 128-CTA Router ----

/// S07: True when the 256-CTA (h_v * 8) fused 1-kernel GDN core (conv1d + SiLU + L2 norm + alpha/beta + exact
/// exp(double) decay + L2::evict_last state recurrence + gated RMS norm + optional Q8_1 quantize) is supported
/// and enabled on the current CUDA sm_80+ device (SLENDER_GDN_CORE_FUSED=1 default ON, =0 disables for A/B).
bool gdn_core_fused_supported(int h_k, int h_v, int n_embd, int n_tok);

/// S07: Fused 1-kernel 256-CTA (h_v * 8 CTAs, 128 threads/CTA, STACK:0) GDN decode core.
/// Replaces `gdn_conv_ab_multi` + `gdn_step_norm_multi` in ONE launch, supporting BOTH BF16 (`state_bf16 == true`)
/// and FP32 (`state_bf16 == false`) recurrent states with `L2::evict_last` cache persistence on sm_80+.
/// - `commit == true` (T == 1 self-commit): updates `conv_hist` and `state` in-place (race-free arrival counters).
/// - `commit == false` (speculative T = 1..8): keeps `conv_hist` and `state` read-only and populates non-null
///   `h_out`, `gate_out`, `beta_out` for deferred `gdn_commit_layers`.
void gdn_core_fused(void* state, float* conv_hist, const float* qkv, const float* conv_w,
                    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                    const float* dt, const float* ssm_a, const float* z, const float* gamma,
                    float eps, float* y, void* xq_out,
                    float* h_out, float* gate_out, float* beta_out,
                    int n_embd, int conv_channels, int h_k, int h_v, int n_tok,
                    bool commit, bool state_bf16, void* stream);

/// S07: Mode for the 1-launch 128-CTA fused cooperative router (`router_route_fused`).
enum class RouterFusedMode : int {
    kTopkOnly = 0,         ///< BF16/FP32 GEMV (+ optional sh_g) + exact softmax-before-top-K (ids, weights)
    kAllResidentPlan = 1,  ///< + exact all-resident grouped plan (replaces mmvf + native_router_topk_plan)
    kDoorbellHitPlan = 2,  ///< + exact conditional float4 doorbell + hit_pl (replaces mmvf + native_router_topk_doorbell_hitplan)
};

/// S07: True when the 1-launch 128-CTA fused cooperative router is supported and enabled for (n_in, n_expert, k, n_tok)
/// on the current CUDA sm_80+ device (SLENDER_ROUTER_FUSED=1 default ON, =0 disables for A/B).
bool router_fused_supported(int n_in, int n_expert, int k, int n_tok);

/// S07: Fused 1-kernel 128-CTA (n_expert / 2 CTAs, 256 threads/CTA, STACK:0) cooperative router:
/// BF16 (or FP32 when `w_is_bf16 == false`) GEMV with `L2::evict_first` weights + optional shared-expert gate row
/// (`w_sgi -> sh_g_out`) + 0-ULP exact softmax-before-top-K (`ids`, `weights`) + optional all-resident plan
/// (`kAllResidentPlan`) or conditional float4 doorbell + partial-hit plan (`kDoorbellHitPlan`), ALL in 1 launch.
void router_route_fused(const float* x, const void* w_router, bool w_is_bf16,
                        const void* w_sgi, float* sh_g_out,
                        float* logits, int32_t* ids, float* weights,
                        int n_in, int n_expert, int k, int n_tok,
                        RouterFusedMode mode,
                        const int32_t* res_layer, const uint8_t* cache_base,
                        const unsigned long long* slot_off, long long blob,
                        int32_t* plan_or_hit_pl, long long capx,
                        uint32_t* plan_err,
                        float* x_out, int32_t* ids_out, uint32_t* d_seq, uint32_t ring,
                        uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl,
                        void* stream);

}  // namespace slender::kernels

// include/slender/core/mtp.hpp - plan v0.3 P6: the MTP draft layer on the GPU.
//
// The model ships one multi-token-prediction layer (vLLM 0.30.0 `qwen4_exp` MTP; transcribed and validated in
// `tools/mtp_probe.py`, where it accepts 0.89 / 0.86 / 0.85 of greedy drafts at steps 1-3).  Cell i of its
// sequence pairs the main model's final multi-stream residual at position i with the token at position i+1, at
// rope position i (vLLM's convention); its output predicts the token at position i+2, and its own residual feeds
// the next draft step.
//
//   e = fc_embedding(rms(embed(tok)) * (1+w))           h = fc_hidden per stream(rms_10240(R) * (1+w))
//   R = h + e  ->  attention hyper-connection  ->  QSA attention (own K/V)  ->  MLP hyper-connection  ->
//   MoE (512 experts, top-10, shared expert)  ->  R += y * 2 sigmoid(inject / hc)  ->  final mixer  ->  head
//
// Runtime choices, each a trade of exactness for simplicity that only affects DRAFT quality, never the output
// (the verify window decides every emitted token):
//   * the large projections run as Q8_0 through the multi-column MMVQ (`tools/mtp_rt.py` quantizes them);
//   * the attention is DENSE over every cell the layer has seen - identical to the model's sparse selection
//     below 2,051 cells - so speculative cells (draft steps, rejected window rows) never touch indexer state and
//     are simply overwritten when their positions are processed again;
//   * all 512 routed experts live in VRAM (708 MB) and run through the grouped hit kernels.
#pragma once
#include "slender/kernels/iq_kernels.hpp"

#include "slender/core/layer.hpp"
#include "slender/core/pinned_ring.hpp"
#include "slender/core/session.hpp"
#include "slender/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace slender::kernels {
#if !defined(SLENDER_GPU_METAL)
/// Mapped 2-bit proxy screener for MTP's pruned Q8_0 draft head (implemented in verify_kernels.cu).
/// Stores only a 2.5 bit/weight 2-bit proxy of the subset rows (+ dynamic OOV tail) and rescores Stage-2
/// candidates directly against the main Q8_0 head (standard GGUF Q8_0 or 4+2+2 in-place bit-plane layout).
bool mtp_screen_supported(int n_in) noexcept;
size_t mtp_screen_bytes(int n_in, int64_t n_rows);
size_t mtp_screen_scratch_bytes(int64_t n_rows);
void mtp_screen_pack_mapped(const void* head_weights, const int32_t* idx_map, int64_t row0, int64_t n_pack,
                            int64_t n_rows_total, int n_in, int64_t n_vocab, bool bp_inplace, void* screen,
                            void* stream);
void mtp_screen_top1_mapped(const void* screen, const void* head_weights, const void* x_q8_1, int n_in,
                            int64_t n_rows, int64_t n_vocab, int k_cand, const int32_t* idx_map,
                            bool bp_inplace, bool map_out, void* scratch, int32_t* out_tok, float* out_prob,
                            void* stream);
#endif
}  // namespace slender::kernels

namespace slender::core {

class NativeHead;

class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    /// Loads `rt_dir` (from tools/mtp_rt.py) and allocates the layer's K/V and buffers for up to `max_t` rows.
    /// Call before the VRAM expert tier is sized: this takes ~0.9 GB.
    bool load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
              int64_t window = 32768, const MtpDrafter* shared = nullptr);
    /// The prompt's length: prefill() skips the cells the attention window can never reach again.
    void set_prompt_len(int64_t n) { prompt_len_ = n; }
    /// SLENDER_ROUTE_RESIDENT_MTP=1 (EXPERIMENTAL, opt-in, changes the output): the draft layer's router is biased like
    /// the verifier's SLENDER_ROUTE_RESIDENT, with `res_row` (a device residency row of 512 experts: slot or -1) as the
    /// table.  nullptr switches it off.
    void set_route_resident(const int32_t* res_row, float margin, int lo, int hi) {
        rr_res_ = res_row; rr_margin_ = margin; rr_lo_ = lo; rr_hi_ = hi;
    }
    /// At most this many drafts per round (below max_t - 1): a window longer than the MTP's comes from elsewhere.
    void set_max_drafts(int k) { max_drafts_ = k; }
    /// --mtp-hnorm stream (opt-in; before the first draft or prefill): pre_fc_norm_hidden normalizes each
    /// hyper-connection stream on its own, as llama.cpp's qwen4exp MTP graph does, instead of one RMS over all four.
    void set_hnorm_per_stream(bool on) { hnorm_stream_ = on; }
    bool hnorm_per_stream() const { return hnorm_stream_; }
    /// --mtp-q4 (opt-in; before load): the draft layer's Q8_0 projections and its draft head run from 4-bit (Q4_0)
    /// copies made at load/bind - fewer bytes per draft step; drafts only, the verify window decides every token.
    /// (The prompt path's batched K/V pass keeps the Q8_0 originals.)
    void set_q4(bool proj, bool head) { q4_ = proj; q4_head_ = head; }
    /// --mtp-draft-vocab FILE|SHORTHAND (opt-in; before bind): the draft head's token subset from FILE, a shorthand
    /// ("en", "cjk", "cyrillic", "fr"), or "full"/"none" for the full main head (default: rt/draft_vocab.bin or
    /// auto-discovered for GGUF --mtp)
    void set_draft_vocab(const std::string& path) { dvocab_path_ = path; }
    /// DFlash2 shares this drafter's gathered draft-head subset when it is the very same bytes (DF-05): the rows of the main head's vocabulary
    /// subset in the main head's own layout, on `dev`, gathered from `vocab_path`.  False (and the DFlash2 gathers its own) for a Q4_0 copy
    /// (--mtp-q4 head), a repacked Q6_K / Q8_0 subset, a head on another card, another vocabulary file or no subset at all.
    /// The drafter keeps the ownership: it outlives DFlash2 (the fallback), and the rows are never written after bind.
    struct DraftHeadView { const uint8_t* rows = nullptr; const int32_t* vocab_dev = nullptr; const std::vector<int32_t>* vocab_host = nullptr; int64_t n = 0; int type = -1; };
    bool draft_head_view(const NativeHead* head, const std::string& vocab_path, DraftHeadView& out) const;
    /// SLENDER_MTP_TOP2=1 (diagnostic): draft j's runner-up token in the last draft() (-1 = unknown)
    static bool top2_env();
    int32_t top2(int j) const { return j >= 0 && j < (int) top2_.size() ? top2_[(size_t) j] : -1; }
    int max_t() const { return max_t_; }
    uint64_t vram_bytes() const { return vram_; }
    /// The VRAM held by this drafter's own draft head (`dhead_` or `dscreen_`), in bytes (0 if unowned or using the main head directly).
    uint64_t draft_head_bytes() const { return owns_draft_head_ ? (dhead_bytes_ + dscreen_bytes_) : 0; }

    /// THE PROMPT ROOM (SLENDER_MTP_ROOM_MIN).  The layer's 512 routed experts (708 MB) are read by the DECODE alone:
    /// `record_rest` is their only reader, and every prompt pass - the capture's K/V (record_front) and the prompt
    /// path's Prefill::draft_kv - touches the dense tensors and the K/V state instead.  So a long prompt may take
    /// their bytes: the prompt path's ring is pointed AT this block (Prefill::set_ring_room_base), and every expert
    /// blob it stages overwrites an expert.  `experts_lend` copies the block into pinned host memory first (taken
    /// once, so the `experts_reclaim` after the prompt is a DMA and not another read of experts.bin); `reclaim`
    /// copies it back IN PLACE.
    /// THE BLOCK IS NEVER FREED, NEVER REALLOCATED AND NEVER MOVES: the round and step graphs were captured with its
    /// address as the MoE kernel's argument, and lending it in place is what keeps them valid - nothing is dropped
    /// and no round pays a re-capture.
    /// While the experts are lent no decode pass may run: `draft`, `draft_first`, `chain_launch` and `record_rest`
    /// refuse (with `err`), rather than read the prompt's staged bytes as experts.
    uint64_t experts_bytes() const;    ///< 0: this drafter does not own the experts (shared weights: --batch-mtp)
    void* experts_base() const { return experts_; }   ///< the bytes the room's slots are carved from
    bool experts_resident() const { return experts_ != nullptr && !experts_lent_; }
    bool experts_lend(std::string& err);      ///< snapshot to pinned host (the block stays in place)
    bool experts_reclaim(std::string& err);   ///< the snapshot back into the block, at the address it never left

    /// The draft layer's K/V state (read-only: --serve's SLENDER_STATE_HASH check hashes it)
    const QsaState& kv_state() const {
        if (cs_busy_ && cs_) {
            (void) cudaStreamSynchronize(cs_);
            cs_busy_ = false;
        }
        return st_;
    }
    /// KV streaming: refill the ring of the drafter's window from its host copy for a sequence that continues at
    /// `upto` (a conversation-cache resume). No-op unless the drafter's K/V is a ring.
    void kv_restore(int64_t upto);
    /// The VRAM bind() will allocate for a native head of `head_row_bytes` per vocabulary row: the draft logits and
    /// the draft head over the resolved draft vocabulary subset (or full Q4_0 head when --mtp-q4 head is set).
    /// The expert cache is sized before bind(), so it reserves this.
    uint64_t bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const;
    /// The main model's embedding and head, and the verify window's final residuals (T rows, hc*n_embd each).
    bool bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
              const MtpDrafter* shared = nullptr);
    void set_window_R(const float* window_R) { window_R_ = window_R; }

    /// Prompt cells [cell0, cell0 + n): residual rows `R_rows` (device, hc*n_embd each) and `next_tokens` (host,
    /// the token at position cell+1).  Runs in batches of up to max_t rows.  `sync` false: returns without waiting
    /// for the drafter's stream (the caller orders on it: `stream()`).
    bool prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                 bool sync = true);
    /// --pipeline-windows: capture the prefill graphs and size its input records for windows of up to max_t rows now,
    /// so a later prefill(sync = false) of a window neither captures nor allocates (both wait for the device).
    bool prepare_prefill(std::string& err);
    /// A prompt read beside running batch windows (SLENDER_PIPED_CONCURRENT): the prompt pass's graphs captured and its
    /// input records sized for chunks of up to n rows now, with nothing in flight.  On the read's thread a capture or
    /// a free waits for the device, whose windows wait for the main thread's doorbell service (#31).
    bool reserve_prefill(int64_t n, std::string& err);
    cudaStream_t stream() const { return cs_; }

    /// Successful producer result, including a generated row that failed admission.
    /// budget is the actual producer max_steps; failure/entry resets both fields.
    /// With result supplied, n_drafts (if supplied too) is also reset on entry.
    struct DraftResult { int generated = 0; int budget = 0; };

    /// One round: catch-up over T cells from `p` (rows = the window's final residuals, `tokens` = the window's
    /// argmaxes: row t pairs R_{p+t} with the token at p+t+1), then the draft chain from row `a` (the last
    /// accepted row) for T-1 drafts at cells p+a+1 ...  `drafts` gets T-1 tokens.
    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
               float* probs = nullptr, float min_p = 0.0f, int* n_drafts = nullptr, DraftResult* result = nullptr);

    /// --lookup-max-t: draft() for a window of up to kVerifyLongT rows (T may pass max_t()).  When the last accepted
    /// row is past max_t() rows, rows 0..a-1 are caught up as prefill() does and row a runs as a one-row round, so the
    /// drafter's K/V holds every accepted cell and its graphs keep max_t() rows.
    bool draft_long(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                    float* probs = nullptr, float min_p = 0.0f, int* n_drafts = nullptr, DraftResult* result = nullptr);

    /// The first round: one cell (`cell`) from `R_row` (device) and `token` -> T-1 drafts.
    /// SLENDER_SPEC_COST: called after each draft step with (index, probability) instead of the `min_p` test; false ends the chain.
    /// Also called once for the last step of a chain that reached its length (so the rule sees every draft). Empty: min_p decides.
    void set_chain_rule(std::function<bool(int, float)> f) { chain_rule_ = std::move(f); }

    bool draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                     float* probs = nullptr, float min_p = 0.0f, int* n_drafts = nullptr, DraftResult* result = nullptr);

    /// Item D4 (--batch-mtp): register the per-slot drafters (each owning its private QsaState KV cache and
    /// sharing weights with this primary drafter) so draft_batch() can resolve slot_ids[i] -> per-slot KV cache.
    void set_batch_slots(MtpDrafter* const* slots, int n_slots);

    /// Item D4: draft 1 token for `n_slots` concurrent batch slots in ONE batched pass (chunked by up to 8 rows),
    /// batching fc_embedding, fc_hidden, qkv, wo, shared_expert, router, grouped MoE, final mixer, and lm_head
    /// across `n_slots` columns instead of `n_slots` serial calls while reading/writing each slot's own KV cache.
    bool draft_batch(int n_slots, const int* slot_ids, const int32_t* last_tokens,
                     const float* const* last_R_dev, const int64_t* pos, int32_t* out_drafts,
                     std::string& err, float* out_probs = nullptr);

    /// Convenience wrapper for --batch-mtp windows where slots have 1 row (rejected/first) or >=2 rows (accepted:
    /// leading rows caught up into K/V in a batched front pass, then the final row drafted via draft_batch()).
    struct BatchDraftSlot {
        int slot_id = 0;
        const float* R_rows = nullptr;    ///< device pointer to `n_rows` contiguous [hc * n_embd] rows
        const int32_t* tokens = nullptr;  ///< host pointer to `n_rows` tokens
        int64_t pos0 = 0;                 ///< KV cell / RoPE position of row 0
        int n_rows = 1;                   ///< 1 or more rows; rows 0..n_rows-2 caught up, row n_rows-1 drafted
    };
    bool draft_batch_windows(const BatchDraftSlot* slots, int n_slots, int32_t* out_drafts,
                             std::string& err, float* out_probs = nullptr);

    /// Item D5: optional lightweight per-draft-step speculative PLE / NVMe Engram prefetch callback invoked right
    /// after the anchor token and each drafted token k is sampled inside draft() / draft_long() / draft_batch(),
    /// overlapping background NVMe prefetching for token k with GPU drafting of token k+1.
    void set_ple_prefetch(std::function<void(int32_t tok)> fn) { ple_prefetch_cb_ = std::move(fn); }

    /// Item D5: dynamic OOV conversation-token draft vocabulary support (gated by SLENDER_MTP_DYNAMIC_VOCAB,
    /// default 1 when a pruned draft vocabulary such as draft_vocab_en.bin is active).
    /// Reserves up to kMaxDynamicVocab = 512 dynamic tail rows in the draft head at bind() time so CUDA graphs
    /// never need re-capture.
    static constexpr int kMaxDynamicVocab = 512;
    /// Track prompt/conversation tokens absent from the base draft vocab and stage up to kMaxDynamicVocab frequent
    /// OOV rows into the draft head's dynamic tail slice before the next draft.
    void note_context_tokens(const int32_t* tokens, int n);
    /// Reset dynamic OOV tail slots between independent conversations/requests.
    void reset_context_tokens();
    /// Currently tracked dynamic OOV tokens (insertion order, size <= kMaxDynamicVocab).
    const std::vector<int32_t>& extra_oov_tokens() const { return dyn_oov_tokens_; }
    /// Dynamic tail capacity active on this drafter's draft head (0 if full head or disabled).
    int dynamic_vocab_capacity() const { return (int) n_dvocab_cap_; }

    /// COUPLED DRAFT SAMPLING (core/coupled_draft.hpp; SLENDER_SPEC_COUPLED=1, set up by bind()): the request's
    /// sampling.  A sampled request (temperature > 0, not greedy) then drafts by SAMPLING with the target's chain and
    /// the target's Philox draw for the verifying row, and `probs` is the draft's probability under that chain; a
    /// greedy one keeps the argmax drafts and their graphs.  A no-op when the switch is off.
    void set_draft_sampling(const slender::kernels::SamplerParams& sp);
    /// Coupled mode with penalties: the history the next draft() chain starts from - what the session holds after the
    /// window's commit (`tail`) and the window's pick at its last accepted row (`next`, the next window's row 0).
    void set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next);
    void set_ple_session(SessionState* s) { ple_ss_ = s; }
    std::function<bool(int, float)> chain_rule_;
    bool coupled() const { return coupled_active_; }
    /// PROBABILISTIC DRAFT ACCEPTANCE (core/spec_prob.hpp, SLENDER_SPEC_PROB=1): this request's drafts are SAMPLED from
    /// q and each draft j's distribution is in spec_q() + j * kSpecQStride (ids, -1 terminated; then float bits),
    /// valid on the host once draft() has returned.  False for greedy requests and where the mode is off.
    bool prob() const { return coupled_active_ && h_q_ != nullptr; }
    const int32_t* spec_q() const { return h_q_; }

    // ---- --pipeline-windows 2: the chain as one asynchronous launch (the round and its steps back to back, no host
    // wait), its first `n_force` steps fed the given tokens instead of their own picks (teacher forcing: the drafts of
    // a window already in flight), each output read once the event after its step has completed.
    /// Before `load`: the round/step graphs get the forcing kernel (a no-op while its token is -1), and the drafter's
    /// stream the highest priority (SLENDER_MTP_PRIORITY=0: the default priority).
    void set_force_capture(bool on) { force_on_ = on; }
    /// The rows the next round reads (null: the bound `window_R`), copied into the bound buffer before the round.
    void set_source_R(const float* rows) { src_R_ = rows; }
    /// Capture the round graphs for T = 1..max_t and every step graph now (a capture syncs the drafter's stream).
    bool prepare_chain(std::string& err);
    /// The catch-up over T cells from `p` (as draft()), then `n_out` outputs from row `a`: output j is the chain's
    /// own pick, and step j (1 <= j <= n_force) takes force[j - 1] as its input token instead of output j - 1.
    /// `n_early`: an event after each of the first `n_early` outputs (chain_outputs_ready).
    bool chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force, int n_out,
                      int n_early, std::string& err);
    /// 1: every output is in chain_tok()/chain_prob(); 0: still running; -1: an error.
    int chain_poll(std::string& err);
    /// How many of the chain's first outputs (up to `n_early`; all of them once the chain is done) have landed in
    /// chain_tok()/chain_prob(); -1: an error.  A window's size is often decided by its first outputs (a draft below
    /// spec_min_p ends it), so the next launch need not wait for all of them.
    int chain_outputs_ready(std::string& err);
    bool chain_live() const { return chain_live_; }
    const int32_t* chain_tok() const { return chain_tok_; }
    const float* chain_prob() const { return chain_prob_; }

    double ms_draft = 0, ms_prefill = 0;
    double ms_src = 0;      ///< the host time spent staging the source rows (a cross-card copy when the drafter is on another card)
    int64_t n_src = 0;
    int64_t rounds = 0;

    /// E-9: the prompt path computes this layer's prompt K/V in batches (Prefill::draft_kv): its tensors, its K/V
    /// state, the first cell a round can still read, its device, and a wait for its own stream.
    const float* tensor_f32(const char* name) const { return f32(name); }
    const uint16_t* tensor_bf16(const char* name) const { return bf16(name); }
    const void* tensor_q8(const char* name) const { return q8(name); }
    QsaState& kv_state_rw() {
        if (cs_busy_ && cs_) {
            (void) cudaStreamSynchronize(cs_);
            cs_busy_ = false;
        }
        return st_;
    }
    /// Non-blocking K/V state reference for stream-ordered callers (e.g. Prefill::draft_kv after wait_on_stream).
    QsaState& kv_state_rw_async() { return st_; }
    /// Order `dst_stream` after any pending work on `cs_` via a GPU event (zero host sync).
    bool wait_on_stream(cudaStream_t dst_stream, std::string& err);
    /// Order subsequent work on `cs_` after `src_stream` via a GPU event (zero host sync).
    bool order_after_stream(cudaStream_t src_stream, std::string& err);
    /// The first cell whose K/V the draft layer can still read: the window's start for this prompt, and never below
    /// the KVA floor (cells built from approximated rows are not read, so they are not built either).
    int64_t first_needed() const {
        const int64_t w = (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0;
        return (std::max)(w, cell_floor_);
    }
    /// The cells the draft layer attends to (0 = every cell), as load() settled it.
    int64_t window() const { return window_; }
    /// KVA: call before load().  The draft layer's attention then reads its cell range through a floor, which stays 0
    /// (the plain window, cell for cell) until set_cell_floor() raises it.  Off (the default): the code is 0.2.6's.
    void enable_cell_floor(bool on) { floor_on_ = on; }
    bool cell_floor_enabled() const { return floor_on_ && m_floor_ != nullptr; }
    /// KVA: the first draft cell that holds a K/V built from a real (not approximated) row.  The attention starts no
    /// lower; draft_kv / prefill build no cell below it.  Between requests (the drafter idle).  0 = every cell is real.
    void set_cell_floor(int64_t cell) {
        if (cs_busy_ && cs_) {
            (void) cudaStreamSynchronize(cs_);
            cs_busy_ = false;
        }
        cell_floor_ = (std::max)(int64_t{0}, cell);
        if (m_floor_ != nullptr) *(volatile int32_t*) h_floor_ = (int32_t) (std::min)(cell_floor_, int64_t{0x7fffffff});
    }
    int64_t cell_floor() const { return cell_floor_; }
    int device() const { return device_; }
    bool idle(std::string& err) {
        if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) {
            cs_busy_ = false;
            err = "mtp: its stream failed";
            return false;
        }
        cs_busy_ = false;
        return true;
    }

private:
    bool record_forward(int T, int step_row0, cudaStream_t cs, std::string& err);
    /// False (with `err`) while the experts are lent to a prompt: the prompt path's ring is pointed at their bytes
    /// (SLENDER_MTP_ROOM_MIN), so a decode pass would read the prompt's staged blobs as experts.  Every decode entry
    /// checks this before it launches anything.
    bool decode_ready(std::string& err) const {
        if (experts_lent_) { err = "mtp: the 512 experts are lent to a prompt (SLENDER_MTP_ROOM_MIN)"; return false; }
        return true;
    }
    /// The layer's front for T rows at step rows [row0, +T): the embedding, the fc projections, the attention
    /// hyper-connection read (R_, inj_, mixed_) and the K/V appended.
    bool record_front(int T, int row0, cudaStream_t cs, std::string& err);
    /// The rest for row 0 at step row `step_row`: the attention from the q projection, the MLP, the final mixer,
    /// the head, the draft and its probability.  Needs row 0's R_, inj_ and mixed_ (its q8_1 rows in xq_).
    bool record_rest(int step_row, cudaStream_t cs, std::string& err);
    void norm_rope(float* data, const float* gamma, int rows, int cols, const int32_t* p, cudaStream_t cs);
    bool capture_prefill(int T, std::string& err);
    bool capture_prefill_dev(int T, std::string& err);   ///< E-4: without the mapped staging (inputs copied on device)
    bool capture_round(int T, bool coupled, std::string& err);
    bool capture_step(int j, bool coupled, std::string& err);
    /// Single-launch chained graph (SLENDER_MTP_CHAIN_GRAPH=1): catch-up over T rows + `steps` greedy draft steps
    /// (2 <= steps <= kMaxChainGraphSteps) in one CUDA graph, eliminating per-step launch + host-sync roundtrips.
    /// `need_prob == false` captures a leaner graph without `row_top_prob_split`; `need_prob == true` uses CUDA >= 12.4
    /// conditional early-exit (`SLENDER_MTP_COND_GRAPH=1`) when supported.
    static constexpr int kMaxChainGraphSteps = 6;
    bool sync_if_busy(std::string& err);
    void drop_decode_graphs();
    bool capture_chain(int T, int steps, bool need_prob, std::string& err);
    cudaGraphExec_t step_exec_[9] = {};
    cudaGraphExec_t chain_exec_[9][kMaxChainGraphSteps + 1] = {};
    cudaGraphExec_t chain_exec_noprob_[9][kMaxChainGraphSteps + 1] = {};
    bool chain_exec_cond_[9][kMaxChainGraphSteps + 1] = {};
    bool skip_prob_rec_ = false;
    bool map_in_select_rec_ = false;
    bool cond_graph_ok_ = true;
    bool head_bp_captured_ = false;
    bool head_graphs_valid_ = false;
    // coupled draft sampling: its own round/step graphs (the argmax ones stay as they were), the request's
    // parameters and the penalty ring (mapped staging + device copies), the split scratch, token id -> subset index
    bool setup_coupled(std::string& err, const MtpDrafter* shared = nullptr);
    cudaGraphExec_t round_exec_c_[9] = {};
    cudaGraphExec_t step_exec_c_[9] = {};
    bool coupled_ok_ = false, coupled_active_ = false;
    bool coupled_rec_ = false;   ///< record_forward: the full layer ends in the coupled sampler (draft coupled_j_)
    int coupled_j_ = 0;
    slender::kernels::SamplerParams *h_cparams_ = nullptr, *m_cparams_ = nullptr, *cparams_ = nullptr;
    int32_t *h_chist_ = nullptr, *m_chist_ = nullptr, *cring_ = nullptr, *dinv_ = nullptr;
    int32_t *h_q_ = nullptr, *m_q_ = nullptr;   ///< SLENDER_SPEC_PROB: the drafts' q lists (mapped, max_t_ rows)
    void* cscratch_ = nullptr;
    const float* f32(const char* name) const;
    const uint16_t* bf16(const char* name) const;
    const void* q8(const char* name) const;

    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    SessionState* ple_ss_ = nullptr;
    const WeightTable* wt_ = nullptr;
    const NativeHead* head_ = nullptr;
    const float* window_R_ = nullptr;
    int max_t_ = 0;
    int device_ = -1;   ///< the device `load` ran on: the public calls switch to it (layer split)
    int max_drafts_ = 1 << 30;
    bool hnorm_stream_ = false;
    bool q4_ = false, q4_head_ = false;
    uint8_t* dense4_ = nullptr;              ///< --mtp-q4: Q4_0 copies of the Q8_0 tensors
    std::vector<std::pair<std::string, uint64_t>> q4_off_;
    int dhead_type_ = -1;                    ///< the draft head subset's ggml type (the main head's, or Q4_0)
    std::string dvocab_path_;
    std::string resolve_vocab_file(bool log = false) const;
    std::string vocab_file() const { return resolve_vocab_file(false); }
    /// a projection's weights for the draft layer's own pass: the Q4_0 copy under --mtp-q4, else the Q8_0 original
    const void* wq(const char* name, int& type) const;
    bool upload_dense(const std::vector<uint8_t>& blob, std::string& err);
    bool make_q4_dense(const std::vector<uint8_t>& blob, std::string& err);
    bool build_q4_head(const NativeHead* head, const std::vector<uint8_t>& raw, std::string& err);
    void copy_arena_from(const MtpDrafter& src);
    void record_top2(int j);
    std::vector<int32_t> top2_, dvocab_host_;
    std::vector<float> lg_host_;
    // --pipeline-windows 2 (chain_launch)
    bool stage_source_R(int T, std::string& err);   ///< set_source_R's rows into the bound buffer
    bool force_on_ = false, chain_live_ = false;
    const float* src_R_ = nullptr;
    int32_t *h_force_ = nullptr, *m_force_ = nullptr;   ///< the forced tokens (mapped), -1 = the step's own pick
    cudaEvent_t ev_chain_ = nullptr;
    cudaEvent_t ev_step_[8] = {};                       ///< after each of the first n_early outputs
    cudaEvent_t ev_from_cs_ = nullptr;                  ///< cs_ -> external stream handoff (zero host sync)
    cudaEvent_t ev_to_cs_ = nullptr;                    ///< external stream -> cs_ handoff (zero host sync)
    int steps_seen_ = 0, chain_n_ = 0, chain_early_ = 0;
    int32_t chain_tok_[8] = {};
    float chain_prob_[8] = {};
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    cudaStream_t cs_ = nullptr;
    mutable bool cs_busy_ = false;   ///< Zero-sync MTP exit: cs_ has asynchronous tail work pending lazy sync
    cudaGraphExec_t prefill_exec_[9] = {};
    cudaGraphExec_t prefill_dev_exec_[9] = {};
    PinnedRing pf_ring_;          ///< #1996: the records above go up from a pinned slot, not from the pageable vector they are built in
    int32_t* pf_dev_ = nullptr;   ///< E-4: a prompt's rows' token / step / position records, uploaded at once
    int64_t pf_cap_ = 0;          ///< its capacity in ints
    cudaStream_t side_ = nullptr;                    // the shared expert's branch of the draft graphs (CUDA)
    cudaEvent_t sh_fork_ = nullptr, sh_join_ = nullptr;
    cudaGraphExec_t round_exec_[9] = {};

    struct Tensor { std::string name, kind; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    std::vector<Tensor> tensors_;
    uint8_t* dense_ = nullptr;
    uint8_t* experts_ = nullptr;
    // DRAFT-QUANT (opt-in, 2026-11-14): `<rt>/experts.fmt` = "q8_0": the 512 draft experts are native Q8_0 blobs
    // ([gate | up | down], GGUF blocks, e.g. Unsloth's MTP head) run by native_expert_grouped; else the Q2_0 blobs (cpu::BLOB)
    int exp_fmt_ = 0;                  // 0: Q2_0 (expert.hpp), 8: native GGUF blobs (nat_l_)
    slender::kernels::NativeExpertLayout nat_l_{};
    uint64_t blob_bytes_ = 0;          // one expert's blob
    void* nat_scratch_ = nullptr;      // native_expert_grouped scratch (exp_fmt_ 8)
    void* nat_xq_ = nullptr;           // q8_1 activations (exp_fmt_ 8)
    // the prompt room: the experts' pinned host snapshot, its size, and whether a prompt has taken their contents
    // (the block itself stays where it is - see experts_lend)
    void* experts_host_ = nullptr;
    uint64_t experts_host_bytes_ = 0;
    bool experts_lent_ = false;
    // Slot drafters borrow immutable weights, head, and (when running sequentially on the same stream) transient scratch.
    bool owns_weights_ = true;
    bool owns_draft_head_ = true;
    bool owns_arena_ = true;
    bool owns_stream_ = true;
    bool owns_head_logits_ = true;
    bool owns_dinv_ = true;
    bool ident_shared_mutable_ = false;      ///< shared->ident_ is mutated by window_ids while this drafter has window_ == 0
    bool dhead_plain_ = false;               ///< the subset is the main head's rows as gathered (no Q4_0 copy, no repack)
    uint64_t dense_bytes_ = 0;
    uint64_t dense4_bytes_ = 0;
    uint64_t dhead_bytes_ = 0;
    int64_t head_logits_nv_ = 0;
    void* state_arena_ = nullptr;
    QsaState st_;
    void* arena_ = nullptr;

    // mapped staging: tokens, step records (2*max_t rows), positions per head (2*max_t rows), the selected row,
    // the drafts out
    int32_t *h_tok_ = nullptr, *m_tok_ = nullptr, *h_step_ = nullptr, *m_step_ = nullptr;
    int32_t *h_pos_ = nullptr, *m_pos_ = nullptr, *h_kpos_ = nullptr, *m_kpos_ = nullptr, *h_row_ = nullptr, *m_row_ = nullptr;
    int32_t *h_out_ = nullptr, *m_out_ = nullptr;
    float *h_prob_ = nullptr, *m_prob_ = nullptr;   // each draft's probability under the draft layer
    float *h_min_p_ = nullptr, *m_min_p_ = nullptr;   // mapped early-exit probability floor for conditional chain graphs
    // the draft head: the main head's rows for a token subset (rt/draft_vocab.bin), or a 2-bit mapped proxy screen
    uint8_t* dhead_ = nullptr;
    void* dscreen_ = nullptr;
    void* dscreen_scr_ = nullptr;
    uint64_t dscreen_bytes_ = 0;
    int dscreen_k_ = 256;
    bool owns_dscreen_scr_ = false;
    int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    std::string rt_dir_;
    int64_t window_ = 0;        // attention over the last window_ cells (0 = every cell)
    int64_t cell_floor_ = 0;    // KVA: no draft cell below this one is read or built (set_cell_floor)
    bool floor_on_ = false;     // enable_cell_floor: the attention goes through window_ids_floor
    int32_t *h_floor_ = nullptr, *m_floor_ = nullptr;   // the floor, mapped: the kernel reads it when it runs
    int64_t prompt_len_ = 0;
    const int32_t* rr_res_ = nullptr;
    float rr_margin_ = 0.0f;
    int rr_lo_ = 6, rr_hi_ = 9;
    float* probs_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;   ///< argmax_rows' and row_top_prob_split's partials and counters
    uint8_t* top_scratch_ = nullptr;
    // device
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *kpos_ = nullptr, *row_ = nullptr, *ident_ = nullptr;
    int32_t *res_ident_ = nullptr, *plan_ = nullptr;
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *hn_ = nullptr, *h2_ = nullptr;
    float *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr;
    float* xn_ = nullptr;
    /// gr_read's scratch of the drafter's own (not the session's ss.block.gr: the last stage's verifier uses that one,
    /// and with --pipeline-windows a chain and that stage's window can run on the card at once)
    slender::kernels::GrWorkspace own_gr_;
    uint8_t* xq_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr;
    float* attn_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr, *out_ids_ = nullptr;
    uint8_t* hit_xq_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t *grp_start_ = nullptr, *grp_counts_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float* sh_scratch_ = nullptr;
    uint16_t* x_bf16_ = nullptr;
    float* head_logits_ = nullptr;
    float* dummy_inj_ = nullptr;
    // Item D4: batched draft_batch() transient arena (lazily allocated on first draft_batch call; 0 B when unused)
    struct BatchArena {
        static constexpr int kMaxB = 8;
        void* mem = nullptr;
        uint64_t bytes = 0;
        int64_t head_nv = 0;
        int32_t *tok = nullptr, *step = nullptr, *pos = nullptr, *kpos = nullptr, *out_ids = nullptr;
        float *Rin = nullptr, *R = nullptr, *emb = nullptr, *en = nullptr, *e2 = nullptr;
        float *hn = nullptr, *h2 = nullptr, *mixed = nullptr, *inj = nullptr, *inj2 = nullptr;
        float *lo = nullptr, *rs = nullptr, *bo = nullptr, *xn = nullptr;
        uint8_t *xq = nullptr, *xil = nullptr, *sh_xq = nullptr;
        float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr, *attn = nullptr, *attn32 = nullptr;
        float *logits = nullptr, *w = nullptr, *shared = nullptr, *parts = nullptr, *y = nullptr, *sample = nullptr;
        float *probs = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr;
        int32_t *ids = nullptr, *hit_slot = nullptr, *hit_dst = nullptr, *grp_start = nullptr, *grp_counts = nullptr;
        int32_t *plan = nullptr;
        unsigned long long* grp_ptr = nullptr;
        uint8_t *nat_xq = nullptr, *nat_scratch = nullptr, *hit_xq = nullptr, *hit_scratch = nullptr;
        float* hit_xs = nullptr;
        uint16_t* x_bf16 = nullptr;
        float* head_logits = nullptr;
        uint8_t *arg_scratch = nullptr, *top_scratch = nullptr;
        float* dummy_inj = nullptr;
        int32_t *h_tok = nullptr, *h_step = nullptr, *h_pos = nullptr, *h_kpos = nullptr, *h_out = nullptr;
        float* h_prob = nullptr;
        int32_t* ident = nullptr;
        bool ident_dirty = false;
        cudaEvent_t ev_h2d = nullptr;
        bool ev_h2d_armed = false;
    };
    bool ensure_batch_arena(std::string& err);
    void free_batch_arena();
    bool batch_front_kv(int B, MtpDrafter* const* slot_ptrs, const float* const* R_ptrs,
                        const int32_t* tokens, const int64_t* pos, bool with_q, std::string& err);
    void flush_dynamic_vocab(cudaStream_t cs);

    std::vector<MtpDrafter*> batch_slots_;
    BatchArena ba_;
    // Item D5: per-draft-step PLE prefetch callback & dynamic OOV draft vocab state
    std::function<void(int32_t)> ple_prefetch_cb_;
    int64_t n_dvocab_base_ = 0;
    int64_t n_dvocab_cap_ = 0;
    int64_t dyn_flushed_ = 0;
    int32_t* dyn_ids_dev_ = nullptr;
    std::vector<uint8_t> in_base_vocab_;
    std::vector<uint8_t> in_dyn_vocab_;
    std::vector<int32_t> dyn_oov_tokens_;
    std::vector<int32_t> dyn_pending_;
    int64_t cap_ = 0, attn_scratch_floats_ = 0;
};

}  // namespace slender::core

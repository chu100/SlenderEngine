// src/models/inkling2/inkling2_gpu.hpp - Inkling 2 Mini's device forward (MR-7a; MR-7b's residency and prefill).
//
// The host forward in inkling2.cu is the oracle: a whole-sequence forward, correct and slow, that MR-6 made
// incremental on the host.  This is the same forward on the GPU, with the same 48 logical applications and the same
// arithmetic, so a session can be driven from either and the logits compared - which is what `--inkling-cpu` (and
// `SLENDER_INK2_CPU=1`) exist for, and what gate 4 measures.
//
// The interface is deliberately as small as the contract needs: open (load the dense weights, place the experts), a
// chunked prefill, a one-token step, the last logit row, reset.  Everything about placement, streams and kernels stays
// inside.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace slender {
class GgufModel;
namespace inkling2native {
class NativeSource;
}
}

namespace slender::ink2gpu {

/// MR-7b.2 P1a: the full-attention layers' log-scaled positions, as the GGUF gives them
/// (`inkling2.attention.log_scale_floor` / `log_scale_alpha`).  The defaults are the reference implementation's and
/// apply only when the file carries no such key - the loader prints which happened.
struct TauParams {
    int floor = 8192;
    float alpha = 0.1f;
};

/// A device model plus one sequence's state.  One instance owns one session's KV caches and conv histories; `reset`
/// returns it to a fresh sequence without reloading the weights.
class GpuModel {
public:
    /// MR-7c P5: where the eight full-attention slots' KV lives, and how far back they look.
    ///   * `sparse_kv` false (the default): the existing VRAM cache per full-attention slot, `--max-context` cells deep.
    ///   * `sparse_kv` true: `slender::memory::PagedSparseKv` - the pinned host page pool holds the whole cache, VRAM
    ///     keeps the sink, the local tail and a hot LRU, so the VRAM context reservation stays bounded at any
    ///     `--max-context` (up to 1M).
    ///   * `sparse_topk` is the page union the decode attends to (`0` = every page: the exact-parity gate); `hot_mib`
    ///     the hot LRU's budget; `prefill_threshold` the token count above which a prefill goes block-sparse.
    ///   * `kv_kv` is the store's own (K, V) format pair, independent of the SWA slots' `--inkling-kv` mode.
    ///   * `flash` is the Split-K FlashDecoding kernel (default on; `SLENDER_INK2_NO_FLASH_ATTN=1` is the legacy oracle).
    struct SparseCfg {
        bool sparse_kv = false;
        bool flash = true;
        int sparse_topk = 0;        ///< pages the decode union attends to; 0 = all
        int page_size = 64;
        int sink_tokens = 512;
        int local_tail_tokens = 2048;
        size_t hot_mib = 512;
        int64_t prefill_threshold = 65536;
        int kv_k = 1;               ///< KV_MODE_Q8 (the store's q8_0)
        int kv_v = 2;               ///< KV_MODE_Q4 (the store's q4_0)
        int spec_max = 0;           ///< MR-7c P7b: DSpark block size M (0/1 = off, 2..8 = draft up to M-1 + verify M)
        std::string mtp_path;       ///< path to mtp.safetensors (auto-detected if empty when spec_max >= 2)
    };

    /// Load the dense weights from `gm`, place the experts (the loop core resident, the outer layers as far as the
    /// budget allows, the rest in one pinned arena), and allocate the 48 slots' state.  `context` is the run's
    /// `--max-context`: the most cells the full-attention slots may grow to (the sliding ones are a fixed window);
    /// <= 0 takes the default.  `tau` is the file's log-scale pair (the host forward takes the same two numbers).
    /// `err` gets a sentence on failure.
    static std::unique_ptr<GpuModel> open(const slender::GgufModel& gm, int64_t context, const TauParams& tau,
                                          std::string& err);
    /// MR-7c P5: the same, with the full-attention KV placement and the flash/paged switches named explicitly.
    static std::unique_ptr<GpuModel> open(const slender::GgufModel& gm, int64_t context, const TauParams& tau,
                                          const SparseCfg& sparse, std::string& err);
    /// Streaming native checkpoint open: converts dense tensors and repacks/requantizes experts directly into VRAM or
    /// the pinned host arena without materializing a ~15 GiB intermediate heap copy.
    static std::unique_ptr<GpuModel> open_native(const slender::inkling2native::NativeSource& ns, int64_t context,
                                                 const TauParams& tau, const SparseCfg& sparse, std::string& err);

    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    /// Run the prompt `ids` (positions already held by this model's state onward) in chunks, leaving the last token's
    /// softcapped logit row in `logits` (N_VOCAB_UNPADDED values).
    bool prefill(const std::vector<int>& ids, std::vector<float>& logits);
    /// Run one token at the state's next position; its logit row goes to `logits`.
    bool step(int token, std::vector<float>& logits);
    /// MR-7c P7b: DSpark speculative step (draft K tokens + row-invariant batched M=K+1 verify + exact rollback).
    /// Feeds `anchor_token` at `position()`, commits `a` (`1..M`) accepted positions, and writes the `a` newly
    /// predicted greedy target tokens into `out_tokens`.
    bool spec_step(int anchor_token, std::vector<int>& out_tokens);
    /// Sampled or greedy DSpark speculative step (for `ProposalHooks::speculate()`): populates `on_drafts(drafts, K)`
    /// before verifying; when `sample_row != nullptr`, draws each verification row via `(*sample_row)(row)` against
    /// softcapped `verify_logits(row, ...)`, preserving 100% lossless target distribution at any temperature.
    bool spec_step_sampled(int anchor_token, std::vector<int>& out_tokens, int* out_n_drafted,
                           const std::function<void(const int32_t*, int)>& on_drafts,
                           const std::function<int(int)>* sample_row);
    /// Copy softcapped logits of row `row` (`0 <= row < last_verify_m`) from the most recent speculative verify.
    bool verify_logits(int row, float* dst, int64_t n) const;
    bool spec_enabled() const;
    int spec_max() const;
    /// The next free position.
    int64_t position() const;
    /// Back to a fresh sequence: caches, histories and the pass output cleared.  The weights stay.
    void reset();

    /// Bytes of VRAM this model holds: the dense weights, the resident experts, the 48 slots' state, the staging.
    void vram(size_t& dense, size_t& experts, size_t& state, size_t& staging) const;
    /// MR-7c P5: the paged store's price, when one is open: the pinned host pool and the store's VRAM tiers.
    void sparse_vram(size_t& host_pinned, size_t& vram) const;
    /// MR-7c P5: one line on the sparse placement (store geometry, tiers, the page union), empty when off.
    void sparse_note(std::string& note) const;
    /// One line on the placement (which layers are resident, how much is pinned).
    void residency(std::string& note) const;
    /// Bytes of expert weights in the pinned host arena.
    size_t pinned_experts() const;

    /// M2: print the decode step ledger when SLENDER_INK2_PROFILE=1 was set at open (a no-op otherwise).  The caller
    /// prints it once the run's steps are done; the ledger is process-wide and one engine owns the stream.
    void print_profile() const;

private:
    struct Impl;
    static std::unique_ptr<GpuModel> open_impl(const slender::GgufModel* gm,
                                               const slender::inkling2native::NativeSource* ns,
                                               int64_t context, const TauParams& tau,
                                               const SparseCfg& sparse, std::string& err);
    explicit GpuModel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;

    friend struct GpuRunner;
};

}  // namespace slender::ink2gpu

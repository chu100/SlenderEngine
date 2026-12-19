#pragma once
// MR-7c P8 Step 4 + Queue 3 (Tasks 3.3, 3.6, 3.8):
// Per-expert hot/cold VRAM cache + Prompt Loan + Prompt-Arena Lending + ExactMoE Wave/LRU Bulk-DMA Resolver.
//
// Manages pinned NVFP4 experts that did not fit as whole layers in VRAM:
//   * Permanent VRAM cache pool (`res.pool_dev()`, `res.pool_slots()` slots from sub-layer VRAM slack).
//   * Prompt Loan (`res.stage(0..1)`, `stage_loan_cap()` extra slots lent to decode when prefill is idle)
//     plus optional Prompt-Arena Lending (`attach_prompt_arena()`, `arena_loan_cap()` extra slots from the
//     decode-idle prefill workspace), both cleanly reclaimed in `begin_prefill()` before prefill resumes.
//   * Cold experts remain in UVA mapped pinned host RAM (`L.devmap`), accessed via per-layer device pointer
//     tables `d_gu_ptrs[128]` / `d_dn_ptrs[128]` so ALL 24 layers stay inside ONE single decode CUDA graph
//     without host round-trips AND without recapturing the graph when placement updates between windows!
//   * Heat ranking: decayed raw per-token lookups (`heat = heat * decay + hits`) with per-slot LRU recency
//     timestamp (`last_used_step`, ExactMoE arXiv:2608.15383 Sec. 3.3) as tie-breaker/eviction helper.
//     Loop-core layers (visited 3x per token) naturally earn 3x heat priority per VRAM slot.
//     Updated ONLY on committed tokens (never on rejected drafts) and NEVER mid-window (`window_limit()`).
//   * Contiguous hit counters (`d_hits_all_[n_managed][NEXP]` + `hits_ptrs_dev()`) allow single-sync harvesting
//     and committed-only DSpark verify histogram updates (`verify_hist_commit`), plus prefill heat pre-warming.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ink2_residency.hpp"

#if !defined(SLENDER_USE_HIP)   // HIP: cudaStream_t is hipStream_t (hip_compat/cuda_runtime.h)
struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
#endif

namespace slender::ink2gpu {

class ExpertCache {
public:
    bool open(const ResidencyMap& res, void* stream);
    void close();

    /// Task 3.3 + Fix 5: Attach one or more decode-idle prefill workspaces as decode-only loan regions
    /// alongside `res.stage(0..1)`. Enabled in `begin_decode()` and cleanly reclaimed in `begin_prefill()`.
    void attach_prompt_arena(void* dev, size_t bytes);
    void add_prompt_arena(void* dev, size_t bytes);
    void clear_prompt_arenas(void* stream);

    /// True if `phys` is a pinned NVFP4 layer managed by this cache (has device `gu_ptrs`/`dn_ptrs`).
    bool has_layer(int phys) const {
        return phys >= 0 && phys < (int) layers_.size() && layers_[(size_t) phys].managed;
    }

    /// True if every pinned layer in `res` is covered by this cache (meaning the entire 48-slot decode step
    /// + head can run inside ONE single CUDA graph with zero host round-trips!).
    bool covers_all_pinned(const ResidencyMap& res) const;

    /// Activate Prompt Loan + Prompt-Arena Loan (and run immediate pre-warm promotion if prefill recorded hits).
    /// Safe to call before every decode step (no-op if already active and no prefill hits pending).
    void begin_decode(void* stream);

    /// Reclaim BOTH Prompt Loan (`res.stage`) and Prompt-Arena Loan before a prefill chunk resumes.
    /// Permanent pool slots remain hot in VRAM untouched.
    void begin_prefill(void* stream);

    /// Placement invariant: max tokens allowed in the next decode/verify window before a rebalance boundary.
    /// A decode or speculative-verify window must not cross `window_limit()`.
    int window_limit() const;

    /// Called strictly AFTER a window commits `n_committed` accepted tokens (never on rejected drafts,
    /// never mid-window). Harvests hit counters and rebalances cold/warm slots at window boundaries.
    void on_committed_tokens(int n_committed, void* stream);

    /// Task 3.6b: Record that prefill accumulated expert hits into `d_hits_all_` so the upcoming
    /// `begin_decode()` runs an immediate pre-warm promotion pass into `pool + stage_loan + arena_loan`
    /// BEFORE decode token 0 without polluting decode hit-rate statistics.
    void mark_prefill_hits() {
        if (!managed_phys_.empty()) prefill_hits_pending_ = true;
    }

    /// Task 3.8 (ExactMoE arXiv:2608.15383 Sec. 3.3-3.4): Bulk-DMA Wave/LRU miss resolver for heavy-spill
    /// pinned layers. Finds misses among `h_unique_experts[0..n_unique)` (<= 128), evicts LRU slots not
    /// protected by the current wave, bulk-DMAs missing NVFP4 experts via `copy_s`, updates `d_gu_ptrs`/
    /// `d_dn_ptrs` in place, and synchronizes `compute_s` on a `cudaEvent_t` recorded on `copy_s`.
    /// Returns the number of experts staged. Cleanly guarded as a fast no-op on 0-spill / 16 GB runs.
    int resolve_wave_dma(int phys, const int32_t* h_unique_experts, int n_unique,
                         cudaStream_t compute_s, cudaStream_t copy_s);

    /// Device pointer arrays for layer `phys` (128 entries each; nullptr if not managed).
    const uint8_t* const* gu_ptrs(int phys) const { return has_layer(phys) ? layers_[(size_t) phys].d_gu_ptrs : nullptr; }
    const uint8_t* const* dn_ptrs(int phys) const { return has_layer(phys) ? layers_[(size_t) phys].d_dn_ptrs : nullptr; }
    uint32_t* hits_dev(int phys) const { return has_layer(phys) ? layers_[(size_t) phys].d_hits : nullptr; }

    /// Task 3.6b: Contiguous device hit-counter pointer array (`[managed_count()]`, indexed by `managed_index(phys)`).
    /// Enables `verify_hist_commit` to tally ONLY committed `a` tokens during DSpark verify.
    uint32_t* const* hits_ptrs_dev() const { return d_hits_ptrs_; }
    int managed_count() const { return (int) managed_phys_.size(); }
    int managed_index(int phys) const { return has_layer(phys) ? layers_[(size_t) phys].managed_idx : -1; }

    /// Harvest any pending device hit counters and print resident/pool/loan/spilled counts & cache hit rate.
    void print_stats(const ResidencyMap& res, void* stream);

    /// Reset dynamic counters (for `--bench` reset_state between runs).
    void reset_stats(void* stream);

    int managed_experts_total() const { return total_managed_experts_; }
    int pool_cap() const { return pool_cap_; }
    int active_vram_slots() const { return active_vram_slots_; }
    int active_loan_slots() const { return active_loan_slots_; }
    int active_pool_slots() const { return active_pool_slots_; }
    int stage_loan_cap() const { return stage_loan_cap_; }
    int arena_loan_cap() const { return arena_loan_cap_; }
    int total_loan_cap() const { return loan_cap_; }
    int spilled_experts() const {
        const int avail = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
        return (std::max)(0, total_managed_experts_ - avail);
    }
    bool loan_active() const { return loan_active_; }

private:
    struct SlotOwner {
        int phys = -1;
        int expert = -1;
        bool is_loan = false;
        uint64_t last_used_step = 0;  // ExactMoE Sec. 3.3 per-slot LRU recency timestamp
    };

    struct ManagedLayer {
        bool managed = false;
        int phys = -1;
        int managed_idx = -1;
        int visits = 1;  // 1 for outer layers, 3 for loop core
        size_t gu_e = 0, dn_e = 0;
        const uint8_t* host_gu = nullptr;
        const uint8_t* host_dn = nullptr;
        const uint8_t* devmap_gu = nullptr;
        const uint8_t* devmap_dn = nullptr;

        const uint8_t** d_gu_ptrs = nullptr;
        const uint8_t** d_dn_ptrs = nullptr;
        uint32_t* d_hits = nullptr;  // slice into contiguous `d_hits_all_` (not individually owned)

        std::vector<const uint8_t*> h_gu_ptrs;
        std::vector<const uint8_t*> h_dn_ptrs;
        std::vector<int> slot_of;             // -1 = cold (UVA), >= 0 = index into `slots_`
        std::vector<float> heat;
        std::vector<uint64_t> last_used_step; // per-expert LRU recency timestamp
        bool dirty_ptrs = false;
    };

    uint8_t* slot_addr(int slot_idx) const;
    void sync_ptrs(void* stream);
    void harvest_hits(void* stream, bool update_heat, bool count_stats = true);
    void fill_or_rebalance(void* stream, int max_promotions);
    void recount_active_slots();

    const ResidencyMap* res_ = nullptr;
    std::vector<ManagedLayer> layers_;
    std::vector<int> managed_phys_;
    // Layout: [0 .. pool_cap) permanent pool;
    //         [pool_cap .. pool_cap + stage_loan_cap) Prompt Loan (`res.stage`);
    //         [pool_cap + stage_loan_cap .. pool_cap + loan_cap) Prompt-Arena Loan (`arena_dev_`).
    std::vector<SlotOwner> slots_;

    // Task 3.6b: Single contiguous GPU/pinned-host hit buffers + device pointer table.
    uint32_t* d_hits_all_ = nullptr;
    uint32_t* h_hits_all_ = nullptr;
    bool h_hits_pinned_ = false;
    uint32_t** d_hits_ptrs_ = nullptr;

    // Task 3.3 + Fix 5: Decode-idle prefill workspaces attached for Prompt-Arena Lending (non-owning).
    struct ArenaRegion {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
        int slots = 0;
    };
    std::vector<ArenaRegion> arenas_;
    size_t arena_bytes_ = 0;

    // Task 3.8: Cross-stream synchronization events for ExactMoE wave DMA (`cudaEvent_t`).
    void* dma_ready_event_ = nullptr;
    void* dma_done_event_ = nullptr;

    int pool_cap_ = 0;
    int stage_loan_cap_ = 0;
    int arena_loan_cap_ = 0;
    int loan_cap_ = 0;  // stage_loan_cap_ + arena_loan_cap_
    size_t expert_bytes_ = 0;
    bool loan_allowed_ = true;
    bool loan_active_ = false;
    bool all_fit_on_loan_ = false;
    bool prefill_hits_pending_ = false;
    int total_managed_experts_ = 0;
    int active_vram_slots_ = 0;
    int active_pool_slots_ = 0;
    int active_loan_slots_ = 0;

    int committed_tokens_ = 0;
    static constexpr int kRebalancePeriod = 64;
    uint64_t lru_clock_ = 0;
    uint64_t total_lookups_ = 0;
    uint64_t vram_hits_ = 0;
    uint64_t total_promotions_ = 0;
    uint64_t total_wave_dma_staged_ = 0;
};

}  // namespace slender::ink2gpu

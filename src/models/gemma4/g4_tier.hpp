// src/models/gemma4/g4_tier.hpp - the per-expert hot/cold tier: which experts of which layer sit in VRAM, and where
// every other expert's one copy is (G1b-2).
//
// WHY PER EXPERT AND NOT PER LAYER.  g4ref's placement takes a WHOLE layer's experts or none, so on this 12 GB card it
// keeps 14-15 layers' worth (6.2-6.7 GiB) and puts the other 15-16 on pinned host RAM.  A decode step reads 8 experts per
// layer either way, so whole-layer placement reads ~120 cold experts a step and the per-expert tier reads `240 x
// (1 - rho)`, where `rho` is the share of the step's expert picks that land in the resident set.  The bytes a step reads
// over the wire is therefore the ONE number the tier exists to move, and it is measured, not asserted (see `G4TierStats`).
//
// ONE COPY OF EVERY EXPERT, AND NOT TWO.  An expert is resident (a slot in the VRAM arena) XOR cold (a pinned,
// device-mapped copy).  Nothing is duplicated: the arena is sized by `h` and the pinned set by `n_expert - h`, so the
// pair is a partition, not a cache with two homes.  That is what makes the two budgets in g4_profile.hpp independent.
//
// THE COLD LANE IS A DMA, NOT A DEVICE READ.  Measured on this PC: a kernel reading the same 2.13 MiB matrix through the
// device-mapped pointer runs at 6.6 GB/s, while `cudaMemcpyAsync` device<-pinned runs at 24.0 GB/s (g1b2-runs/pcie.txt).
// So a cold expert is copied into a dedicated VRAM staging slot and then read as ordinary VRAM.  The staging buffer is
// its own allocation, never a tail of the arena: an earlier attempt staged prompt rows into the arena's tail, which is
// live slots, and produced a degenerate repeating stream (g1b_report.md §2).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "g4_profile.hpp"

namespace slender::models::gemma4 {

/// Where one expert lives: a device slot in the arena, or a pinned host byte range that is DMA-staged on use.
struct G4TierSlot {
    const uint8_t* dev = nullptr;        // the arena slot (resident) or null
    const uint8_t* host = nullptr;       // the pinned copy (cold) or null - the HOST pointer, the one cudaMemcpyAsync takes
    const uint8_t* dev_mapped = nullptr; // device-mapped pointer of the pinned copy (cold) or null
};

/// Cold expert candidate observed during decode/verify for asynchronous overlapped SLRU promotion (ADAPT_FETCH=2).
struct G4ColdCand {
    int32_t layer = 0;
    int32_t expert = 0;
    uint32_t hits = 0;
    uint32_t max_nt = 1;
};

/// The counters a run reports: the wire bytes are the tier's whole result.
struct G4TierStats {
    long long picks = 0;      // expert picks (8 a layer a position)
    long long resident = 0;   // picks that hit a VRAM slot
    long long cold = 0;       // picks that had to be staged
    long long dma_bytes = 0;  // bytes cudaMemcpyAsync moved host -> device for the cold picks
    double rho() const { return picks > 0 ? (double) resident / (double) picks : 0.0; }
};

/// Probes standard shipped locations for `gemma4-30x128.prof`; returns the first readable path, or "" if none found.
std::string g4_find_default_profile();

/// Free VRAM clamped against Windows DXGI local VRAM budget headroom (on Windows WDDM, unless SLENDER_WDDM_BUDGET=0).
/// Optionally writes total card VRAM to `*out_tot` and whether DXGI clamping succeeded to `*out_dxgi_clamped`.
size_t g4_effective_vram_free(size_t* out_tot = nullptr, bool* out_dxgi_clamped = nullptr);

class G4Tier {
public:
    G4Tier() = default;
    ~G4Tier();
    G4Tier(const G4Tier&) = delete;
    G4Tier& operator=(const G4Tier&) = delete;

    /// Opens the profile (auto-probing the shipped default when `profile_path` is empty, or using the built-in layer
    /// order when `profile_path == "none"`), sizes `h` (and optional ~10% SLRU recency tail) from both budgets,
    /// allocates the arena(s) and pins the cold set.  `per_layer` is the byte size of one expert of each layer.
    /// `vram_free` is what cudaMemGetInfo says once the dense set, the state and the cache are allocated.
    bool open(int n_layers, int n_expert, int n_ff, const std::vector<int>& gu_type, const std::vector<int>& d_type,
              const std::vector<size_t>& per_layer, size_t vram_free, size_t reserve_bytes, size_t staging_bytes,
              double host_cap_gib, int want_h, const std::string& profile_path, std::string& err,
              bool enable_slru = true);

    bool on() const { return on_; }
    int h() const { return plan_.h; }
    int n_layers() const { return n_layers_; }
    int n_expert() const { return n_expert_; }
    const G4TierPlan& plan() const { return plan_; }
    const G4Profile& profile() const { return profile_; }
    const G4TierSlot& slot(int layer, int expert) const { return slots_[(size_t) layer * (size_t) n_expert_ + (size_t) expert]; }
    size_t blob(int layer) const { return blob_[(size_t) layer]; }
    /// The layer's pinned cold block's DEVICE mapping (null when every expert of the layer is resident).  The whole-layer
    /// `gate_up` / `down` views need a device-readable home even when nothing of that layer is resident.
    const uint8_t* pinned_dev(int layer) const { return pinned_[(size_t) layer]; }
    int cold_slots() const { return n_expert_; }   // the staging buffer always has room for a whole layer's picks
    /// Current count of experts in `layer` NOT in VRAM (neither static core nor SLRU).  0 => skip D2H sync completely!
    int layer_cold_count(int layer) const { return layer_cold_count_[(size_t) layer]; }
    /// Current fraction of all experts resident in VRAM (static core + active SLRU entries).
    double resident_frac() const {
        const int tot = n_layers_ * n_expert_;
        return tot > 0 ? (double) (tot - total_cold_) / (double) tot : 1.0;
    }
    int slru_slots() const { return slru_slots_; }
    int slru_used() const { return slru_slots_ - slru_free_count_; }
    long long slru_promotions() const { return slru_promotions_; }

    /// The VRAM staging buffer a cold expert is copied into; cold slab i of a layer starts at `stage + i * stage_stride()`.
    uint8_t* stage(int) const { return stage_; }
    size_t stage_bytes() const { return stage_bytes_; }
    /// The slab stride: the widest layer slot, which is what the plan's staging figure assumes.
    size_t stage_stride() const { return stage_stride_; }
    /// The staging slabs' DEVICE addresses, one per cold entry staged concurrently.
    const uint64_t* cold_slabs_host() const { return cold_slab_host_.data(); }
    int cold_slab_count() const { return (int) cold_slab_host_.size(); }

    /// Books one pick (for `rho` and the wire bytes).
    void note(int layer, int expert) {
        ++stats_.picks;
        if (slot(layer, expert).dev) ++stats_.resident;
    }
    /// Books a pick that had to be staged (`bytes` moved over the wire).
    void note_cold(int layer, int expert, size_t bytes) {
        (void) layer;
        (void) expert;
        ++stats_.cold;
        stats_.dma_bytes += (long long) bytes;
    }
    G4TierStats& stats() { return stats_; }
    const G4TierStats& stats() const { return stats_; }
    /// M2/M4: pre-uploaded per-layer device pointer table (`s.dev ? s.dev : s.dev_mapped`), cold flags, cold hit
    /// counters, and GPU stats counters.
    const uint64_t* d_slot_ptrs(int layer) const {
        return d_slot_ptrs_ ? d_slot_ptrs_ + (size_t) layer * (size_t) n_expert_ : nullptr;
    }
    const uint8_t* d_is_cold(int layer) const {
        return d_is_cold_ ? d_is_cold_ + (size_t) layer * (size_t) n_expert_ : nullptr;
    }
    const uint8_t* h_is_cold_pin(int layer) const {
        return h_is_cold_pin_ ? h_is_cold_pin_ + (size_t) layer * (size_t) n_expert_ : nullptr;
    }
    uint32_t* d_cold_hits(int layer) const {
        return d_cold_hits_ ? d_cold_hits_ + (size_t) layer * (size_t) n_expert_ : nullptr;
    }
    unsigned long long* d_stats() const { return d_stats_; }

    /// M4: Inspect `d_cold_hits_` on `compute_stream`, zero it, promote up to `max_promotions` hot cold experts into
    /// free / LRU SLRU slots via `copy_stream`, update `d_slot_ptrs_` + `d_is_cold_` in-place (zero graph recapture),
    /// and sync `copy_stream`.  If `out_window_cold` is non-null, writes the total cold picks observed in this window.
    int maybe_promote(void* compute_stream, void* copy_stream, int max_promotions = 16,
                      long long* out_window_cold = nullptr);
    /// ADAPT_FETCH=2: Non-blocking poll/commit of completed async `copy_stream` SLRU promotions.
    /// Precondition: `compute_stream` is idle (between steps) so `h_is_cold_pin_` and `d_is_cold_` stay race-free.
    int adapt_poll_commit(void* compute_stream, bool force_sync = false);
    /// ADAPT_FETCH=2: Evict LRU/free SLRU slots and launch async H2D DMAs on `copy_stream` for the highest-priority
    /// (high-`nt` / hot) cold candidates so PCIe DMA overlaps with GPU hits + CPU GeGLU misses on the next step.
    /// Precondition: `compute_stream` is idle (between steps).
    int adapt_start_fetch(void* compute_stream, void* copy_stream, const std::vector<G4ColdCand>& cands,
                          int max_fetch = 4);
    bool adapt_inflight() const { return adapt_inflight_; }
    long long adapt_fetches() const { return adapt_fetches_; }
    long long adapt_commits() const { return adapt_commits_; }
    /// Zeroes `d_cold_hits_` asynchronously on `stream` (e.g. on `g4_reset`).
    void reset_cold_hits(void* stream = nullptr);

    /// Lends `slru_arena_` (~550-600 MiB) to transient prefill with zero new WDDM allocation pressure.
    /// Synchronizes streams, evicts all active SLRU slots back to their pinned cold homes (updating device
    /// pointer/cold tables in-place so captured decode graphs stay valid), and returns the raw device buffer.
    /// Opt-out: `SLENDER_G4_SLRU_LEND=0`.
    bool borrow_slru_arena(void*& ptr, size_t& bytes, void* compute_stream = nullptr, void* copy_stream = nullptr);
    /// Returns the previously borrowed SLRU arena after prefill streams have synchronized.
    void return_slru_arena();

    /// Host stats combined with GPU device counters (synced on `stream` if non-null), without mutating host counters.
    G4TierStats combined_stats(void* stream = nullptr) const;
    double arena_gib() const { return arena_gib_; }
    double cold_gib() const { return cold_gib_; }
    /// MiB the reserve was short by, as measured after the open (0 when it was met).  A non-zero value means the caller
    /// must free the tier and re-open with a smaller h: the log line and the budgets are honest either way, but the floor is
    /// a hard rule and a bigger arena than the driver will honour is not a placement, it is a spill waiting to happen.
    size_t shortfall_mib() const { return shortfall_mib_; }
    /// The MiB of arena to give back before the next attempt (the shortfall plus a margin for the allocator's own move).
    size_t shrink_mib() const { return shrink_mib_; }
    /// One line for the open log: `h`, resident/cold counts, both footprints and which budget bound `h`.
    std::string line() const;

private:
    enum class SlruState : uint8_t { Free = 0, Active = 1, Inflight = 2 };
    struct SlruEntry {
        int32_t layer = -1;
        int32_t expert = -1;
        uint64_t last_used_tick = 0;
        SlruState state = SlruState::Free;
    };
    void free_all();
    bool on_ = false;
    int n_layers_ = 0, n_expert_ = 0, n_ff_ = 0;
    G4Profile profile_;
    G4TierPlan plan_;
    std::vector<size_t> blob_;
    std::vector<G4TierSlot> slots_;
    std::vector<uint8_t> is_core_;
    std::vector<int32_t> expert_slru_slot_;
    std::vector<int> layer_cold_count_;
    int total_cold_ = 0;
    std::vector<uint8_t*> pinned_;       // one block a layer, (n_expert - lay_h[l]) slots
    std::vector<uint8_t*> pinned_host_;  // the host addresses of the same blocks (used for the DMA source)
    uint8_t* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    uint8_t* slru_arena_ = nullptr;
    size_t slru_bytes_ = 0;
    int slru_slots_ = 0;
    int slru_free_count_ = 0;
    bool slru_borrowed_ = false;
    uint64_t slru_tick_ = 0;
    long long slru_promotions_ = 0;
    std::vector<SlruEntry> slru_table_;
    void* ev_adapt_done_ = nullptr;
    bool adapt_inflight_ = false;
    std::vector<int> adapt_inflight_slots_;
    long long adapt_fetches_ = 0;
    long long adapt_commits_ = 0;
    uint8_t* stage_ = nullptr;
    size_t stage_bytes_ = 0;
    size_t stage_stride_ = 0;
    std::vector<uint64_t> cold_slab_host_;  // the staging slabs' device addresses, one per cold expert of the widest layer
    double arena_gib_ = 0, core_arena_gib_ = 0, slru_arena_gib_ = 0, cold_gib_ = 0;
    size_t shortfall_mib_ = 0, shrink_mib_ = 0;
    size_t slot_bytes_max_ = 0;
    G4TierStats stats_;
    uint64_t* d_slot_ptrs_ = nullptr;
    uint8_t* d_is_cold_ = nullptr;
    uint32_t* d_cold_hits_ = nullptr;
    unsigned long long* d_stats_ = nullptr;
    uint64_t* h_slot_ptrs_pin_ = nullptr;
    uint8_t* h_is_cold_pin_ = nullptr;
    uint32_t* h_cold_hits_pin_ = nullptr;
};

}  // namespace slender::models::gemma4

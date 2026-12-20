// src/models/gemma4/g4_profile.hpp - where this model's routed experts live between the card and host RAM (G1b-2).
//
// The tier is a per-layer rank, not a per-layer count: a profile is a list of (layer, expert) pairs, best first, and `h`
// is how many of that list are resident.  Two budgets decide `h`, and BOTH are binding on a 12 GB card:
//
//   * VRAM: the arena holds one slot per resident expert, plus the 1,024 MiB the card must keep free, plus the prompt
//     staging a chunked prefill needs.  The plan's §4.2 table sized only this one.
//   * pinned host RAM: every expert of the layer that is NOT resident keeps a pinned, device-mapped copy, because the
//     cold experts are read over PCIe inside the same step.  g1b measured the cold set at 9.19 GiB for h = 40 and
//     6.89 GiB for h = 62, against a 7.5 GiB cap - so with h below ~56 the OPEN fails, and an h chosen from VRAM alone
//     would be silently unreachable.
//
// Per-layer slot sizing is why this header exists at all: layer 29's expert is 529.4 MiB / 128 = 4.14 MiB (its down
// projection is Q8_0 where the other 29 layers are Q5_1, which is the file's own choice of a higher precision for the
// last layer), and the other 29 are 3.55 MiB.  One arena with one stride would pay 4.14 MiB for all 3,840 slots.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace slender::models::gemma4 {

/// One routed expert of one layer, as the file places it: `index` is `l * n_expert + e` in the flat table.
struct G4ExpertRef {
    int32_t layer = 0, expert = 0;
    int64_t index = 0;
};

/// The ranked table: a list of pairs best first, plus the slot count it was written for.  This is basalt's
/// `data/profiles/gemma4-30x128.prof` format (a 5 x u32 header - version, layers, experts, slots, ranked - then
/// `ranked` pairs of u16 layer, u16 expert).  The tag "G4P1" in front of it is this module's own, so a file that is not a
/// profile is rejected by its first four bytes instead of by a count.
class G4Profile {
public:
    static constexpr uint32_t kVersion = 1;
    static constexpr char kMagic[4] = {'G', '4', 'P', '1'};

    int n_layers = 0, n_expert = 0, slots = 0;
    std::vector<G4ExpertRef> ranked;   // best first, one entry per (layer, expert) the file ranked

    /// Rank of every expert in the flat table (-1: not ranked).  Filled by `finalize`.
    std::vector<int32_t> rank;

    /// Loads a profile and checks its geometry against the model.  Without a magic the file is read as basalt's own
    /// header-and-pairs layout (offset 0), which is what lets the committed profile be reused as-is; with it, the magic and
    /// then that same header follow.  `err` is one line for the log.
    bool load(const std::string& path, int want_layers, int want_expert, std::string& err);

    /// Validates a ranked list this module built itself (the built-in order: by layer, then by expert).
    bool assign(std::vector<G4ExpertRef> r, int want_layers, int want_expert, int want_slots, std::string& err);

    /// The built-in order for a checkpoint with no profile: layer 0 expert 0 first, then expert 1, ...  This is the order
    /// g4ref's placement already produced (layer by layer, whole layers), so a run with a profile that keeps whole layers
    /// and one without agree slot for slot and the logits are comparable.
    static std::vector<G4ExpertRef> by_layer(int n_layers, int n_expert);

    /// How many experts of `layer` come before `h` in the ranking; and whether expert `e` of layer `l` is inside it.
    int resident_in_layer(int layer, int h) const;
    bool resident(int layer, int expert, int h) const { return rank[(size_t) layer * n_expert + expert] >= 0 && rank[(size_t) layer * n_expert + expert] < h; }

private:
    void finalize(std::string& err);
};

/// One arena slot's geometry: the byte size of this layer's expert, and where the arena's copy of it starts.
struct G4TierLayer {
    size_t blob = 0;      // bytes of one expert of this layer (gate_up then down, 256-byte aligned)
    size_t slot_off = 0;  // first slot in the arena (the number of resident experts of the layers before it)
    int h = 0;            // resident experts of this layer
};

/// The budget decision, logged at open so the run can be reproduced from its own output.
struct G4TierPlan {
    int h = 0;                 // resident static-core experts (top `h` ranks in the profile)
    int resident = 0;          // static-core resident experts
    int cold = 0;              // non-core experts (pinned in host RAM; eligible for SLRU caching when enabled)
    int slru_slots = 0;        // M4: uniform-stride dynamic SLRU recency tail slots carved from arena
    size_t slru_bytes = 0;     // M4: VRAM bytes of the dynamic SLRU tail arena
    double slru_gib = 0;       // M4: GiB of the dynamic SLRU tail arena
    double arena_gib = 0;      // VRAM the static-core slots take
    double cold_gib = 0;       // pinned host RAM the cold copies take
    double vram_free_gib = 0;  // cudaMemGetInfo before the arena was sized
    double host_cap_gib = 0;       // effective pinned host RAM cap used by this plan
    double host_cap_base_gib = 0;  // initial (pre-relaxation) pinned host RAM cap
    double host_avail_gib = 0;     // available physical host RAM observed in auto mode (0 if explicit/unknown)
    bool host_cap_auto = false;    // true when auto --host-cap (<= 0.0) was requested
    bool host_cap_relaxed = false; // true when auto --host-cap was relaxed above base cap to fit cold set
    size_t slot_bytes_min = 0, slot_bytes_max = 0;
    size_t stage_bytes = 0;    // the cold-staging buffer the plan's h implies (a dedicated allocation, never the arena)
    std::vector<int> lay_h;    // static-core resident experts, per layer, for the ranking this plan was made for
    std::string why;           // the one line that says which budget bound it
};

/// Queries OS total and currently available physical RAM in GiB (returns true when `avail_gib > 0`).
bool g4_query_host_memory_gib(double& total_gib, double& avail_gib);

/// Pure sizing rule behind `g4_resolve_host_cap_gib`, exposed for deterministic unit tests:
///   - `avail_gib <= 0`             -> `7.5 GiB` fallback
///   - `<= 36 GiB` total system RAM -> `max(min(avail - 5.0, 0.60 * avail, 12.0), min(0.40 * avail, 7.5))` GiB
///     (leaves >= 5 GiB unpinned for OS/WDDM/app working set while giving 32 GB PCs ~8.4-12 GiB at 14-20 GiB free)
///   - `> 36 GiB` total system RAM  -> `min(0.45 * avail_gib, 24.0)` GiB
double g4_compute_auto_host_cap_gib(double total_gib, double avail_gib);

/// Safe emergency relaxation ceiling when auto `--host-cap` cannot fit the VRAM-maximizing cold expert set under the
/// base auto cap: `max(base, min(avail - 3.0, 0.75 * avail, hard_max))` where `hard_max` is `14.0 GiB` on `<= 36 GiB`
/// RAM and `24.0 GiB` on `> 36 GiB` RAM (never relaxes when `avail_gib <= 0`).
double g4_compute_auto_host_cap_ceiling_gib(double total_gib, double avail_gib);

/// Resolves `--host-cap` when `requested_gib <= 0.0` ("auto") by querying OS physical RAM and applying
/// `g4_compute_auto_host_cap_gib`.  When `requested_gib > 0.0`, honors `requested_gib` strictly.
double g4_resolve_host_cap_gib(double requested_gib);

/// Sizes `h` from both budgets, for a GIVEN ranking.  `per_layer` holds the byte size of one expert of each layer (its own
/// down type, so layer 29 is larger).  `rank` is the profile's per-(layer, expert) rank, -1 for an expert it does not
/// rank; `h` is how many of those ranks are resident, so the per-layer counts follow from the ranking and are NOT
/// uniform - a routing profile concentrates experts in the layers that use them, which is exactly the freedom the
/// whole-layer placement does not have.  When `host_cap_gib <= 0.0` (auto), uses `g4_compute_auto_host_cap_gib` and, if
/// the VRAM-fitting cold set exceeds that base cap, gracefully relaxes up to `g4_compute_auto_host_cap_ceiling_gib`
/// (taking at most `cold_gib_of(h_vram) + 0.15` GiB) instead of refusing to start; explicit `host_cap_gib > 0.0` is
/// always strictly enforced.  When `recency_frac > 0` and there are cold experts (`cold > 0`, `resident >= 64`), carves
/// up to `recency_frac` of the arena bytes into uniform `slot_bytes_max`-stride SLRU slots while strictly respecting
/// both VRAM (`reserve_bytes`) and pinned host RAM (`host_cap_gib`) budgets.  Optional `host_total_gib` /
/// `host_avail_gib` override OS RAM queries for deterministic unit tests when `>= 0.0`.
G4TierPlan g4_plan_tier(int n_layers, int n_expert, const std::vector<size_t>& per_layer, const std::vector<int32_t>& rank,
                        size_t vram_free, size_t reserve_bytes, size_t staging_bytes, double host_cap_gib, int want_h = -1,
                        int want_slots = -1, double recency_frac = 0.0,
                        double host_total_gib = -1.0, double host_avail_gib = -1.0);

}  // namespace slender::models::gemma4

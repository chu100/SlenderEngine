// src/models/nemochonk/nc_prefill_seed.hpp - Phase 3B.5a: pure-CPU prefill-guided domain-warm VRAM seeding plan.
//
// Given exact per-(MoE layer, expert) activation counts accumulated during `forward_chunk_batched`, pick:
//  * the RAM retention set: the top `retain_per_layer` experts of every MoE layer (balanced across all layers, so
//    early layers cannot be evicted wholesale by late layers), and
//  * the VRAM seed set: a guaranteed per-layer floor plus a global frequency fill (capped at the per-layer retention
//    set when one exists, so every seeded expert is already pinned in RAM and the seed is a pure H2D pass).
// The selection is deterministic (count desc, then layer asc, then expert asc) and CPU-only, so it is unit-testable
// without a GPU.
#pragma once

#include <cstdint>
#include <vector>

namespace slender::nemochonk {

/// Quota derivation shared by the engine and the tests.
///  - `reserve`: RAM slots kept free for the in-flight layer's prefetch (at least one full expert set) and decode
///    streaming/lookahead headroom; `max(n_experts, ram_slots / 5)`.
///  - `retain_per_layer`: (ram_slots - reserve) / n_layers, clamped to [0, n_experts]; 0 when the cache is too small.
void nc_prefill_seed_quota(int n_layers, int n_experts, int ram_slots, int* out_reserve, int* out_retain_per_layer);

struct NcPrefillSeedPlan {
    std::vector<int32_t> vram_blocks;     ///< MoE ordinal of each VRAM seed key, best-ranked first
    std::vector<int32_t> vram_experts;    ///< expert id of each VRAM seed key (parallel to vram_blocks)
    std::vector<int32_t> ram_blocks;      ///< MoE ordinal of each RAM-retained key
    std::vector<int32_t> ram_experts;     ///< expert id of each RAM-retained key (parallel to ram_blocks)
    uint64_t vram_predicted_hits = 0;     ///< sum of counts over the VRAM seed set
    uint64_t total_counts = 0;            ///< sum of all counts in the input
    int retain_per_layer = 0;             ///< RAM retention quota used
    int vram_floor_per_layer = 0;         ///< guaranteed VRAM slots per layer before the global fill
};

/// Builds the plan from `counts[layer * n_experts + expert]`.  `vram_slots` is the full post-restore VRAM expert
/// cache capacity.  Only keys with count > 0 are ever selected; a layer with no traffic contributes nothing.
NcPrefillSeedPlan nc_build_prefill_seed_plan(const uint32_t* counts, int n_layers, int n_experts, int vram_slots,
                                             int ram_slots);

}  // namespace slender::nemochonk

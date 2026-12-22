// src/models/nemochonk/nc_prefill_seed.cpp - Phase 3B.5a prefill-guided VRAM seed / RAM retention selector.
#include "nc_prefill_seed.hpp"

#include <algorithm>
#include <cstddef>

namespace slender::nemochonk {

void nc_prefill_seed_quota(int n_layers, int n_experts, int ram_slots, int* out_reserve, int* out_retain_per_layer) {
    int reserve = 0;
    int retain = 0;
    if (n_layers > 0 && n_experts > 0 && ram_slots > 0) {
        reserve = std::max(n_experts, ram_slots / 5);
        if (reserve > ram_slots) reserve = ram_slots;
        retain = (ram_slots - reserve) / n_layers;
        if (retain < 0) retain = 0;
        if (retain > n_experts) retain = n_experts;
    }
    if (out_reserve != nullptr) *out_reserve = reserve;
    if (out_retain_per_layer != nullptr) *out_retain_per_layer = retain;
}

NcPrefillSeedPlan nc_build_prefill_seed_plan(const uint32_t* counts, int n_layers, int n_experts, int vram_slots,
                                             int ram_slots) {
    NcPrefillSeedPlan plan;
    if (counts == nullptr || n_layers <= 0 || n_experts <= 0 || vram_slots <= 0) return plan;
    const size_t total_keys = (size_t) n_layers * (size_t) n_experts;

    int reserve = 0;
    int retain = 0;
    nc_prefill_seed_quota(n_layers, n_experts, ram_slots, &reserve, &retain);
    plan.retain_per_layer = retain;

    // Global candidate order: count desc, layer asc, expert asc.  This is also the within-layer order (count desc,
    // expert asc) because the layer tie-break only separates different layers.
    std::vector<int32_t> keys;
    keys.reserve(total_keys);
    uint64_t total = 0;
    for (size_t i = 0; i < total_keys; ++i) {
        if (counts[i] > 0) {
            keys.push_back((int32_t) i);
            total += counts[i];
        }
    }
    plan.total_counts = total;
    std::sort(keys.begin(), keys.end(), [&](int32_t a, int32_t b) {
        const uint32_t ca = counts[(size_t) a];
        const uint32_t cb = counts[(size_t) b];
        if (ca != cb) return ca > cb;
        const int la = a / n_experts, lb = b / n_experts;
        if (la != lb) return la < lb;
        return a < b;
    });

    // Per-layer rank of each key (0 = hottest of its layer); 0xFFFF means unused.
    std::vector<uint16_t> rank(total_keys, 0xFFFFu);
    std::vector<int32_t> per_layer_count((size_t) n_layers, 0);
    for (int32_t k : keys) {
        const int layer = k / n_experts;
        rank[(size_t) k] = (uint16_t) per_layer_count[(size_t) layer]++;
    }

    // Guaranteed per-layer VRAM floor: half the average layer share (at least 1), but never more than the layer's
    // used experts and the RAM-retained set when retention exists (so the seed is RAM-resident).
    int floor_per_layer = std::max(1, vram_slots / (2 * n_layers));
    if (floor_per_layer > n_experts) floor_per_layer = n_experts;
    if (retain > 0 && floor_per_layer > retain) floor_per_layer = retain;
    plan.vram_floor_per_layer = floor_per_layer;
    const int per_layer_cap = (retain > 0) ? std::max(retain, floor_per_layer) : n_experts;

    std::vector<uint8_t> picked(total_keys, 0);
    auto add_vram = [&](int32_t k) {
        if (picked[(size_t) k]) return;
        picked[(size_t) k] = 1;
        plan.vram_blocks.push_back((int32_t) (k / n_experts));
        plan.vram_experts.push_back((int32_t) (k % n_experts));
        plan.vram_predicted_hits += counts[(size_t) k];
    };
    // 1) per-layer floor
    for (int32_t k : keys) {
        if ((int) plan.vram_blocks.size() >= vram_slots) break;
        const int layer = k / n_experts;
        if ((int) rank[(size_t) k] < floor_per_layer) add_vram(k);
    }
    // 2) global frequency fill among rank < per_layer_cap (so early layers keep their floor and, with retention,
    //    every seed key is RAM-resident).
    for (int32_t k : keys) {
        if ((int) plan.vram_blocks.size() >= vram_slots) break;
        if ((int) rank[(size_t) k] < per_layer_cap) add_vram(k);
    }

    // RAM retention: top `retain` experts of every layer (count > 0), layer order, rank order.
    if (retain > 0) {
        plan.ram_blocks.reserve((size_t) n_layers * (size_t) retain);
        plan.ram_experts.reserve((size_t) n_layers * (size_t) retain);
        for (int32_t k : keys) {
            const int layer = k / n_experts;
            if ((int) rank[(size_t) k] < retain) {
                plan.ram_blocks.push_back((int32_t) layer);
                plan.ram_experts.push_back((int32_t) (k % n_experts));
            }
        }
    }
    return plan;
}

}  // namespace slender::nemochonk

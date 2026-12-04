// src/models/gemma4/g4_tier.cpp - the per-expert arena, the pinned cold set and the ranks (G1b-2).
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "g4_tier.hpp"

namespace strata::models::gemma4 {

namespace {
constexpr size_t kAlign = 256;
inline size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

void ck(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "g4: tier: %s failed: %s (%s:%d)\n", what, cudaGetErrorString(e), __FILE__, line);
        std::exit(1);
    }
}
#define TCK(x) ck((x), #x, __LINE__)
}  // namespace

G4Tier::~G4Tier() { free_all(); }

void G4Tier::free_all() {
    if (arena_) cudaFree(arena_);
    arena_ = nullptr;
    for (uint8_t* p : pinned_host_)
        if (p) cudaFreeHost(p);
    pinned_host_.clear();
    pinned_.clear();
    if (stage_) cudaFree(stage_);
    stage_ = nullptr;
    if (d_slot_ptrs_) cudaFree(d_slot_ptrs_);
    d_slot_ptrs_ = nullptr;
    if (d_is_cold_) cudaFree(d_is_cold_);
    d_is_cold_ = nullptr;
    if (d_stats_) cudaFree(d_stats_);
    d_stats_ = nullptr;
}

bool G4Tier::open(int n_layers, int n_expert, int n_ff, const std::vector<int>& gu_type, const std::vector<int>& d_type,
                  const std::vector<size_t>& per_layer, size_t vram_free, size_t reserve_bytes, size_t staging_bytes,
                  double host_cap_gib, int want_h, const std::string& profile_path, std::string& err) {
    // The blob geometry comes from the SAME helper the grouped kernels use, so the arena slot and the kernel's idea of an
    // expert cannot disagree: gate/up rows, then down rows, each row the type's own block layout.
    (void) gu_type;
    (void) d_type;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    n_ff_ = n_ff;
    blob_.assign((size_t) n_layers, 0);
    for (int l = 0; l < n_layers; ++l) blob_[(size_t) l] = align_up(per_layer[(size_t) l], kAlign);

    // ---- the ranking
    if (!profile_path.empty()) {
        if (!profile_.load(profile_path, n_layers, n_expert, err)) return false;
    } else {
        if (!profile_.assign(G4Profile::by_layer(n_layers, n_expert), n_layers, n_expert, n_layers * n_expert, err))
            return false;
    }
    // ---- both budgets, for THIS ranking (a routing profile concentrates experts, so per-layer counts differ)
    plan_ = g4_plan_tier(n_layers, n_expert, blob_, profile_.rank, vram_free, reserve_bytes, staging_bytes, host_cap_gib,
                         want_h, 0);
    if (plan_.h <= 0) {
        err = "g4: the tier has no room for a single expert\n  " + plan_.why;
        return false;
    }

    // ---- the VRAM arena: one slot per resident expert, per layer's own size
    const int h = plan_.h;
    const std::vector<int>& lay_h = plan_.lay_h;
    if (arena_) TCK(cudaFree(arena_));
    arena_ = nullptr;
    // The arena is a single allocation so its slots are one contiguous range, but every slot's offset is that layer's
    // own `blob` - which is the whole reason a per-layer slot size exists (layer 29's expert is 4.14 MiB, the rest 3.55).
    size_t arena_bytes = 0;
    for (int l = 0; l < n_layers; ++l) arena_bytes += (size_t) lay_h[(size_t) l] * blob_[(size_t) l];
    arena_bytes = align_up(arena_bytes, 4096);
    if (arena_bytes == 0) {
        err = "g4: the tier arena would be empty";
        return false;
    }
    TCK(cudaMalloc((void**) &arena_, arena_bytes));
    TCK(cudaMemset(arena_, 0, arena_bytes));
    arena_bytes_ = arena_bytes;
    std::vector<size_t> lay_off((size_t) n_layers, 0);
    {
        size_t at = 0;
        for (int l = 0; l < n_layers; ++l) {
            lay_off[(size_t) l] = at;
            at += (size_t) lay_h[(size_t) l] * blob_[(size_t) l];
        }
    }
    // ---- the pinned cold set: every expert that is not resident, one copy, device-mapped
    for (uint8_t* p : pinned_host_)
        if (p) cudaFreeHost(p);
    pinned_host_.assign((size_t) n_layers, nullptr);
    pinned_.assign((size_t) n_layers, nullptr);
    double cold_gib = 0;
    for (int l = 0; l < n_layers; ++l) {
        const int n_cold = n_expert - lay_h[(size_t) l];
        if (n_cold <= 0) continue;
        const size_t nb = (size_t) n_cold * blob_[(size_t) l];
        void* hp = nullptr;
        TCK(cudaHostAlloc(&hp, nb, cudaHostAllocMapped));
        std::memset(hp, 0, nb);
        void* dp = nullptr;
        TCK(cudaHostGetDevicePointer(&dp, hp, 0));
        pinned_host_[(size_t) l] = (uint8_t*) hp;
        pinned_[(size_t) l] = (uint8_t*) dp;
        cold_gib += (double) nb / (double) (1 << 30);
    }
    // ---- the slot table: a resident expert's arena byte, or its pinned byte; never both
    slots_.assign((size_t) n_layers * (size_t) n_expert, {});
    for (int l = 0; l < n_layers; ++l) {
        const int want_res = lay_h[(size_t) l];
        int r = 0, c = 0;
        // The resident slots are the layer's top `want_res` RANKS: the ranking is what the plan sized, so the two must
        // agree (a layer with 100 resident experts may have them anywhere in 0..127).
        for (int e = 0; e < n_expert; ++e) {
            const int64_t idx = (int64_t) l * n_expert + e;
            G4TierSlot& s = slots_[(size_t) idx];
            const int32_t rk = profile_.rank[(size_t) idx];
            if (rk >= 0 && rk < h) {
                s.dev = arena_ + lay_off[(size_t) l] + (size_t) r * blob_[(size_t) l];
                s.dev_mapped = nullptr;
                ++r;
            } else {
                // cold: its own pinned byte, `c` slabs in
                s.host = pinned_host_[(size_t) l] + (size_t) c * blob_[(size_t) l];
                s.dev_mapped = pinned_[(size_t) l] + (size_t) c * blob_[(size_t) l];
                ++c;
            }
        }
        if (r != want_res) {
            err = "g4: the tier's slot table does not match its resident count";
            return false;
        }
    }
    // ---- the staging buffer a cold expert is DMA-copied into, BEFORE the expert kernel reads it.  Its own allocation:
    // g1b's prompt stage took the arena's tail (live slots) and corrupted the stream.  `g4_plan_tier` sized h together with
    // a cold set's worth of it; the ENTRY SLABS below need at least the model's top-k, so the buffer is the larger of the
    // two.  (The plan's figure comes from the cold count it admitted; top_k is the most a step can use at once.)
    if (stage_) TCK(cudaFree(stage_));
    stage_ = nullptr;
    stage_stride_ = 0;
    for (size_t b : blob_) stage_stride_ = std::max(stage_stride_, b);
    // The buffer holds the plan's cold bound of slabs (a layer's whole cold set); a step's entries index into the FIRST
    // `n_slab_count` of them, which is the model's top-k and always fits inside that bound.
    stage_bytes_ = std::max(plan_.stage_bytes, align_up(stage_stride_ * (size_t) 16, 4096));
    TCK(cudaMalloc((void**) &stage_, stage_bytes_));
    TCK(cudaMemset(stage_, 0, stage_bytes_));

    // ---- the cold experts' STAGING SLABS, one argument each, so two cold picks of a step never share one.  `experts()`
    // stages entry `e` into slab `e` and then hands the grouped kernel that address.
    cold_slab_host_.assign((size_t) 16, 0);
    for (size_t i = 0; i < cold_slab_host_.size(); ++i) cold_slab_host_[i] = (uint64_t) (stage_ + i * stage_stride_);

    // ---- M2: pre-uploaded per-layer device pointer table + cold mask + GPU stats counters (zero host round-trips).
    if (d_slot_ptrs_) TCK(cudaFree(d_slot_ptrs_));
    if (d_is_cold_) TCK(cudaFree(d_is_cold_));
    if (d_stats_) TCK(cudaFree(d_stats_));
    d_slot_ptrs_ = nullptr;
    d_is_cold_ = nullptr;
    d_stats_ = nullptr;
    {
        const size_t n_slots = (size_t) n_layers * (size_t) n_expert;
        std::vector<uint64_t> h_ptrs(n_slots, 0);
        std::vector<uint8_t> h_cold(n_slots, 0);
        for (size_t idx = 0; idx < n_slots; ++idx) {
            const G4TierSlot& s = slots_[idx];
            h_ptrs[idx] = s.dev ? (uint64_t) s.dev : (uint64_t) s.dev_mapped;
            h_cold[idx] = s.dev ? 0u : 1u;
        }
        TCK(cudaMalloc((void**) &d_slot_ptrs_, n_slots * sizeof(uint64_t)));
        TCK(cudaMemcpy(d_slot_ptrs_, h_ptrs.data(), n_slots * sizeof(uint64_t), cudaMemcpyHostToDevice));
        TCK(cudaMalloc((void**) &d_is_cold_, n_slots * sizeof(uint8_t)));
        TCK(cudaMemcpy(d_is_cold_, h_cold.data(), n_slots * sizeof(uint8_t), cudaMemcpyHostToDevice));
        TCK(cudaMalloc((void**) &d_stats_, 3 * sizeof(unsigned long long)));
        TCK(cudaMemset(d_stats_, 0, 3 * sizeof(unsigned long long)));
    }

    on_ = true;
    arena_gib_ = (double) arena_bytes / (double) (1 << 30);
    cold_gib_ = cold_gib;
    plan_.arena_gib = arena_gib_;
    plan_.cold_gib = cold_gib;
    // ---- THE RESERVE IS CHECKED, NOT PREDICTED.  The plan subtracts a measured allocator overhead, but the charge moves
    // with the exact allocation, so the honest gate is cudaMemGetInfo once everything is on the card.  A breach returns
    // `shortfall` (the MiB to give back) and the CALLER re-opens with a smaller h - rebuilding a slot table in place would
    // have to move live arena bytes, and a re-open is a load-time cost, not a per-token one.
    {
        size_t fr = 0, tot = 0;
        TCK(cudaMemGetInfo(&fr, &tot));
        if (fr < reserve_bytes) {
            shortfall_mib_ = (reserve_bytes - fr) >> 20;
            const size_t per_slot = std::max<size_t>(slot_bytes_max_ == 0 ? 4 : slot_bytes_max_ / (size_t) (1 << 20), 1);
            shrink_mib_ = shortfall_mib_ + 8 + (size_t) (shortfall_mib_ / 16);   // + a little, because the charge moves
            (void) per_slot;
            return true;   // open succeeded, but the caller must shrink and try again
        }
        shortfall_mib_ = 0;
    }
    return true;
}


G4TierStats G4Tier::combined_stats(void* stream) const {
    G4TierStats out = stats_;
    if (d_stats_) {
        if (stream) TCK(cudaStreamSynchronize((cudaStream_t) stream));
        unsigned long long gpu[3] = {0, 0, 0};
        TCK(cudaMemcpy(gpu, d_stats_, sizeof(gpu), cudaMemcpyDeviceToHost));
        out.picks += (long long) gpu[0];
        out.cold += (long long) gpu[1];
        out.resident += (long long) (gpu[0] - gpu[1]);
        out.dma_bytes += (long long) gpu[2];
    }
    return out;
}

std::string G4Tier::line() const {
    char b[640];
    std::snprintf(b, sizeof b,
                  "tier: %s; %d of %d experts resident (%d cold), arena %.2f GiB, cold set %.2f GiB pinned, staging "
                  "%.1f MiB",
                  plan_.why.c_str(), plan_.resident, n_layers_ * n_expert_, plan_.cold, arena_gib_, cold_gib_,
                  (double) stage_bytes_ / 1048576.0);
    return b;
}

}  // namespace strata::models::gemma4

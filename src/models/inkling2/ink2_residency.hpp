// src/models/inkling2/ink2_residency.hpp - where Inkling 2's experts live (MR-7b + Queue 3 8-12 GB unlock).
//
// 13,385.25 MiB (GGUF) / 13,122.00 MiB (native NVFP4) of experts do not fit a 8-12 GB card, so the placement is a
// policy, not an accident:
//
//   * **The loop core (physical layers 6..17, 6,561.00 MiB) is placed FIRST** because every token walks it three
//     times (36 of 48 logical slots).  On >= 10 GB cards all 12 core layers are 100 % VRAM-resident; on tighter
//     8 GB cards (`room < 6,500 MiB`), any loop-core layers that do not fit whole spill cleanly into the pinned
//     mapped host arena (`Residency::Pinned`) and are managed per-expert by `ExpertCache` alongside outer layers.
//   * **Outer layers are placed in priority order L20, L21, L22, L23, L0..L5, L18, L19**, each one whole or not at
//     all, into whatever VRAM is left after the loop core and staging buffer.  L20/L21 go first because their
//     Q5_K/Q5_0 experts (in GGUF) have no fast CPU dot (`kq256_supported` covers 12/7/8, the IQ paths 16..23), so
//     spilling them costs the most.
//   * **The rest live in one pinned host arena** (`cudaHostAllocMapped | cudaHostAllocPortable`), sized once at open.
//     A spilled expert is read from there: via `ExpertCache` / UVA (decode) or streaming copies (prefill).
//   * **The staging buffer is permanent and adaptively sized:**
//       - 0 MiB when all 24 layers fit whole in VRAM;
//       - 576 MiB (2 x 288 MiB contiguous `stage_base_`, 134 Prompt-Loan slots, 1-DMA whole-layer prefill) when
//         `room >= 8,500 MiB` (12-16 GB);
//       - 256 MiB (2 x 128 MiB contiguous `stage_base_`, 59 Prompt-Loan slots) when `room >= 6,500 MiB` (10 GB);
//       - 128 MiB (2 x 64 MiB contiguous `stage_base_`, 29 Prompt-Loan slots) when `room < 6,500 MiB` (8 GB).
//     Nothing in a prefill or a decode frees a resident layer, so there is no release/re-upload churn and no
//     allocator churn for the graph to trip over.
//
// The budget is measured, not assumed: `cudaMemGetInfo` at open, minus the reserve and the context, minus everything
// this file has already committed.  Every number the plan quotes is reported by `report()` so a run can be checked
// against it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata {
class GgufModel;
namespace inkling2native {
class NativeSource;
}
}

namespace strata::ink2gpu {

/// Query available & total host physical RAM (Windows: GlobalMemoryStatusEx min(ullAvailPhys, ullAvailPageFile);
/// Linux: /proc/meminfo MemAvailable/MemTotal). Returns false if unavailable.
bool query_host_ram(size_t& avail_bytes, size_t& total_bytes);

/// Where one physical layer's expert pair lives.
enum class Residency : int {
    Vram = 0,       ///< resident: one device buffer, both tensors
    Pinned = 1,     ///< the pinned arena: read by the CPU (decode) or copied to the staging buffer (prefill)
    Missing = 2,    ///< the file has no expert tensors for this layer (never happens in this model)
};

/// One physical layer's experts.
struct LayerExperts {
    Residency where = Residency::Missing;
    void* dev = nullptr;          ///< VRAM base (gu at 0, dn at gu_bytes) when `where == Vram`
    const uint8_t* host = nullptr;  ///< the pinned base as the CPU sees it
    const uint8_t* devmap = nullptr;   ///< the same memory as the GPU sees it (UVA alias), for the kernels
    int gu_type = 0, dn_type = 0;
    int gu_out = 0, dn_out = 0;   ///< rows of ONE EXPERT's gate/up (2 x NFF) and down (NE) matrices
    size_t gu_bytes = 0, dn_bytes = 0;
    size_t row_gu = 0, row_dn = 0;
    /// NVFP4's per-expert {s_gate, s_up, s_dn} from `ffn_gate_up_exps.scale` / `ffn_down_exps.scale` (null when the
    /// layer has none: L20..L23).  Device pointers for a resident layer, host pointers for a pinned one.
    const float* s_gu = nullptr;
    const float* s_dn = nullptr;
    bool s_dev = false;           ///< the scales above are device pointers
};

/// The staging buffers' size: two buffers of `kStageMiB` each, for a sub-batch of experts (the plan's 2 x 280-300 MiB
/// for 64-expert sub-batches).  A whole layer pair (546-668 MiB) is *not* staged: a prefill copies the experts it needs
/// into these in sub-batches, which is what keeps the buffer small enough to reserve permanently.
constexpr size_t kStageMiB = 288;

/// The placement, and the buffers it needs.
class ResidencyMap {
public:
    /// Plan and allocate.  `gm` is the loaded file; `room` is the VRAM budget this module may use for experts and the
    /// staging buffers together (already net of the dense weights, the 48 slots' state, the workspace and the reserve).
    /// Returns false with `why` when neither pinned nor pageable host storage can be taken; the caller then runs host-only.
    bool open(const strata::GgufModel& gm, size_t room, std::string& why);
    /// Streaming native checkpoint overload: reads expert geometry from `ns` without materializing any expert bytes first.
    bool open(const strata::inkling2native::NativeSource& ns, size_t room, std::string& why);
    void close();

    /// The layers (indexed by physical layer 0..23).
    const LayerExperts& layer(int phys) const { return layers_[(size_t) phys]; }
    bool resident(int phys) const { return layers_[(size_t) phys].where == Residency::Vram; }

    /// The two staging buffers (each `staging_pair_bytes`; nullptr when the budget did not allow them).
    /// Allocated as one contiguous `vram_staging_` block so prefill can DMA a whole 546.75 MiB pinned NVFP4 layer
    /// into `stage(0)` in a single `cudaMemcpyAsync`, while decode Prompt Loan still addresses `stage(0)` / `stage(1)`.
    uint8_t* stage(int i) const { return stage_[i]; }
    size_t staging_bytes() const { return vram_staging_; }
    /// The bytes of ONE buffer (the pair is two of these): what a single staged sub-batch has to fit in.
    size_t staging_pair_bytes() const { return vram_staging_ / 2; }
    bool staging() const { return stage_[0] != nullptr; }
    bool staging_contiguous() const { return stage_base_ != nullptr && stage_[1] != nullptr; }

    /// Copy a pinned layer's pair into a staging buffer (prefill).
    void stage_layer(int phys, int which, void* stream) const;

    /// What it took, for the report.
    size_t vram_experts() const { return vram_experts_; }
    size_t pinned_experts() const { return pinned_experts_; }
    size_t pinned_arena() const { return pinned_arena_; }
    const uint8_t* arena_base() const { return arena_base_; }
    const std::vector<int>& vram_layers() const { return vram_layers_; }
    const std::vector<int>& pinned_layers() const { return pinned_layers_; }
    const std::string& note() const { return note_; }
    /// Human-readable placement summary (includes loop-core spill diagnostic when active).
    const std::string& describe() const { return note_; }
    /// True when one or more loop-core layers (`L6..L17`) spilled to the pinned mapped host arena.
    bool has_pinned_core() const { return has_pinned_core_; }
    /// True when one or more spilled layers fell back to pageable host RAM (`L.devmap == nullptr`).
    bool has_pageable_layers() const { return has_pageable_layers_; }

    /// MR-7c P8 Step 4 + Queue 3 Task 3.9: permanent per-expert VRAM cache pool (allocated from sub-layer VRAM slack)
    /// and Prompt Loan capacity inside `stage_base_` / `stage_[0..1]` during decode.
    /// When `staging_contiguous()` is true, slots are packed across the entire contiguous `staging_bytes()` slab
    /// (reclaiming +1 slot at 256 MiB: 58 -> 59, and +1 slot at 128 MiB: 28 -> 29; 134 unchanged at 576 MiB).
    uint8_t* pool_dev() const { return pool_dev_; }
    int pool_slots() const { return pool_slots_; }
    size_t pool_bytes() const { return pool_bytes_; }
    size_t nvfp4_expert_bytes() const { return nvfp4_expert_bytes_; }
    int loan_slots_cap(size_t slot_bytes = 0) const {
        const size_t sb = slot_bytes ? slot_bytes : nvfp4_expert_bytes_;
        if (sb == 0 || !stage_[0]) return 0;
        if (staging_contiguous()) return (int) (vram_staging_ / sb);
        const size_t one = stage_[1] ? staging_pair_bytes() : vram_staging_;
        const size_t per_buf = one / sb;
        const int nbuf = (stage_[0] != nullptr) + (stage_[1] != nullptr);
        return (int) (per_buf * (size_t) nbuf);
    }
    uint8_t* loan_slot_ptr(int slot, size_t slot_bytes = 0) const {
        const size_t sb = slot_bytes ? slot_bytes : nvfp4_expert_bytes_;
        if (sb == 0 || !stage_[0] || slot < 0) return nullptr;
        if (staging_contiguous()) {
            const size_t cap = vram_staging_ / sb;
            if ((size_t) slot < cap) return stage_base_ + (size_t) slot * sb;
            return nullptr;
        }
        const size_t one = stage_[1] ? staging_pair_bytes() : vram_staging_;
        const size_t per_buf = one / sb;
        if ((size_t) slot < per_buf) return stage_[0] + (size_t) slot * sb;
        const size_t idx1 = (size_t) slot - per_buf;
        if (stage_[1] && idx1 < per_buf) return stage_[1] + idx1 * sb;
        return nullptr;
    }

    /// Queue 3 Task 3.3: optional decode-idle prefill prompt arena lent to `ExpertCache` during decode.
    /// Non-owning view registered by `GpuModel` after prefill workspace/tiles allocation; cleared on `close()`.
    void set_prompt_arena(void* dev, size_t bytes) {
        prompt_arena_dev_ = dev;
        prompt_arena_bytes_ = dev ? bytes : 0;
    }
    void* prompt_arena_dev() const { return prompt_arena_dev_; }
    size_t prompt_arena_bytes() const { return prompt_arena_bytes_; }
    int prompt_arena_slots_cap(size_t slot_bytes = 0) const {
        const size_t sb = slot_bytes ? slot_bytes : nvfp4_expert_bytes_;
        if (sb == 0 || !prompt_arena_dev_ || prompt_arena_bytes_ < sb) return 0;
        return (int) (prompt_arena_bytes_ / sb);
    }
    uint8_t* prompt_arena_slot_ptr(int slot, size_t slot_bytes = 0) const {
        const size_t sb = slot_bytes ? slot_bytes : nvfp4_expert_bytes_;
        if (sb == 0 || !prompt_arena_dev_ || slot < 0) return nullptr;
        const size_t cap = prompt_arena_bytes_ / sb;
        if ((size_t) slot < cap) return static_cast<uint8_t*>(prompt_arena_dev_) + (size_t) slot * sb;
        return nullptr;
    }

private:
    bool open_planned(size_t room, std::string& why);
    void* pin(size_t bytes);
    void unpin(void* p, size_t bytes);

    std::vector<LayerExperts> layers_;
    uint8_t* stage_base_ = nullptr;
    uint8_t* stage_[2] = {nullptr, nullptr};
    size_t vram_staging_ = 0;
    size_t vram_experts_ = 0, pinned_experts_ = 0, pinned_arena_ = 0, pageable_experts_ = 0;
    uint8_t* pool_dev_ = nullptr;
    int pool_slots_ = 0;
    size_t pool_bytes_ = 0;
    size_t nvfp4_expert_bytes_ = 0;
    bool has_pinned_core_ = false;
    bool has_pageable_layers_ = false;
    void* prompt_arena_dev_ = nullptr;
    size_t prompt_arena_bytes_ = 0;
    const uint8_t* arena_base_ = nullptr;
    std::vector<void*> pinned_allocs_;
    std::vector<uint8_t*> pageable_allocs_;
    std::vector<int> vram_layers_, pinned_layers_;
    std::string note_;
};

/// The budget arithmetic, as a pure function so a test can check it against the plan's table.
struct Budget {
    int64_t free_vram = 0;        ///< cudaMemGetInfo at open
    int64_t reserve = 0;          ///< kept free for the driver and the next allocation
    int64_t context = 0;          ///< measured CUDA context + cuBLAS + graph pool
    int64_t dense = 0;            ///< the dense weights this model keeps on the device
    int64_t state = 0;            ///< the 48 slots' caches and conv histories
    int64_t workspace = 0;        ///< the largest activation workspace
    int64_t staging = 0;          ///< the two staging buffers
    int64_t experts_room() const { return free_vram - reserve - context - dense - state - workspace - staging; }
};

}  // namespace strata::ink2gpu

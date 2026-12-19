// src/memory/residency.hpp - the hybrid mode's slot table (MR-5).
//
// `Hy` was Engine::Hy inside src/qwen35/q36_engine.cu: per state index (the layers, then the MTP block) the slot
// tables of the hybrid mode - a batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the
// others on the CPU pool side by side; a bigger prompt chunk streams each layer's experts into a staging buffer
// for MMQ.  Moved verbatim, fields and comments unchanged; Engine keeps the name with `using Hy = ...`, so every
// `Engine::Hy` and every unqualified `Hy` inside the engine still means this type.
#pragma once

#include <cstdint>
#include <vector>

#if defined(SLENDER_Q36_CPU_POOL)
#include "slender/kernels/cpu/native_expert.hpp"
#endif

namespace slender::memory {

    struct Hy {
        std::vector<int> slot_of, exp_in_slot;   // exp_in_slot: by slot id (-1: empty); ids past the main slots are extra
        std::vector<int> slots;    // the slot ids in use: the main ones, then the extra ones while they are active
        std::vector<int> xslots;   // the extra slot ids: VRAM in the prompt's staging buffers (see place_xslots)
        int n_main = 0;
        std::vector<double> score;   // routing counts, halved at each rebalance
        std::vector<double> cum;     // decode routing counts, never halved (SLENDER_Q36_SLOT_SAVE)
        int32_t* slot_of_d = nullptr;
        // V-TIER (SLENDER_Q36_TIER_GIB): pinned host copies of non-resident experts, tier_n slots `stride` apart
        uint8_t* tier = nullptr;
        int tier_n = 0;
        std::vector<int> tier_of, tier_exp, tier_free;   // expert -> tier slot (-1), slot -> expert (-1), free slots
        std::vector<char> tier_pend;                     // expert: a fill into the tier is under way
#if defined(SLENDER_Q36_CPU_POOL)
        slender::kernels::cpu::NativeFmt fmt;
#endif
    };

}  // namespace slender::memory

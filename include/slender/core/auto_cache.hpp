// include/slender/core/auto_cache.hpp - the slot count of the automatic expert cache (--expert-cache auto), as a rule with a test.
//
// The auto cache is sized from the VRAM free after the weights, the session and the drafter, minus --vram-reserve-mib (the reserve is what
// the operator wants LEFT once everything is loaded), the draft head that binds later (priced), the prompt path's own buffers when it does
// not borrow cache slots (priced) and the second verifier of --pipeline-windows (priced).  What was never priced is what the load allocates
// AFTER the cache whatever the settings: the CUDA libraries the prompt path and the verifier warm up (cuBLAS handles and workspaces, the
// lazily loaded modules) and the verifier's small buffers.  Measured with SLENDER_TRACE=1 on the same build, config and flags
// (--vram-reserve-mib 700, 256K context, MTP, 4 drafts):
//   RTX A4000 16 GB (z440, IQ3_XXS):  883 MiB free after the cache -> 719 after the head and the prompt path (-164) -> 461 after the
//                                    verifier and the drafter's binding (-258 = 178 MiB draft head, priced, + 80)   = 244 MiB unpriced
//   RTX A6000 48 GB (boston, IQ3_S):  919 -> 755 (-164) -> 459 (-296 = 213 MiB draft head, priced, + 83)            = 247 MiB unpriced
//   --prefill 512 / 2048 / auto on the A4000: the same 164 + 80.  v0.2.6 ends at 461 MiB on the same card: not new, but every 16 GB card with
//   the default 700 MiB ends under the 512 MiB line the engine itself warns about (#2065, #4474), and the warning cannot be cured by the
//   operator raising the reserve by the advice's figure without losing the cache it was meant to keep.
// So the reserve is now honest: the cache leaves `reserve + kLateAllocMib`, and the card ends with about the reserve.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace slender::core {

/// MiB the load allocates after the cache that no setting prices (see above; measured 244-247, a little margin).
constexpr int64_t kLateAllocMib = 256;

/// Late-allocation padding (MiB) applied only to automatic/default VRAM reserves.
/// Explicit --vram-reserve-mib (`reserve_given == true`) or SLENDER_DEFAULTS=026 honors the exact reserve requested.
inline int64_t effective_late_alloc_mib(bool reserve_given, bool defaults_026 = false) {
    return (reserve_given || defaults_026) ? 0 : kLateAllocMib;
}

struct AutoCacheSlots {
    int64_t slots = 0;       ///< the cache's slot count (of the largest blob), >= 0
    bool late_priced = false; ///< kLateAllocMib was left out of the cache
};

/// `free_b`: VRAM free now; `reserve_b`: the reserve and everything else that is priced (bytes); `blob`: the largest slot; `min_slots`: the least a working
/// cache needs (#496).  `late_mib` 0 turns the late allocation off (SLENDER_DEFAULTS=026).  The late allocation is only left out when the cache still has
/// `min_slots` after it: a small card keeps the sizing it had (its reserve is lowered further elsewhere, #496), never a smaller cache than it can work with.
inline AutoCacheSlots auto_cache_slots(int64_t free_b, int64_t reserve_b, int64_t blob, int64_t min_slots, int64_t late_mib = kLateAllocMib) {
    AutoCacheSlots r;
    if (blob <= 0) return r;
    const int64_t plain = (free_b - reserve_b) / blob;
    const int64_t late = late_mib > 0 ? (free_b - reserve_b - (late_mib << 20)) / blob : plain;
    if (late_mib > 0 && late >= min_slots && late > 0) {
        r.slots = late;
        r.late_priced = true;
    } else {
        r.slots = plain > 0 ? plain : 0;
    }
    return r;
}

/// Exact post-cache VRAM ledger (Pillar S01): itemizes every allocation that occurs AFTER ExpertCache sizing
/// so automatic cache sizing never stacks blind reserves (320 + 256 MiB Linux or 1024 + 256 MiB on top of
/// Windows DXGI local budget) AND never allows post-cache allocations (such as Stage-0 WHT) to violate the floor.
struct PostCacheVramLedger {
    int64_t verifier_bytes = 0;      ///< Verifier device arena + staging + cuBLAS / lazy CUDA runtime modules
    int64_t bp_scratch_bytes = 0;    ///< Bit-plane LM head scratch + xq + rho/rho4_sb metadata
    int64_t graph_est_bytes = 0;     ///< CUDA graph instantiation & exec overhead
    int64_t planned_wht_bytes = 0;   ///< Pre-planned Stage-0 WHT index (0 / ~125 MiB 2b / ~186 MiB 3b)
    int64_t mtp_bind_bytes = 0;      ///< MTP / DFlash2 drafter binding + head
    int64_t owned_prefill_bytes = 0; ///< Prompt path owned buffers when not borrowing cache slots
    int64_t pipe_first_bytes = 0;    ///< --pipeline-windows second verifier + GDN snapshots
    int64_t vision_bytes = 0;        ///< In-process vision encoder headroom (if mmproj active)
    int64_t safety_floor_bytes = 0;  ///< Post-capture OS/driver/WDDM safety floor kept free

    /// Sum of allocations that happen after ExpertCache opens and are NOT already separately added as
    /// `mtp_bind`, `owned_prefill`, or `pipe_first` (folded directly into `o.vram_reserve_mib`).
    int64_t ledger_reserve_bytes() const noexcept {
        return verifier_bytes + bp_scratch_bytes + graph_est_bytes +
               planned_wht_bytes + vision_bytes + safety_floor_bytes;
    }

    int64_t ledger_reserve_mib() const noexcept {
        const int64_t b = ledger_reserve_bytes();
        return b > 0 ? ((b + (1ll << 20) - 1) >> 20) : 0;
    }

    int64_t post_cache_alloc_bytes() const noexcept {
        return verifier_bytes + bp_scratch_bytes + graph_est_bytes +
               planned_wht_bytes + mtp_bind_bytes + owned_prefill_bytes +
               pipe_first_bytes + vision_bytes;
    }

    int64_t total_reserve_bytes() const noexcept {
        return post_cache_alloc_bytes() + safety_floor_bytes;
    }
};

/// Resolves the platform safety floor (MiB) kept free AFTER all itemized post-cache allocations.
///
/// Windows WDDM CUDA:
///   - When DXGI local VRAM budget is active (`dxgi_budget_active == true`), `device_free_bytes()` has
///     ALREADY clamped free VRAM to `DXGI local budget - usage` (which excludes OS/DWM compositor VRAM).
///     Using a 384 MiB safety floor on >= 10 GiB GPUs (256 MiB on < 10 GiB, 192 MiB on low-VRAM <= 4.5 GiB)
///     instead of stacking 1024 + 256 = 1280 MiB reclaims ~700-880 MiB (~400-500 expert slots on 4070 Ti 12 GB)
///     while keeping safe anti-paging headroom inside the DXGI budget (accounting for F06's extra
///     `ple_raw_dev[1]` + runtime LoRA/cuBLAS workspaces).
///   - When DXGI budget is unavailable (`dxgi_budget_active == false`), retains the conservative 1024 MiB
///     (>= 10 GiB) / 800 MiB (< 10 GiB) / 220 MiB (low-VRAM) WDDM fallback reserve.
///
/// Linux CUDA:
///   - Exact post-cache allocations are priced explicitly, so only a 96 MiB safety floor (96 MiB low-VRAM)
///     is needed instead of blind 320 + 256 = 576 MiB.
inline int64_t platform_safety_floor_mib(bool is_windows, bool is_hip, bool is_metal,
                                         bool dxgi_budget_active, bool gpu_ge_10gib,
                                         bool low_vram_profile) noexcept {
    if (is_metal || is_hip) {
        return low_vram_profile ? 220 : 320;
    }
    if (is_windows) {
        if (low_vram_profile) return dxgi_budget_active ? 192 : 220;
        if (dxgi_budget_active) {
            return gpu_ge_10gib ? 384 : 256;
        }
        return gpu_ge_10gib ? 1024 : 800;
    }
    // Linux CUDA (96 MiB post-capture safety floor; empirically leaves ~105-120 MiB free after graph capture)
    return 96;
}

/// Exact estimate of post-cache Verifier arena + staging + cuBLAS / lazy CUDA module allocations (bytes).
inline int64_t estimate_verifier_vram_bytes(int max_t, int64_t n_vocab, int64_t max_blob,
                                            bool all_resident_est, bool has_lora = false) noexcept {
    const int64_t T = (std::max)(1, max_t);
    constexpr int64_t MiB = 1ll << 20;
    const int64_t head_logits_b = T * (std::max<int64_t>)(n_vocab, 0) * 4;
    const int64_t staging_blobs = all_resident_est ? 0 : (T > 8 ? 64 : (T >= 5 ? 32 : 16));
    const int64_t staging_b = staging_blobs * (std::max<int64_t>)(max_blob, 0);
    // Scores, attn_scratch, hit_scratch, qkv/h/parts/hit_out, d_res, lookahead metadata
    // (empirically measured 5.0 MiB all-resident T=1 on Qwen4 262K; +staging for partial-VRAM)
    const int64_t misc_arena_b = (4 + 3 * T) * MiB;
    // cuBLAS / cuBLASLt handles, workspaces and lazy CUDA runtime modules warmed after cache open
    // (empirically measured ~12-16 MiB on CUDA 13.4 sm_120)
    const int64_t cublas_lazy_b = 16 * MiB;
    const int64_t lora_b = has_lora ? (8 * MiB) : 0;
    return head_logits_b + staging_b + misc_arena_b + cublas_lazy_b + lora_b;
}

/// Estimate of CUDA graph capture & executable overhead (bytes).
inline int64_t estimate_graph_vram_bytes(int max_t) noexcept {
    constexpr int64_t MiB = 1ll << 20;
    if (max_t <= 1) return 16 * MiB;
    if (max_t <= 8) return 28 * MiB;
    return 40 * MiB;
}

/// Empirical expert-routing coverage CDF H(f) = 1 - (1 - f)^b (matching generate.cpp's calibrated b=3.0 curve).
inline double profile_cdf_hit_rate(int64_t resident_slots, int64_t total_experts, double cover_b = 3.0) noexcept {
    if (total_experts <= 0 || resident_slots <= 0) return 0.0;
    if (resident_slots >= total_experts) return 1.0;
    const double f = static_cast<double>(resident_slots) / static_cast<double>(total_experts);
    const double b = cover_b > 0.0 ? cover_b : 3.0;
    return 1.0 - std::pow(1.0 - f, b);
}

struct WhtPolicyInput {
    int64_t total_experts = 0;         ///< Total routed experts (e.g., 40 * 256 = 10,240)
    int64_t slots_with_0b = 0;         ///< Resident expert slots achievable with WHT disabled (0 MiB)
    int64_t slots_with_2b = 0;         ///< Resident expert slots achievable with compact 2b WHT (~125 MiB)
    int64_t slots_with_3b = 0;         ///< Resident expert slots achievable with full 2b+1b WHT (~186 MiB)
    int64_t min_slots = 1;             ///< Minimum working cache slots (never let WHT drop below this)
    int64_t wht_2b_bytes = 0;          ///< Permanent VRAM bytes of compact 2b-only WHT
    int64_t wht_3b_bytes = 0;          ///< Permanent VRAM bytes of full 2b+1b WHT
    int64_t n_layers = 40;             ///< Model layer count
    int64_t k_used = 8;                ///< Routed experts active per token per layer
    bool is_exl3 = false;              ///< True for EXL3 packs (higher per-miss CPU latency than Q4/K-quant)
    double cover_b = 3.0;              ///< Profile coverage CDF exponent
    double wht_3b_speedup_ms = 0.18;   ///< Measured Stage-0 3b (2b+1b) WHT speedup vs 0-MiB 4+2+2 BP (ms/rd)
    double miss_cost_q4_ms = 0.062;    ///< Per-expert miss penalty for Q4/IQ packs (ms)
    double miss_cost_exl3_ms = 0.105;  ///< Per-expert miss penalty for EXL3 packs (ms)
    int explicit_override_bits = -1;   ///< -1 = auto, 0 = force off, 2 = force 2b opt-in, 3 = force 3b
};

struct WhtPolicyDecision {
    int bits = 0;                 ///< Chosen WHT mode: 0 (off / 0-MiB BP4), 2 (explicit 2b-only), 3 (2b+1b)
    int64_t wht_bytes = 0;        ///< Permanent VRAM bytes reserved for chosen WHT mode
    int64_t slots_traded = 0;     ///< Expert slots traded relative to 0b (0 if bits==0)
    double miss_cost_ms = 0.0;    ///< Marginal miss latency cost of chosen mode vs 0b (ms/tok)
    double net_gain_ms = 0.0;     ///< Expected net speedup vs 0b (wht_gain - miss_cost, ms/tok)
    const char* reason = "off";   ///< Short diagnostic tag
};

/// Profile-CDF Marginal Value Gate for Stage-0 WHT LM Head (Pillar S01):
/// Compares Stage-0 3b (2b+1b) WHT (~186 MiB, measured ~0.18-0.21 ms/rd faster than 4+2+2 BP on real Qwen4
/// logits) against 0-MiB In-Place 4+2+2 Bit-Plane (converting ~186 MiB into +100..+125 extra resident expert
/// slots under the profile CDF). Note: compact 2b-only WHT (dropping d_lo1) is kept available via explicit
/// SLENDER_HEAD_WHT=2, but is NOT auto-selected because real Qwen4 softmax tails cause 2b-only to pass
/// excessive survivors to Stage-2 (measured slower than both 3b WHT and 0-MiB 4+2+2 BP).
inline WhtPolicyDecision decide_wht_policy(const WhtPolicyInput& in) noexcept {
    WhtPolicyDecision d{};
    const int64_t total = in.total_experts;
    const double lookups = static_cast<double>((std::max<int64_t>)(1, in.n_layers) * (std::max<int64_t>)(1, in.k_used));
    const double t_miss = in.is_exl3 ? in.miss_cost_exl3_ms : in.miss_cost_q4_ms;
    const double h0 = profile_cdf_hit_rate(in.slots_with_0b, total, in.cover_b);

    auto eval_mode = [&](int bits, int64_t bytes, int64_t slots, double gain_ms) -> WhtPolicyDecision {
        WhtPolicyDecision c{};
        c.bits = bits;
        c.wht_bytes = bytes;
        c.slots_traded = (std::max<int64_t>)(0, in.slots_with_0b - slots);
        const double hm = profile_cdf_hit_rate(slots, total, in.cover_b);
        const double dh = (std::max)(0.0, h0 - hm);
        c.miss_cost_ms = lookups * dh * t_miss;
        c.net_gain_ms = gain_ms - c.miss_cost_ms;
        return c;
    };

    if (in.explicit_override_bits == 0) {
        d.bits = 0;
        d.wht_bytes = 0;
        d.reason = "explicit SLENDER_HEAD_WHT=0";
        return d;
    }
    if (in.explicit_override_bits == 2) {
        d = eval_mode(2, in.wht_2b_bytes, in.slots_with_2b, in.wht_3b_speedup_ms);
        d.reason = "explicit SLENDER_HEAD_WHT=2";
        return d;
    }
    if (in.explicit_override_bits == 3) {
        d = eval_mode(3, in.wht_3b_bytes, in.slots_with_3b, in.wht_3b_speedup_ms);
        d.reason = "explicit SLENDER_HEAD_WHT=3";
        return d;
    }

    // Automatic Profile-CDF Marginal Value Gate: 3b WHT (186 MiB) vs 0-MiB 4+2+2 BP.
    // Never let WHT push resident slots below min_slots.
    WhtPolicyDecision best{};
    best.bits = 0;
    best.wht_bytes = 0;
    best.net_gain_ms = 0.0;
    best.reason = "cdf-0b-slots-win";

    const bool can_3b = in.wht_3b_bytes > 0 && in.slots_with_3b >= in.min_slots && in.slots_with_3b > 0;
    if (can_3b) {
        WhtPolicyDecision c3 = eval_mode(3, in.wht_3b_bytes, in.slots_with_3b, in.wht_3b_speedup_ms);
        if (c3.net_gain_ms > 0.0) {
            c3.reason = (in.slots_with_3b >= total && total > 0) ? "cdf-3b-all-resident" : "cdf-3b-wins";
            best = c3;
        }
    } else {
        best.reason = "cdf-0b-min-slots-guard";
    }
    return best;
}

}  // namespace slender::core

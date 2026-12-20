#include "slender/core/auto_cache.hpp"

#include <cstdio>
#include <cstdlib>

using namespace slender::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr int64_t MiB = 1ll << 20;
}

int main() {
    const int64_t blob = 2560ll * 1024;   // 2.5 MiB
    const int64_t min_slots = 300;
    // the A4000 of #4474: 9951 MiB free after the weights, 700 reserved + 184 draft head
    const int64_t free_b = 9951 * MiB, reserve_b = (700 + 184) * MiB;
    const AutoCacheSlots a = auto_cache_slots(free_b, reserve_b, blob, min_slots);
    const AutoCacheSlots plain = auto_cache_slots(free_b, reserve_b, blob, min_slots, 0);
    check(a.late_priced && !plain.late_priced, "the late allocation is priced by default and off with late_mib 0");
    check(plain.slots == (free_b - reserve_b) / blob, "late_mib 0 is the old sizing");
    check(a.slots == (free_b - reserve_b - kLateAllocMib * MiB) / blob, "the cache leaves reserve + late allocation");
    check(plain.slots - a.slots == kLateAllocMib * MiB / blob || plain.slots - a.slots == kLateAllocMib * MiB / blob + 1,
          "256 MiB fewer bytes: about 100 slots of 2.5 MiB");
    // the card ends with the reserve: free - slots*blob - priced - 244 MiB unpriced >= reserve
    check(free_b - a.slots * blob - (184 + 244) * MiB >= 700 * MiB - blob, "the end free is the reserve, not 241 MiB under it");
    // a small card: not enough for min_slots after the late allocation -> the old sizing (#496 lowers the reserve elsewhere)
    const AutoCacheSlots small = auto_cache_slots(1200 * MiB, 700 * MiB, blob, min_slots);
    check(!small.late_priced && small.slots == (500 * MiB) / blob, "a card that cannot spare it keeps the old number");
    const AutoCacheSlots tiny = auto_cache_slots(900 * MiB, 700 * MiB, blob, min_slots);
    check(!tiny.late_priced && tiny.slots == 80, "less than min_slots stays as it was");
    check(auto_cache_slots(500 * MiB, 700 * MiB, blob, min_slots).slots == 0, "a negative room is no slots");
    check(auto_cache_slots(1000 * MiB, 700 * MiB, 0, min_slots).slots == 0, "no blob size: no slots, no division");
    // exactly at the limit: min_slots after the late allocation
    const int64_t edge_free = reserve_b + (kLateAllocMib * MiB) + min_slots * blob;
    check(auto_cache_slots(edge_free, reserve_b, blob, min_slots).late_priced, "exactly min_slots after the late allocation: priced");
    check(!auto_cache_slots(edge_free - 1, reserve_b, blob, min_slots).late_priced, "one byte less: the old sizing");
    // explicit --vram-reserve-mib (e.g. 180 MiB on RTX 4080 16 GB) must NOT be inflated by hidden kLateAllocMib
    check(effective_late_alloc_mib(/*reserve_given=*/false, /*defaults_026=*/false) == kLateAllocMib,
          "automatic reserve applies kLateAllocMib");
    check(effective_late_alloc_mib(/*reserve_given=*/true, /*defaults_026=*/false) == 0,
          "explicit --vram-reserve-mib does not stack kLateAllocMib");
    check(effective_late_alloc_mib(/*reserve_given=*/false, /*defaults_026=*/true) == 0,
          "SLENDER_DEFAULTS=026 disables kLateAllocMib");
    const int64_t explicit_res_b = 180 * MiB;
    const AutoCacheSlots exp_slots = auto_cache_slots(
        free_b, explicit_res_b, blob, min_slots, effective_late_alloc_mib(/*reserve_given=*/true));
    const AutoCacheSlots def_slots = auto_cache_slots(
        free_b, explicit_res_b, blob, min_slots, effective_late_alloc_mib(/*reserve_given=*/false));
    check(!exp_slots.late_priced && exp_slots.slots == (free_b - explicit_res_b) / blob,
          "explicit --vram-reserve-mib 180 keeps exact reserve without +256 MiB penalty");
    check(def_slots.late_priced && exp_slots.slots - def_slots.slots >= (kLateAllocMib * MiB) / blob,
          "explicit reserve reclaims the ~100+ slots that kLateAllocMib otherwise took");

    // ---- Pillar S01 Unit Tests: Win11 DXGI vs non-DXGI reserve, Exact Post-Cache Ledger, Profile-CDF WHT Gate ----
    // 1. Win11 DXGI-aware reserve math (RTX 4070 Ti 12 GB vs fallback when DXGI unavailable)
    const int64_t win_dxgi_12g = platform_safety_floor_mib(
        /*is_windows=*/true, /*is_hip=*/false, /*is_metal=*/false,
        /*dxgi_budget_active=*/true, /*gpu_ge_10gib=*/true, /*low_vram_profile=*/false);
    const int64_t win_nodxgi_12g = platform_safety_floor_mib(
        /*is_windows=*/true, /*is_hip=*/false, /*is_metal=*/false,
        /*dxgi_budget_active=*/false, /*gpu_ge_10gib=*/true, /*low_vram_profile=*/false);
    const int64_t win_dxgi_8g = platform_safety_floor_mib(
        /*is_windows=*/true, /*is_hip=*/false, /*is_metal=*/false,
        /*dxgi_budget_active=*/true, /*gpu_ge_10gib=*/false, /*low_vram_profile=*/false);
    const int64_t win_nodxgi_8g = platform_safety_floor_mib(
        /*is_windows=*/true, /*is_hip=*/false, /*is_metal=*/false,
        /*dxgi_budget_active=*/false, /*gpu_ge_10gib=*/false, /*low_vram_profile=*/false);
    const int64_t linux_floor = platform_safety_floor_mib(
        /*is_windows=*/false, /*is_hip=*/false, /*is_metal=*/false,
        /*dxgi_budget_active=*/false, /*gpu_ge_10gib=*/true, /*low_vram_profile=*/false);

    check(win_dxgi_12g >= 256 && win_dxgi_12g <= 384, "Win11 DXGI active (>=10 GiB): safety floor in [256, 384] MiB");
    check(win_nodxgi_12g == 1024, "Win11 non-DXGI fallback (>=10 GiB): keeps 1024 MiB reserve");
    check(win_dxgi_8g >= 256 && win_dxgi_8g <= 320, "Win11 DXGI active (<10 GiB): safety floor in [256, 320] MiB");
    check(win_nodxgi_8g == 800, "Win11 non-DXGI fallback (<10 GiB): keeps 800 MiB reserve");
    check(linux_floor >= 96 && linux_floor <= 128, "Linux CUDA safety floor in [96, 128] MiB");

    // Simulate RTX 4070 Ti 12 GB Win11 (DXGI active): compare old 1024+256=1280 MiB blind reserve vs S01 exact ledger
    {
        const int64_t q4_blob = 1770ll * 1024;  // ~1.73 MiB Qwen4 UD-Q4_K_M expert blob
        const int64_t dxgi_free_4070ti = 6200 * MiB;
        const AutoCacheSlots old_4070ti = auto_cache_slots(dxgi_free_4070ti, 1024 * MiB, q4_blob, 250, kLateAllocMib);
        PostCacheVramLedger led_4070ti{};
        led_4070ti.verifier_bytes = estimate_verifier_vram_bytes(/*max_t=*/1, 248320, q4_blob, /*all_res=*/false);
        led_4070ti.bp_scratch_bytes = 9 * MiB;
        led_4070ti.graph_est_bytes = estimate_graph_vram_bytes(1);
        led_4070ti.planned_wht_bytes = 0;  // 0-MiB 4+2+2 BP selected on 12 GB by CDF gate
        led_4070ti.safety_floor_bytes = win_dxgi_12g * MiB;
        const AutoCacheSlots new_4070ti = auto_cache_slots(
            dxgi_free_4070ti, led_4070ti.total_reserve_bytes(), q4_blob, 250, /*late_mib=*/0);
        const int64_t reclaimed_mib = (1024 + kLateAllocMib) - led_4070ti.ledger_reserve_mib();
        const int64_t reclaimed_slots = new_4070ti.slots - old_4070ti.slots;
        check(reclaimed_mib >= 700 && reclaimed_mib <= 960,
              "Win11 4070 Ti DXGI exact ledger reclaims 700-960 MiB vs blind 1024+256");
        check(reclaimed_slots >= 400 && reclaimed_slots <= 600,
              "Win11 4070 Ti DXGI exact ledger reclaims +400-600 resident expert slots");
        // Verify zero post-cache reserve violation: free_after_all >= safety_floor
        const int64_t free_after_all = dxgi_free_4070ti - new_4070ti.slots * q4_blob - led_4070ti.post_cache_alloc_bytes();
        check(free_after_all >= led_4070ti.safety_floor_bytes,
              "Win11 4070 Ti exact ledger preserves full DXGI safety floor after all post-cache allocs");
    }

    // 2. Linux 5060 Ti 16 GB exact ledger (with 3b WHT = 186 MiB) vs old blind 320+256=576 MiB
    {
        const int64_t q4_blob = 1770ll * 1024;
        const int64_t free_5060ti = 12200 * MiB;
        const AutoCacheSlots old_5060ti = auto_cache_slots(free_5060ti, 320 * MiB, q4_blob, 250, kLateAllocMib);
        PostCacheVramLedger led_5060ti{};
        led_5060ti.verifier_bytes = estimate_verifier_vram_bytes(/*max_t=*/1, 248320, q4_blob, /*all_res=*/false);
        led_5060ti.bp_scratch_bytes = 9 * MiB;
        led_5060ti.graph_est_bytes = estimate_graph_vram_bytes(1);
        led_5060ti.planned_wht_bytes = 186 * MiB;  // full 2b+1b WHT
        led_5060ti.safety_floor_bytes = linux_floor * MiB;
        const AutoCacheSlots new_5060ti = auto_cache_slots(
            free_5060ti, led_5060ti.total_reserve_bytes(), q4_blob, 250, /*late_mib=*/0);
        check(new_5060ti.slots > old_5060ti.slots + 100,
              "Linux 5060 Ti exact ledger + 3b WHT reclaims >100 expert slots vs blind 320+256");
        const int64_t free_after_all = free_5060ti - new_5060ti.slots * q4_blob - led_5060ti.post_cache_alloc_bytes();
        check(free_after_all >= led_5060ti.safety_floor_bytes,
              "Linux 5060 Ti exact ledger never violates safety floor after WHT + verifier + graph");
    }

    // 3. Profile-CDF Marginal Value Gate for Stage-0 WHT LM Head
    {
        const int64_t wht_2b = 125 * MiB;
        const int64_t wht_3b = 186 * MiB;

        // 3a. 100%-resident card (e.g., 5060 Ti EXL3-10.5G or 24 GB RTX 3090): WHT ON (3b when 0 slots lost)
        WhtPolicyInput all_res{};
        all_res.total_experts = 10240;
        all_res.slots_with_0b = 10240;
        all_res.slots_with_2b = 10240;
        all_res.slots_with_3b = 10240;
        all_res.min_slots = 250;
        all_res.wht_2b_bytes = wht_2b;
        all_res.wht_3b_bytes = wht_3b;
        const WhtPolicyDecision d_all = decide_wht_policy(all_res);
        check(d_all.bits == 3 && d_all.slots_traded == 0, "100%-resident card keeps full 3b WHT with 0 slots traded");

        // 3b. 16 GB 5060 Ti partial-VRAM UD-Q4_K_M (~65% resident): keeps exact 3b WHT (miss_cost ~0.073 < 0.18 ms)
        WhtPolicyInput card_16g_q4 = all_res;
        card_16g_q4.slots_with_0b = 6675;
        card_16g_q4.slots_with_2b = 6607;
        card_16g_q4.slots_with_3b = 6575;
        card_16g_q4.is_exl3 = false;
        const WhtPolicyDecision d_16q4 = decide_wht_policy(card_16g_q4);
        check(d_16q4.bits == 3 && d_16q4.wht_bytes == wht_3b,
              "16 GB 5060 Ti UD-Q4_K_M keeps fast exact 3b WHT");

        // 3c. 16 GB 5060 Ti partial-VRAM EXL3-16.5G (~74% resident): keeps exact 3b WHT (miss_cost ~0.082 < 0.18 ms)
        WhtPolicyInput card_16g_exl3 = all_res;
        card_16g_exl3.slots_with_0b = 7535;
        card_16g_exl3.slots_with_2b = 7460;
        card_16g_exl3.slots_with_3b = 7420;
        card_16g_exl3.is_exl3 = true;
        const WhtPolicyDecision d_16ex = decide_wht_policy(card_16g_exl3);
        check(d_16ex.bits == 3 && d_16ex.wht_bytes == wht_3b,
              "16 GB 5060 Ti EXL3-16.5G keeps fast exact 3b WHT");

        // 3d. 12 GB 4070 Ti / 11.5G sim UD-Q4_K_M (~43% resident): auto-selects 0-MiB 4+2+2 BP (+100 slots beat 3b WHT)
        WhtPolicyInput card_12g_q4 = all_res;
        card_12g_q4.slots_with_0b = 4465;
        card_12g_q4.slots_with_2b = 4398;
        card_12g_q4.slots_with_3b = 4365;
        card_12g_q4.is_exl3 = false;
        const WhtPolicyDecision d_12q4 = decide_wht_policy(card_12g_q4);
        check(d_12q4.bits == 0 && d_12q4.wht_bytes == 0,
              "12 GB 4070 Ti UD-Q4_K_M auto-selects 0-MiB 4+2+2 BP when +100 slots save more ms/tok than WHT");

        // 3e. 12 GB 4070 Ti / 11.5G sim EXL3-16.5G (~49% resident): auto-selects 0-MiB 4+2+2 BP
        WhtPolicyInput card_12g_exl3 = all_res;
        card_12g_exl3.slots_with_0b = 5010;
        card_12g_exl3.slots_with_2b = 4930;
        card_12g_exl3.slots_with_3b = 4890;
        card_12g_exl3.is_exl3 = true;
        const WhtPolicyDecision d_12ex = decide_wht_policy(card_12g_exl3);
        check(d_12ex.bits == 0 && d_12ex.wht_bytes == 0,
              "12 GB 4070 Ti EXL3-16.5G auto-selects 0-MiB 4+2+2 BP");

        // 3f. 8 GB RTX 3060 (~12% resident): auto-selects 0-MiB 4+2+2 BP
        WhtPolicyInput card_8g = all_res;
        card_8g.slots_with_0b = 1200;
        card_8g.slots_with_2b = 1128;
        card_8g.slots_with_3b = 1093;
        const WhtPolicyDecision d_8g = decide_wht_policy(card_8g);
        check(d_8g.bits == 0 && d_8g.wht_bytes == 0, "8 GB card auto-selects 0-MiB 4+2+2 BP");

        // 3g. Explicit SLENDER_HEAD_WHT=0/2/3 overrides ALWAYS honored even on 12 GB or 100%-resident
        WhtPolicyInput ov_off = all_res;
        ov_off.explicit_override_bits = 0;
        check(decide_wht_policy(ov_off).bits == 0, "explicit SLENDER_HEAD_WHT=0 honored on 100%-resident card");

        WhtPolicyInput ov_2b = card_12g_q4;
        ov_2b.explicit_override_bits = 2;
        check(decide_wht_policy(ov_2b).bits == 2 && decide_wht_policy(ov_2b).wht_bytes == wht_2b,
              "explicit SLENDER_HEAD_WHT=2 honored on 12 GB card");

        WhtPolicyInput ov_3b = card_12g_q4;
        ov_3b.explicit_override_bits = 3;
        check(decide_wht_policy(ov_3b).bits == 3 && decide_wht_policy(ov_3b).wht_bytes == wht_3b,
              "explicit SLENDER_HEAD_WHT=3 honored on 12 GB card");

        // 3h. min_slots guard: never let WHT drop resident slots below min_slots
        WhtPolicyInput tight = all_res;
        tight.slots_with_0b = 260;
        tight.slots_with_2b = 188;
        tight.slots_with_3b = 153;
        tight.min_slots = 250;
        check(decide_wht_policy(tight).bits == 0, "min_slots guard forces 0-MiB BP4 when WHT would violate min_slots");
    }

    std::printf("auto_cache_test: %d checks passed\n", checks);
    return 0;
}

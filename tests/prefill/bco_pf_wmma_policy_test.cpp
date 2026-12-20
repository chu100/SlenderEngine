// tests/prefill/bco_pf_wmma_policy_test.cpp - Unit tests for per-device PF_WMMA & BCO DFlash2 tap admission policy.
#include <cstdio>

#include "slender/prefill/pf_wmma_policy.hpp"

using namespace slender::prefill;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // 1. Pascal sm_60 (P100) and sm_61 (P40): NEVER enable PF_WMMA, even with explicit "1"
    CHECK(!pf_wmma_enabled_for_cc(nullptr, 6, 0, false));
    CHECK(!pf_wmma_enabled_for_cc("1", 6, 0, false));
    CHECK(!pf_wmma_enabled_for_cc("0", 6, 0, false));
    CHECK(!pf_wmma_enabled_for_cc("1", 6, 1, false));

    // 2. Volta sm_70 (V100): auto ON unless defaults026 or explicit "0"
    CHECK(pf_wmma_enabled_for_cc(nullptr, 7, 0, false));
    CHECK(pf_wmma_enabled_for_cc("", 7, 0, false));
    CHECK(!pf_wmma_enabled_for_cc(nullptr, 7, 0, true));
    CHECK(!pf_wmma_enabled_for_cc("0", 7, 0, false));
    CHECK(!pf_wmma_enabled_for_cc("off", 7, 0, false));
    CHECK(pf_wmma_enabled_for_cc("1", 7, 0, true));   // explicit "1" overrides defaults026

    // 3. Turing / Ampere / Ada / Blackwell (sm_75, sm_86, sm_89, sm_120): auto OFF, opt-in with "1"
    CHECK(!pf_wmma_enabled_for_cc(nullptr, 7, 5, false));
    CHECK(pf_wmma_enabled_for_cc("1", 7, 5, false));
    CHECK(!pf_wmma_enabled_for_cc(nullptr, 8, 6, false));
    CHECK(pf_wmma_enabled_for_cc("1", 8, 6, false));
    CHECK(!pf_wmma_enabled_for_cc(nullptr, 12, 0, false));
    CHECK(pf_wmma_enabled_for_cc("1", 12, 0, false));
    CHECK(!pf_wmma_enabled_for_cc("0", 12, 0, false));

    // 4. Mixed V100 (sm_70) + 2x P100 (sm_60) with process env SLENDER_PF_WMMA="1":
    //    V100 runs WMMA, both P100s cleanly stay off WMMA!
    CHECK(pf_wmma_enabled_for_cc("1", 7, 0, false));
    CHECK(!pf_wmma_enabled_for_cc("1", 6, 0, false));

    // 5. BCO co-read DFlash2 tap admission rule
    CHECK(bco_taps_allowed(false, false, false, 0));     // no taps: always allowed
    CHECK(bco_taps_allowed(false, true, false, 0));      // no taps on layer split: allowed
    CHECK(bco_taps_allowed(true, false, true, 2048));    // single-GPU DFlash2 with callback + cap: ALLOWED!
    CHECK(!bco_taps_allowed(true, true, true, 2048));    // multi-GPU layer split with taps: declined
    CHECK(!bco_taps_allowed(true, false, false, 2048));  // missing on_taps callback: declined
    CHECK(!bco_taps_allowed(true, false, true, 0));      // zero tap_cap: declined

    if (failed == 0) std::printf("bco_pf_wmma_policy_test: ok\n");
    return failed ? 1 : 0;
}

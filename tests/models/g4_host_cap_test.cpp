// tests/models/g4_host_cap_test.cpp - CPU-only unit test for Gemma 4 auto --host-cap sizing, graceful auto relaxation,
// strict explicit --host-cap enforcement, and SLRU cold-set budget adherence.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "models/gemma4/g4_profile.hpp"

using namespace slender::models::gemma4;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

bool approx(double a, double b, double eps = 1e-3) { return std::fabs(a - b) <= eps; }

// Realistic Gemma 4 26B-A4B expert geometry: 30 layers x 128 experts; layers 0..28 are ~3.55 MiB, layer 29 is ~4.14 MiB.
std::vector<size_t> g4_26b_per_layer() {
    std::vector<size_t> per(30, (size_t) (3.55 * 1024.0 * 1024.0));
    per[29] = (size_t) (4.14 * 1024.0 * 1024.0);
    return per;
}

std::vector<int32_t> make_by_layer_rank(int n_layers, int n_expert) {
    std::vector<int32_t> rank((size_t) n_layers * (size_t) n_expert, -1);
    int r = 0;
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_expert; ++e) {
            rank[(size_t) l * (size_t) n_expert + (size_t) e] = r++;
        }
    }
    return rank;
}

}  // namespace

int main() {
    // 1. Verify auto cap and emergency ceiling curves across 32 GB, 16 GB, 64 GB RAM and unknown fallback.
    check(approx(g4_compute_auto_host_cap_gib(32.0, 0.0), 7.5), "avail=0 -> 7.5 GiB fallback");
    check(approx(g4_compute_auto_host_cap_ceiling_gib(32.0, 0.0), 7.5), "avail=0 ceiling -> 7.5 GiB");
    check(approx(g4_resolve_host_cap_gib(6.0), 6.0), "explicit 6.0 honored strictly");

    std::printf("=== Auto --host-cap table (32 GiB RAM) ===\n");
    const double avails_32[] = {10.0, 12.0, 14.0, 16.0, 20.0, 24.0};
    const double expect_32[] = {5.0, 7.0, 8.4, 9.6, 12.0, 12.0};
    const double expect_ceil_32[] = {7.0, 9.0, 10.5, 12.0, 14.0, 14.0};
    for (size_t i = 0; i < sizeof(avails_32) / sizeof(avails_32[0]); ++i) {
        const double a = avails_32[i];
        const double cap = g4_compute_auto_host_cap_gib(32.0, a);
        const double ceil = g4_compute_auto_host_cap_ceiling_gib(32.0, a);
        std::printf("  avail=%4.1f GiB -> base=%5.2f GiB (unpinned %5.2f), ceiling=%5.2f GiB (unpinned %5.2f)\n",
                    a, cap, a - cap, ceil, a - ceil);
        check(approx(cap, expect_32[i]), "32 GB base auto cap matches expected formula");
        check(approx(ceil, expect_ceil_32[i]), "32 GB ceiling matches expected formula");
        check(ceil >= cap, "ceiling >= base cap");
    }

    std::printf("=== Auto --host-cap table (16 GiB RAM) ===\n");
    const double avails_16[] = {8.0, 10.0, 12.0};
    const double expect_16[] = {3.2, 5.0, 7.0};
    const double expect_ceil_16[] = {5.0, 7.0, 9.0};
    for (size_t i = 0; i < sizeof(avails_16) / sizeof(avails_16[0]); ++i) {
        const double a = avails_16[i];
        const double cap = g4_compute_auto_host_cap_gib(16.0, a);
        const double ceil = g4_compute_auto_host_cap_ceiling_gib(16.0, a);
        std::printf("  avail=%4.1f GiB -> base=%5.2f GiB (unpinned %5.2f), ceiling=%5.2f GiB (unpinned %5.2f)\n",
                    a, cap, a - cap, ceil, a - ceil);
        check(approx(cap, expect_16[i]), "16 GB base auto cap matches expected formula");
        check(approx(ceil, expect_ceil_16[i]), "16 GB ceiling matches expected formula");
    }

    check(approx(g4_compute_auto_host_cap_gib(64.0, 16.0), 7.2), "64 GB avail=16 base -> 7.2 GiB");
    check(approx(g4_compute_auto_host_cap_ceiling_gib(64.0, 16.0), 12.0), "64 GB avail=16 ceiling -> 12.0 GiB");
    check(approx(g4_compute_auto_host_cap_gib(64.0, 48.0), 21.6), "64 GB avail=48 base -> 21.6 GiB");
    check(approx(g4_compute_auto_host_cap_ceiling_gib(64.0, 48.0), 24.0), "64 GB avail=48 ceiling -> 24.0 GiB");

    // 2. Simulate busy Win11 RTX 4070 Ti 12 GB: vram_free = 6.5 GiB, reserve = 576 MiB (Win11 post-DXGI), cold_gib ~ 7.58 GiB.
    const int n_layers = 30;
    const int n_expert = 128;
    const std::vector<size_t> per = g4_26b_per_layer();
    const std::vector<int32_t> rank = make_by_layer_rank(n_layers, n_expert);
    const size_t vram_free_65 = (size_t) (6.5 * (double) (1ULL << 30));
    const size_t reserve_win11 = (size_t) 576 << 20;
    const size_t staging = (size_t) 32 << 20;

    // Reference cold_gib at h_vram with generous cap (no SLRU).
    const G4TierPlan ref = g4_plan_tier(n_layers, n_expert, per, rank, vram_free_65, reserve_win11, staging, 20.0, -1, 0, 0.0);
    check(ref.h > 0, "reference plan opens");
    std::printf("\n=== Busy Win11 4070 Ti (vram_free=6.5 GiB, reserve=576 MiB): h_vram=%d, cold_gib=%.2f GiB ===\n",
                ref.h, ref.cold_gib);
    check(ref.cold_gib > 7.2 && ref.cold_gib < 7.8, "simulated cold_gib is in 7.2..7.8 GiB range");

    const double test_avails[] = {12.0, 14.0, 16.0, 20.0};
    for (double avail : test_avails) {
        for (double rfrac : {0.0, 0.10}) {
            const G4TierPlan p = g4_plan_tier(n_layers, n_expert, per, rank, vram_free_65, reserve_win11, staging,
                                              0.0 /* auto */, -1, 0, rfrac, 32.0, avail);
            std::printf("  avail=%4.1f slru=%.2f -> h=%d slru_slots=%d cold=%.2f cap=%.2f (base=%.2f relaxed=%d) | %s\n",
                        avail, rfrac, p.h, p.slru_slots, p.cold_gib, p.host_cap_gib, p.host_cap_base_gib,
                        p.host_cap_relaxed ? 1 : 0, p.why.c_str());
            check(p.h > 0, "auto --host-cap opens cleanly at avail in {12, 14, 16, 20} GiB");
            check(p.host_cap_auto, "plan records host_cap_auto=true");
            check(p.cold_gib <= p.host_cap_gib + 1e-6, "cold_gib never exceeds effective host_cap_gib");
            check(avail - p.cold_gib >= 3.0 - 1e-6, "at least 3.0 GiB remains unpinned");
            if (avail >= 14.0) {
                check(!p.host_cap_relaxed, "avail >= 14 GiB fits under base auto cap without relaxation");
            } else {
                check(p.host_cap_relaxed, "avail = 12 GiB triggers graceful auto relaxation");
            }
        }
    }

    // 3. Exact boundary: avail_gib == cold_gib + 3.0 GiB -> MUST open cleanly, and SLRU must NOT exceed cap.
    const double boundary_avail = ref.cold_gib + 3.0;
    for (double rfrac : {0.0, 0.10}) {
        const G4TierPlan pb = g4_plan_tier(n_layers, n_expert, per, rank, vram_free_65, reserve_win11, staging,
                                           0.0 /* auto */, -1, 0, rfrac, 32.0, boundary_avail);
        std::printf("  boundary avail=%.2f (cold+3.0) slru=%.2f -> h=%d slru_slots=%d cold=%.2f cap=%.2f relaxed=%d\n",
                    boundary_avail, rfrac, pb.h, pb.slru_slots, pb.cold_gib, pb.host_cap_gib,
                    pb.host_cap_relaxed ? 1 : 0);
        check(pb.h > 0, "auto --host-cap NEVER refuses when avail == cold_gib + 3.0 GiB");
        check(pb.host_cap_relaxed, "boundary case records host_cap_relaxed=true");
        check(pb.cold_gib <= pb.host_cap_gib + 1e-6, "boundary SLRU does not push cold_gib past relaxed cap");
        check(pb.slru_slots == 0, "boundary SLRU gracefully shrinks to 0 slots when cap has zero headroom");
    }

    // 4. Genuine low-RAM refusal: avail = 9.0 GiB (only ~1.4 GiB would remain unpinned) -> MUST refuse safely.
    const G4TierPlan plow = g4_plan_tier(n_layers, n_expert, per, rank, vram_free_65, reserve_win11, staging,
                                         0.0 /* auto */, -1, 0, 0.10, 32.0, 9.0);
    std::printf("  low-ram avail=9.0 -> h=%d | %s\n", plow.h, plow.why.c_str());
    check(plow.h == 0, "auto --host-cap refuses safely when avail=9.0 GiB (< cold + 3.0 GiB)");
    check(plow.why.find("emergency ceiling") != std::string::npos, "low-ram refusal mentions emergency ceiling");

    // 5. Explicit --host-cap 6.0 MUST strictly reject ~7.58 GiB cold set even with 24 GiB RAM available.
    const G4TierPlan pexp = g4_plan_tier(n_layers, n_expert, per, rank, vram_free_65, reserve_win11, staging,
                                         6.0 /* explicit */, -1, 0, 0.10, 32.0, 24.0);
    std::printf("  explicit --host-cap 6.0 -> h=%d | %s\n", pexp.h, pexp.why.c_str());
    check(pexp.h == 0, "explicit --host-cap 6.0 strictly rejects 7.58 GiB cold set");
    check(!pexp.host_cap_auto && !pexp.host_cap_relaxed, "explicit cap never marks auto or relaxed");
    check(pexp.why.find("6.00 GiB pinned cap") != std::string::npos, "explicit refusal reports 6.00 GiB cap");

    // 6. Explicit --host-cap barely fitting core_h with SLRU enabled: SLRU must stay within cap and open cleanly.
    const double tight_cap = ref.cold_gib + 0.01;
    const G4TierPlan ptight = g4_plan_tier(n_layers, n_expert, per, rank, vram_free_65, reserve_win11, staging,
                                           tight_cap, -1, 0, 0.10, 32.0, 24.0);
    std::printf("  tight explicit cap=%.2f -> h=%d slru_slots=%d cold=%.2f\n",
                tight_cap, ptight.h, ptight.slru_slots, ptight.cold_gib);
    check(ptight.h > 0, "tight explicit cap opens cleanly with SLRU enabled");
    check(ptight.cold_gib <= tight_cap + 1e-6, "SLRU never pushes cold_gib past tight explicit cap");

    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL CHECKS PASSED\n");
    return 0;
}

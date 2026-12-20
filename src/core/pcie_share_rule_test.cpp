// src/core/pcie_share_rule_test.cpp - the decode miss share's rule, its ceiling, PcieModel shared-bus physics, and the 0.2.10.1 defaults (no GPU needed).
#include "slender/core/pcie_share_rule.hpp"
#include "slender/core/expert_source.hpp"

#include <cmath>
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

int main() {
    using namespace slender;
    // k: the shipped 1.85 from 30 GB/s up and whenever the rule is off; 0.8 at 12 and below; linear between
    CHECK(near(pcie_pool_k(30.0, true), 1.85));
    CHECK(near(pcie_pool_k(65.0, true), 1.85));
    CHECK(near(pcie_pool_k(10.3, true), 0.8));
    CHECK(near(pcie_pool_k(12.0, true), 0.8));
    CHECK(near(pcie_pool_k(21.0, true), 0.8 + 9.0 / 18.0 * 1.05));
    CHECK(near(pcie_pool_k(5.0, false), 1.85));
    // measured on the RTX PRO 6000 box (link 56 GB/s): a strong pool settles at 0.35 with either rule
    CHECK(near(pcie_share_for(56.1, 61.2, kPcieCeilingShipped, false), 0.35));
    CHECK(near(pcie_share_for(56.1, 61.2, kPcieCeilingFollow, true), 0.35));
    // a strong pool is bit-for-bit the old share over every link up to PCIe 5 x16 and every rate from 30 GB/s
    for (double link = 4.0; link <= 64.0; link += 0.5)
        for (double r = 30.0; r <= 120.0; r += 0.5)
            CHECK(near(pcie_share_for(link, r, kPcieCeilingShipped, false), pcie_share_for(link, r, kPcieCeilingFollow, true)));
    // a weak pool: 4 workers (R about 10.3-13 GB/s) 0.60 -> 0.85, 2 workers (R about 8) -> 0.90 and more
    CHECK(near(pcie_share_for(56.3, 10.3, kPcieCeilingShipped, false), 0.60));
    CHECK(near(pcie_share_for(56.3, 10.3, kPcieCeilingFollow, true), 0.85));
    CHECK(near(pcie_share_for(56.2, 8.0, kPcieCeilingFollow, true), 0.90));
    CHECK(near(pcie_share_for(56.0, 22.3, kPcieCeilingFollow, true), 0.65));   // 8 workers: 0.60 -> 0.65
    // the ceiling holds and the floor holds
    CHECK(near(pcie_share_for(56.0, 0.5, kPcieCeilingFollow, true), 0.95));
    CHECK(near(pcie_share_for(1.0, 200.0, kPcieCeilingFollow, true), 0.10));
    // never above the ceiling, never below 0.10, steps of 0.05
    for (double r = 1.0; r <= 100.0; r += 1.0) {
        const double s = pcie_share_for(50.0, r, kPcieCeilingFollow, true);
        CHECK(s >= 0.10 - 1e-9 && s <= 0.95 + 1e-9 && near(std::round(s * 20.0) / 20.0, s));
    }
    // defaults: a discrete card follows the pool, an integrated GPU and the master switch keep the shipped rule, an explicit value wins
    CHECK(near(pcie_share_ceiling(true, false, nullptr), 0.95));
    CHECK(near(pcie_share_ceiling(false, false, nullptr), 0.60));
    CHECK(near(pcie_share_ceiling(true, true, nullptr), 0.60));
    CHECK(near(pcie_share_ceiling(false, false, "0.8"), 0.8));
    CHECK(near(pcie_share_ceiling(true, false, "2"), 1.0));
    CHECK(near(pcie_share_ceiling(true, false, "0.6"), 0.6));
    CHECK(pcie_k_rule_default(true, false, nullptr));
    CHECK(!pcie_k_rule_default(false, false, nullptr));
    CHECK(!pcie_k_rule_default(true, true, nullptr));
    CHECK(!pcie_k_rule_default(true, false, "0"));
    CHECK(pcie_k_rule_default(false, false, "1"));
    // the layer split: on for a discrete CUDA card, off for HIP (opt-in), for an integrated GPU and under 026; =0 / =1 win
    CHECK(pcie_auto_split_default(false, true, false, nullptr));
    CHECK(!pcie_auto_split_default(true, true, false, nullptr));
    CHECK(!pcie_auto_split_default(false, false, false, nullptr));
    CHECK(!pcie_auto_split_default(false, true, true, nullptr));
    CHECK(!pcie_auto_split_default(false, true, false, "0"));
    CHECK(pcie_auto_split_default(true, true, false, "1"));
    CHECK(pcie_auto_split_default(false, false, false, "1"));
    CHECK(pcie_auto_split_default(false, true, false, ""));   // empty = unset

    // Pillar A02: serial slow-PCIe initial share (link_gbps < 10.0 && PCIE_OVERLAP == 0 -> 0.0)
    CHECK(near(pcie_initial_frac_for_link(6.5, 0.55, /*pcie_overlap=*/false), 0.0));
    CHECK(near(pcie_initial_frac_for_link(9.9, 0.55, /*pcie_overlap=*/false), 0.0));
    // Overlapped PCIe 3.0x8 or fast PCIe 4.0x8/x16 (>= 10 GB/s) keeps proportional auto-tuning start
    CHECK(near(pcie_initial_frac_for_link(6.5, 0.55, /*pcie_overlap=*/true), 0.55 * 6.5 / 20.0));
    CHECK(near(pcie_initial_frac_for_link(10.0, 0.55, /*pcie_overlap=*/false), 0.55 * 10.0 / 20.0));
    CHECK(near(pcie_initial_frac_for_link(14.3, 0.55, /*pcie_overlap=*/false), 0.55 * 14.3 / 20.0));
    CHECK(near(pcie_initial_frac_for_link(26.0, 0.55, /*pcie_overlap=*/true), 0.55));
    CHECK(near(pcie_initial_frac_for_link(0.0, 0.55, /*pcie_overlap=*/false), 0.55));
    CHECK(!pcie_overlap_default_on(/*hip_build=*/true, false, nullptr));
    CHECK(pcie_overlap_default_on(/*hip_build=*/true, false, "1"));
    CHECK(pcie_overlap_default_on(/*hip_build=*/false, false, nullptr));
    CHECK(!pcie_overlap_default_on(/*hip_build=*/false, false, "0"));
    CHECK(!pcie_overlap_default_on(/*hip_build=*/false, true, "1"));

    // Pillar A02: PcieModel shared-DDR4 contention (d >= c) on PCIe 3.0x8 (6.5 GB/s, PCIE_OVERLAP=0)
    // vs PCIe 4.0x16 (24 GB/s, PCIE_OVERLAP=1).
    {
        slender::core::PcieModel pm;
        pm.on = true;
        pm.link_gbps = 6.5;
        pm.pcie_overlap = false;
        // True physics: DDR4-2666 CPU = 0.02 + 0.05*n_c + 0.05*n_p (1:1 shared DDR contention, d == c),
        // serial PCIe 3.0x8 GPU = 0.12 + 0.25*n_p.
        for (int i = 0; i < 40; ++i) {
            const int nc = 2 + (i % 5);
            const int np = i % 3;
            const double p_ms = 0.02 + 0.05 * nc + 0.05 * np;
            const double g_ms = 0.12 + 0.25 * np;
            pm.sample(nc, np, p_ms, g_ms);
        }
        pm.solve();
        CHECK(pm.ready());
        // d MUST NOT be artificially clamped to 0.65*c (~0.0325); it must recover ~0.05 (d > 0.85*c).
        CHECK(pm.c > 0.04 && pm.c < 0.06);
        CHECK(pm.d > 0.85 * pm.c);
        // For nmiss = 6 (CPU = 0.32 ms, GPU(0) = 0.12 ms, GPU(1) = 0.37 ms) and nmiss = 8 (CPU = 0.42 ms,
        // GPU(1) = 0.37 ms, CPU(1) = 0.42 ms): optimal PCIe count MUST be 0!
        pm.explore = 1; pm.explore_zero = 1;
        CHECK(pm.pick(6, 0, /*want_min1=*/false) == 0);
        pm.explore = 1; pm.explore_zero = 1;
        CHECK(pm.pick(8, 0, /*want_min1=*/false) == 0);
    }
    {
        // Fast PCIe 4.0x16 (24 GB/s, PCIE_OVERLAP=1) with compute-bound CPU: d cap keeps anti-oscillation,
        // and PcieModel shifts misses onto the fast overlapped PCIe lane.
        slender::core::PcieModel pm;
        pm.on = true;
        pm.link_gbps = 24.0;
        pm.pcie_overlap = true;
        for (int i = 0; i < 40; ++i) {
            const int nc = 1 + (i % 5);
            const int np = i % 4;
            const double p_ms = 0.02 + 0.08 * nc + 0.07 * np;   // noisy high d -> capped at 0.65*c on fast overlap
            const double g_ms = np == 0 ? 0.14 : std::max(0.14, 0.10 + 0.04 * np);
            pm.sample(nc, np, p_ms, g_ms);
        }
        pm.solve();
        CHECK(pm.ready());
        CHECK(pm.d <= 0.65 * pm.c + 1e-6);
        pm.explore = 1; pm.explore_zero = 1;
        CHECK(pm.pick(6, 0, /*want_min1=*/false) >= 2);
    }
    {
        // Serial PCIe 4.0x8 (14.3 GB/s, PCIE_OVERLAP=0) with a compute-bound weak CPU (d == 0, c == 0.08 ms):
        // real speedup > 20% cleanly passes the serial hysteresis margin and offloads >= 2 misses to PCIe.
        slender::core::PcieModel pm;
        pm.on = true;
        pm.link_gbps = 14.3;
        pm.pcie_overlap = false;
        for (int i = 0; i < 40; ++i) {
            const int nc = 2 + (i % 5);
            const int np = i % 4;
            const double p_ms = 0.02 + 0.08 * nc;
            const double g_ms = 0.12 + 0.12 * np;
            pm.sample(nc, np, p_ms, g_ms);
        }
        pm.solve();
        CHECK(pm.ready());
        pm.explore = 1; pm.explore_zero = 1;
        CHECK(pm.pick(8, 0, /*want_min1=*/false) >= 2);
    }

    if (fails == 0) std::printf("pcie_share_rule_test: ok\n");
    return fails == 0 ? 0 : 1;
}

// The default CPU share is not armed when every expert is resident (#1595): no GPU, no model.
#include <cstdio>
#include <string>

#include "slender/prefill/share_rules.hpp"

using slender::prefill::share_rules::default_share_has_work;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    const long long pairs = 48 * 512;
    CHECK(default_share_has_work(pairs - 1, pairs));       // one expert streams: the share has something to take
    CHECK(default_share_has_work(1500, pairs));            // a 12 GB card: most of them stream
    CHECK(!default_share_has_work(pairs, pairs));          // every expert resident: nothing to take
    CHECK(!default_share_has_work(pairs + 100, pairs));    // a cache with spare slots
    CHECK(default_share_has_work(0, pairs));               // empty cache
    CHECK(default_share_has_work(100000, 0));              // total unknown: keep today's behaviour
    static_assert(!default_share_has_work(10, 10), "constexpr");

    // BW-MEASURE E25: the default limit is 3,072 tokens, 1,024 for a class that keeps the old one
    CHECK(slender::prefill::share_rules::default_share_limit() == 3072);
    CHECK(slender::prefill::share_rules::default_share_limit(true) == slender::prefill::share_rules::kShareLimitNew);
    CHECK(slender::prefill::share_rules::default_share_limit(false) == 1024);
    CHECK(slender::prefill::share_rules::gfx12_share_limit(true) == 2304 && slender::prefill::share_rules::gfx12_share_limit(false) == 3072);   // AMD-Q
    static_assert(slender::prefill::share_rules::kShareLimitOld == 1024, "the old limit (the way back is SLENDER_PREFILL_CPU_SHARE_MAX=1024)");

    // H11: memory verdicts
    using namespace slender::prefill::share_rules;
    const uint64_t G = 1ull << 30;
    ShareMemory m;
    m.buffer_bytes = G / 3;
    CHECK(default_share_memory_verdict(m).arm);                                   // nothing known: today's behaviour
    m.avail_ram = 20 * G; m.avail_commit = 30 * G;
    CHECK(default_share_memory_verdict(m).arm);                                   // plenty of RAM and commit
    m.avail_ram = 3 * G;
    CHECK(!default_share_memory_verdict(m).arm);                                  // RAM below buffers + margin
    CHECK(default_share_memory_verdict(m).why.find("RAM is free") != std::string::npos);
    m.avail_ram = kShareRamMargin + m.buffer_bytes;
    CHECK(default_share_memory_verdict(m).arm);                                   // exactly enough
    m.avail_ram = kShareRamMargin + m.buffer_bytes - 1;
    CHECK(!default_share_memory_verdict(m).arm);                                  // one byte short
    m.avail_ram = 20 * G; m.avail_commit = 3 * G;
    {
        const ShareVerdict v = default_share_memory_verdict(m);
        CHECK(!v.arm);                                                            // Windows commit nearly used up
        CHECK(v.why.find("commit") != std::string::npos);
    }
    m.avail_commit = kUnknown;
    m.inplace_bytes = 18 * G;                                                     // file pages the RAM cannot keep
    {
        const ShareVerdict v = default_share_memory_verdict(m);
        CHECK(!v.arm);
        CHECK(v.why.find("file pages") != std::string::npos);
    }
    m.inplace_bytes = 10 * G;                                                     // they fit with the margin
    CHECK(default_share_memory_verdict(m).arm);
    m.avail_ram = kUnknown; m.inplace_bytes = 500 * G;
    CHECK(default_share_memory_verdict(m).arm);                                   // RAM unknown: never blocks

    // Pillar A02: link_rule_enabled unlocked on discrete HIP (RDNA2/3/4) while preserving CUDA & APU guards
    // Discrete HIP RDNA2 (gfx103x -> 10.3), RDNA3 (gfx110x -> 11.0), RDNA4 (gfx120x -> 12.0) enabled by default (env=-1)
    CHECK(link_rule_enabled(/*cuda=*/false, /*discrete=*/true, /*link_probed=*/true, 10, 3, -1));
    CHECK(link_rule_enabled(/*cuda=*/false, /*discrete=*/true, /*link_probed=*/true, 11, 0, -1));
    CHECK(link_rule_enabled(/*cuda=*/false, /*discrete=*/true, /*link_probed=*/true, 12, 0, -1));
    // Older HIP gfx906 (9.0) stays off by default, opt-in with env=1
    CHECK(!link_rule_enabled(/*cuda=*/false, /*discrete=*/true, /*link_probed=*/true, 9, 0, -1));
    CHECK(link_rule_enabled(/*cuda=*/false, /*discrete=*/true, /*link_probed=*/true, 9, 0, 1));
    // Integrated HIP APU (Strix Halo / Phoenix), unprobed link, and env=0 MUST stay disabled
    CHECK(!link_rule_enabled(/*cuda=*/false, /*discrete=*/false, /*link_probed=*/true, 11, 5, -1));
    CHECK(!link_rule_enabled(/*cuda=*/false, /*discrete=*/false, /*link_probed=*/true, 11, 5, 1));
    CHECK(!link_rule_enabled(/*cuda=*/false, /*discrete=*/true, /*link_probed=*/false, 10, 3, -1));
    CHECK(!link_rule_enabled(/*cuda=*/false, /*discrete=*/true, /*link_probed=*/true, 10, 3, 0));
    // CUDA sm_86 / sm_89 / sm_120 preserved identically; older sm_70 stays opt-in (=1)
    CHECK(link_rule_enabled(/*cuda=*/true, /*discrete=*/true, /*link_probed=*/true, 12, 0, -1));
    CHECK(link_rule_enabled(/*cuda=*/true, /*discrete=*/true, /*link_probed=*/true, 8, 9, -1));
    CHECK(link_rule_enabled(/*cuda=*/true, /*discrete=*/true, /*link_probed=*/true, 8, 6, -1));
    CHECK(!link_rule_enabled(/*cuda=*/true, /*discrete=*/true, /*link_probed=*/true, 7, 0, -1));
    CHECK(link_rule_enabled(/*cuda=*/true, /*discrete=*/true, /*link_probed=*/true, 7, 0, 1));
    CHECK(!link_rule_enabled(/*cuda=*/true, /*discrete=*/true, /*link_probed=*/true, 12, 0, 0));

    // Pillar A02: link_rule calibration on RX 6600 PCIe 3.0x8 (6.5 GB/s, 6C AVX2) vs PCIe 4.0x16 (14+ GB/s)
    {
        LinkRuleIn rx6600_pcie3{};
        rx6600_pcie3.link_gbps = 6.5;
        rx6600_pcie3.pool_workers = 6;
        rx6600_pcie3.resident = 3000;
        rx6600_pcie3.total = 10240;
        rx6600_pcie3.blob_mb = 1.85;   // ~13.4 GB non-resident -> F ~ 2060 ms
        const LinkRule r = link_rule(rx6600_pcie3);
        CHECK(r.arm);
        CHECK(r.floor_ms > 2000.0);
        CHECK(r.nt == kLinkNtWide);    // NT=64 on slow PCIe 3.0x8
        CHECK(r.limit >= 4096 && r.limit <= kShareLimitMax);
        CHECK((r.limit % kShareLimitGrid) == 0);
    }
    {
        LinkRuleIn pcie4_fast{};
        pcie4_fast.link_gbps = 26.0;
        pcie4_fast.pool_workers = 16;
        pcie4_fast.resident = 6000;
        pcie4_fast.total = 10240;
        pcie4_fast.blob_mb = 1.30;     // ~5.5 GB non-resident -> F ~ 212 ms (< 800 ms)
        const LinkRule r = link_rule(pcie4_fast);
        CHECK(r.arm);
        CHECK(r.floor_ms < kLinkWideFloorMs);
        CHECK(r.limit == kShareLimitNew);
        CHECK(r.nt == 0);              // fast link keeps default MAXT (8)
    }

    if (failed == 0) std::printf("share_rules_test: ok\n");
    return failed ? 1 : 0;
}

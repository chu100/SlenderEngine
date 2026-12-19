// src/core/nv_defaults_test.cpp - the NVIDIA per-architecture default tables (no GPU needed): the sm_121 (GB10, DGX Spark) table, its
// two off switches, and that no other card's table changed.
#include "slender/core/bw_dense_defaults.hpp"
#include "slender/core/nv_chunk.hpp"
#include "slender/core/nv_defaults.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <tuple>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static const std::string* find(const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
    for (const auto& kv : t)
        if (kv.first == k) return &kv.second;
    return nullptr;
}

int main() {
    using namespace slender::core;
    unset("SLENDER_SM121_PERF");
    unset("SLENDER_SM120_PERF");
    unset("SLENDER_SM100_PERF");
    unset("SLENDER_SM90_PERF");
    unset("SLENDER_SM89_PERF");
    unset("SLENDER_SM87_PERF");
    unset("SLENDER_SM86_PERF");
    unset("SLENDER_SM80_PERF");
    unset("SLENDER_SM75_PERF");
    unset("SLENDER_SM70_PERF");
    unset("SLENDER_SM61_PERF");
    unset("SLENDER_SM60_PERF");
    unset("SLENDER_NV_DEFAULTS");
    unset("SLENDER_EMULATE_CC");
    // GB10 (12.1): the five measured switches, and nothing else
    {
        const auto t = nv_default_env(12, 1, false);
        CHECK(t.size() == 5);
        CHECK(find(t, "SLENDER_PF_FUSED") && *find(t, "SLENDER_PF_FUSED") == "1");
        CHECK(find(t, "SLENDER_PREFILL_NVFP4") && *find(t, "SLENDER_PREFILL_NVFP4") == "w4a4");
        CHECK(find(t, "SLENDER_HC_UPMIX") && *find(t, "SLENDER_HC_UPMIX") == "1");
        CHECK(find(t, "SLENDER_SIDE_MIXER") && *find(t, "SLENDER_SIDE_MIXER") == "2");
        CHECK(find(t, "SLENDER_SPEC_COST") && *find(t, "SLENDER_SPEC_COST") == "1");
    }
    // SLENDER_DEFAULTS=026 (the 0.2.7 master switch; the sm_121 table is newer than 0.2.6) empties it
    CHECK(nv_default_env(12, 1, true).empty());
    // SLENDER_SM121_PERF=0 empties it; any other value keeps it
    put("SLENDER_SM121_PERF", "0");
    CHECK(nv_default_env(12, 1, false).empty());
    put("SLENDER_SM121_PERF", "1");
    CHECK(nv_default_env(12, 1, false).size() == 5);
    unset("SLENDER_SM121_PERF");
    // sm_120 (RTX 50 Blackwell): 21 audited 0-ULP / fork-verified switches; SLENDER_DEFAULTS=026 and SLENDER_SM120_PERF=0 empty it
    {
        const auto t = nv_default_env(12, 0, false);
        CHECK(t.size() == 21);
        CHECK(find(t, "SLENDER_SIDE_MIXER") && *find(t, "SLENDER_SIDE_MIXER") == "2");
        CHECK(find(t, "SLENDER_ATTN_DAILY") && *find(t, "SLENDER_ATTN_DAILY") == "1");
        CHECK(find(t, "SLENDER_GR_UP75") && *find(t, "SLENDER_GR_UP75") == "1");
        CHECK(find(t, "SLENDER_GU_SWIGLU") && *find(t, "SLENDER_GU_SWIGLU") == "1");
        CHECK(find(t, "SLENDER_QSA_ROWS") && *find(t, "SLENDER_QSA_ROWS") == "1");
        CHECK(find(t, "SLENDER_B6_MMVQ_ROWS") && *find(t, "SLENDER_B6_MMVQ_ROWS") == "1");
        CHECK(find(t, "SLENDER_SPEC_COST") && *find(t, "SLENDER_SPEC_COST") == "1");
        CHECK(find(t, "SLENDER_GDN_SPLIT") && *find(t, "SLENDER_GDN_SPLIT") == "1");
        CHECK(find(t, "SLENDER_FUSE_CONVAB") && *find(t, "SLENDER_FUSE_CONVAB") == "1");
        CHECK(find(t, "SLENDER_FUSE_WAIT") && *find(t, "SLENDER_FUSE_WAIT") == "2");
        CHECK(find(t, "SLENDER_DF_PLE") && *find(t, "SLENDER_DF_PLE") == "1");
        CHECK(find(t, "SLENDER_QFUSE") && *find(t, "SLENDER_QFUSE") == "1");
        CHECK(find(t, "SLENDER_HC_UPMIX") && *find(t, "SLENDER_HC_UPMIX") == "1");
        CHECK(find(t, "SLENDER_GDN_TC") && *find(t, "SLENDER_GDN_TC") == "1");
        CHECK(find(t, "SLENDER_GDN_CONVL2") && *find(t, "SLENDER_GDN_CONVL2") == "1");
        CHECK(find(t, "SLENDER_EXP_MODE") && *find(t, "SLENDER_EXP_MODE") == "8");
        CHECK(find(t, "SLENDER_DEQUANT_SIDE") && *find(t, "SLENDER_DEQUANT_SIDE") == "1");
        CHECK(find(t, "SLENDER_PLE_COPY_STREAM") && *find(t, "SLENDER_PLE_COPY_STREAM") == "1");
        CHECK(find(t, "SLENDER_LFUSE") && *find(t, "SLENDER_LFUSE") == "1");
        CHECK(find(t, "SLENDER_Q80_ROWS1") && *find(t, "SLENDER_Q80_ROWS1") == "1");
        CHECK(find(t, "SLENDER_PREFILL_EQUAL") && *find(t, "SLENDER_PREFILL_EQUAL") == "1");
    }
    CHECK(nv_default_env(12, 0, true).empty());
    put("SLENDER_SM120_PERF", "0");
    CHECK(nv_default_env(12, 0, false).empty());
    unset("SLENDER_SM120_PERF");
    // Unsupported Maxwell (sm_52) stays empty
    CHECK(nv_default_env(5, 2, false).empty());
    // First-class sm_80+ tables (sm_80, sm_86, sm_87, sm_89, sm_90, sm_100, sm_103): 21 base switches + PREFILL_EQUAL (!defaults026)
    for (const auto& [mj, mn, off_env] : std::vector<std::tuple<int, int, const char*>>{
             {8, 0, "SLENDER_SM80_PERF"}, {8, 6, "SLENDER_SM86_PERF"}, {8, 7, "SLENDER_SM87_PERF"},
             {8, 9, "SLENDER_SM89_PERF"}, {9, 0, "SLENDER_SM90_PERF"}, {10, 0, "SLENDER_SM100_PERF"},
             {10, 3, "SLENDER_SM100_PERF"}}) {
        const auto t = nv_default_env(mj, mn, false);
        CHECK(t.size() == 22);
        CHECK(find(t, "SLENDER_CPU_IQ_ALL_EXACT1") && *find(t, "SLENDER_CPU_IQ_ALL_EXACT1") == "1");
        CHECK(find(t, "SLENDER_SIDE_MIXER") && *find(t, "SLENDER_SIDE_MIXER") == "2");
        CHECK(find(t, "SLENDER_ATTN_DAILY") && *find(t, "SLENDER_ATTN_DAILY") == "1");
        CHECK(find(t, "SLENDER_GR_UP75") && *find(t, "SLENDER_GR_UP75") == "1");
        CHECK(find(t, "SLENDER_GU_SWIGLU") && *find(t, "SLENDER_GU_SWIGLU") == "1");
        CHECK(find(t, "SLENDER_QSA_ROWS") && *find(t, "SLENDER_QSA_ROWS") == "1");
        CHECK(find(t, "SLENDER_B6_MMVQ_ROWS") && *find(t, "SLENDER_B6_MMVQ_ROWS") == "1");
        CHECK(find(t, "SLENDER_SPEC_COST") && *find(t, "SLENDER_SPEC_COST") == "1");
        CHECK(find(t, "SLENDER_GDN_SPLIT") && *find(t, "SLENDER_GDN_SPLIT") == "1");
        CHECK(find(t, "SLENDER_FUSE_CONVAB") && *find(t, "SLENDER_FUSE_CONVAB") == "1");
        CHECK(find(t, "SLENDER_FUSE_WAIT") && *find(t, "SLENDER_FUSE_WAIT") == "2");
        CHECK(find(t, "SLENDER_DF_PLE") && *find(t, "SLENDER_DF_PLE") == "1");
        CHECK(find(t, "SLENDER_QFUSE") && *find(t, "SLENDER_QFUSE") == "1");
        CHECK(find(t, "SLENDER_HC_UPMIX") && *find(t, "SLENDER_HC_UPMIX") == "1");
        CHECK(find(t, "SLENDER_GDN_TC") && *find(t, "SLENDER_GDN_TC") == "1");
        CHECK(find(t, "SLENDER_GDN_CONVL2") && *find(t, "SLENDER_GDN_CONVL2") == "1");
        CHECK(find(t, "SLENDER_EXP_MODE") && *find(t, "SLENDER_EXP_MODE") == "8");
        CHECK(find(t, "SLENDER_DEQUANT_SIDE") && *find(t, "SLENDER_DEQUANT_SIDE") == "1");
        CHECK(find(t, "SLENDER_PLE_COPY_STREAM") && *find(t, "SLENDER_PLE_COPY_STREAM") == "1");
        CHECK(find(t, "SLENDER_LFUSE") && *find(t, "SLENDER_LFUSE") == "1");
        CHECK(find(t, "SLENDER_Q80_ROWS1") && *find(t, "SLENDER_Q80_ROWS1") == "1");
        CHECK(find(t, "SLENDER_PREFILL_EQUAL") && *find(t, "SLENDER_PREFILL_EQUAL") == "1");
        CHECK(!find(t, "SLENDER_ADAPT_NOWAIT") && !find(t, "SLENDER_ADAPT_LAG"));
        const auto t026 = nv_default_env(mj, mn, true);
        CHECK(t026.size() == 21 && !find(t026, "SLENDER_PREFILL_EQUAL"));
        put(off_env, "0");
        CHECK(nv_default_env(mj, mn, false).empty());
        unset(off_env);
        put("SLENDER_NV_DEFAULTS", "0");
        CHECK(nv_default_env(mj, mn, false).empty());
        unset("SLENDER_NV_DEFAULTS");
    }
    // Turing (sm_75): 18 verified 0-ULP / bitwise / portable speed switches + PREFILL_EQUAL (!defaults026),
    // no sm_80+-only GDN_TC / HC_UPMIX and no SLENDER_EXP_MODE (keeps Turing mode 4 + sm75_down_em)
    {
        const auto t = nv_default_env(7, 5, false);
        CHECK(t.size() == 19);
        CHECK(find(t, "SLENDER_CPU_IQ_ALL_EXACT1") && *find(t, "SLENDER_CPU_IQ_ALL_EXACT1") == "1");
        CHECK(find(t, "SLENDER_SIDE_MIXER") && *find(t, "SLENDER_SIDE_MIXER") == "2");
        CHECK(find(t, "SLENDER_ATTN_DAILY") && *find(t, "SLENDER_ATTN_DAILY") == "1");
        CHECK(find(t, "SLENDER_GR_UP75") && *find(t, "SLENDER_GR_UP75") == "1");
        CHECK(find(t, "SLENDER_GU_SWIGLU") && *find(t, "SLENDER_GU_SWIGLU") == "1");
        CHECK(find(t, "SLENDER_QSA_ROWS") && *find(t, "SLENDER_QSA_ROWS") == "1");
        CHECK(find(t, "SLENDER_B6_MMVQ_ROWS") && *find(t, "SLENDER_B6_MMVQ_ROWS") == "1");
        CHECK(find(t, "SLENDER_SPEC_COST") && *find(t, "SLENDER_SPEC_COST") == "1");
        CHECK(find(t, "SLENDER_GDN_SPLIT") && *find(t, "SLENDER_GDN_SPLIT") == "1");
        CHECK(find(t, "SLENDER_FUSE_CONVAB") && *find(t, "SLENDER_FUSE_CONVAB") == "1");
        CHECK(find(t, "SLENDER_FUSE_WAIT") && *find(t, "SLENDER_FUSE_WAIT") == "2");
        CHECK(find(t, "SLENDER_DF_PLE") && *find(t, "SLENDER_DF_PLE") == "1");
        CHECK(find(t, "SLENDER_QFUSE") && *find(t, "SLENDER_QFUSE") == "1");
        CHECK(find(t, "SLENDER_GDN_CONVL2") && *find(t, "SLENDER_GDN_CONVL2") == "1");
        CHECK(find(t, "SLENDER_DEQUANT_SIDE") && *find(t, "SLENDER_DEQUANT_SIDE") == "1");
        CHECK(find(t, "SLENDER_PLE_COPY_STREAM") && *find(t, "SLENDER_PLE_COPY_STREAM") == "1");
        CHECK(find(t, "SLENDER_LFUSE") && *find(t, "SLENDER_LFUSE") == "1");
        CHECK(find(t, "SLENDER_Q80_ROWS1") && *find(t, "SLENDER_Q80_ROWS1") == "1");
        CHECK(find(t, "SLENDER_PREFILL_EQUAL") && *find(t, "SLENDER_PREFILL_EQUAL") == "1");
        CHECK(!find(t, "SLENDER_GDN_TC") && !find(t, "SLENDER_HC_UPMIX") && !find(t, "SLENDER_EXP_MODE"));
        const auto t026 = nv_default_env(7, 5, true);
        CHECK(t026.size() == 18 && !find(t026, "SLENDER_PREFILL_EQUAL"));
        const auto t11 = nv_default_env(7, 5, false, 11ull << 30);
        CHECK(t11.size() == 20 && find(t11, "SLENDER_ADAPT_FETCH") && *find(t11, "SLENDER_ADAPT_FETCH") == "2");
        const auto t16 = nv_default_env(7, 5, false, 16ull << 30);
        CHECK(t16.size() == 19 && !find(t16, "SLENDER_ADAPT_FETCH"));
        put("SLENDER_SM75_PERF", "0");
        CHECK(nv_default_env(7, 5, false).empty());
        unset("SLENDER_SM75_PERF");
    }
    // Volta (sm_70 V100 / Titan V): 19 verified switches + PF_WMMA (when !defaults026), no sm_80+-only GDN_TC
    {
        const auto t = nv_default_env(7, 0, false);
        CHECK(t.size() == 20);
        CHECK(find(t, "SLENDER_SIDE_MIXER") && *find(t, "SLENDER_SIDE_MIXER") == "2");
        CHECK(find(t, "SLENDER_ATTN_DAILY") && *find(t, "SLENDER_ATTN_DAILY") == "1");
        CHECK(find(t, "SLENDER_GR_UP75") && *find(t, "SLENDER_GR_UP75") == "1");
        CHECK(find(t, "SLENDER_GU_SWIGLU") && *find(t, "SLENDER_GU_SWIGLU") == "1");
        CHECK(find(t, "SLENDER_QSA_ROWS") && *find(t, "SLENDER_QSA_ROWS") == "1");
        CHECK(find(t, "SLENDER_B6_MMVQ_ROWS") && *find(t, "SLENDER_B6_MMVQ_ROWS") == "1");
        CHECK(find(t, "SLENDER_SPEC_COST") && *find(t, "SLENDER_SPEC_COST") == "1");
        CHECK(find(t, "SLENDER_GDN_SPLIT") && *find(t, "SLENDER_GDN_SPLIT") == "1");
        CHECK(find(t, "SLENDER_FUSE_CONVAB") && *find(t, "SLENDER_FUSE_CONVAB") == "1");
        CHECK(find(t, "SLENDER_FUSE_WAIT") && *find(t, "SLENDER_FUSE_WAIT") == "2");
        CHECK(find(t, "SLENDER_DF_PLE") && *find(t, "SLENDER_DF_PLE") == "1");
        CHECK(find(t, "SLENDER_QFUSE") && *find(t, "SLENDER_QFUSE") == "1");
        CHECK(find(t, "SLENDER_GDN_CONVL2") && *find(t, "SLENDER_GDN_CONVL2") == "1");
        CHECK(find(t, "SLENDER_DEQUANT_SIDE") && *find(t, "SLENDER_DEQUANT_SIDE") == "1");
        CHECK(find(t, "SLENDER_PLE_COPY_STREAM") && *find(t, "SLENDER_PLE_COPY_STREAM") == "1");
        CHECK(find(t, "SLENDER_LFUSE") && *find(t, "SLENDER_LFUSE") == "1");
        CHECK(find(t, "SLENDER_EXP_MODE") && *find(t, "SLENDER_EXP_MODE") == "8");
        CHECK(find(t, "SLENDER_SM70_TABLE") && *find(t, "SLENDER_SM70_TABLE") == "1");
        CHECK(find(t, "SLENDER_Q80_ROWS1") && *find(t, "SLENDER_Q80_ROWS1") == "1");
        CHECK(find(t, "SLENDER_PF_WMMA") && *find(t, "SLENDER_PF_WMMA") == "1");
        CHECK(!find(t, "SLENDER_GDN_TC"));
        CHECK(!find(t, "SLENDER_HC_UPMIX"));
        const auto t026 = nv_default_env(7, 0, true);
        CHECK(t026.size() == 19 && !find(t026, "SLENDER_PF_WMMA"));
        put("SLENDER_SM70_PERF", "0");
        CHECK(nv_default_env(7, 0, false).empty());
        unset("SLENDER_SM70_PERF");
    }
    // Pascal (sm_61 P40 / 1080 Ti): 7 safe switches, no sm_80+-only GDN_TC
    {
        const auto t = nv_default_env(6, 1, false);
        CHECK(t.size() == 7);
        CHECK(find(t, "SLENDER_SPEC_COST") && *find(t, "SLENDER_SPEC_COST") == "1");
        CHECK(find(t, "SLENDER_GDN_SPLIT") && *find(t, "SLENDER_GDN_SPLIT") == "1");
        CHECK(find(t, "SLENDER_FUSE_CONVAB") && *find(t, "SLENDER_FUSE_CONVAB") == "1");
        CHECK(find(t, "SLENDER_FUSE_WAIT") && *find(t, "SLENDER_FUSE_WAIT") == "2");
        CHECK(find(t, "SLENDER_DF_PLE") && *find(t, "SLENDER_DF_PLE") == "1");
        CHECK(find(t, "SLENDER_QFUSE") && *find(t, "SLENDER_QFUSE") == "1");
        CHECK(find(t, "SLENDER_GDN_CONVL2") && *find(t, "SLENDER_GDN_CONVL2") == "1");
        CHECK(!find(t, "SLENDER_GDN_TC"));
        put("SLENDER_SM61_PERF", "0");
        CHECK(nv_default_env(6, 1, false).empty());
        unset("SLENDER_SM61_PERF");
    }
    {
        const auto a = nv_default_env(8, 6, false), b = nv_default_env(8, 6, true);
        CHECK(a.size() == b.size() + 1 && find(a, "SLENDER_PREFILL_EQUAL") && !find(b, "SLENDER_PREFILL_EQUAL"));
        CHECK(std::equal(b.begin(), b.end(), a.begin()));   // SLENDER_DEFAULTS=026 keeps the base sm_86 table minus post-026 switches
        const auto p = nv_default_env(6, 0, false), q = nv_default_env(6, 0, true);
        CHECK(!p.empty() && p == q);
        CHECK(!find(a, "SLENDER_PF_FUSED") && !find(p, "SLENDER_PF_FUSED"));
    }
    // round 0212: SLENDER_MMQ_KQ=1 is a default for compute capability 8.0+ (owner yes 11-03), with its own off switches
    unset("SLENDER_NV_KQ_DEFAULT");
    CHECK(kNvKqDefaultOn);
    for (int major : {8, 9, 10, 12}) CHECK(nv_kq_default_env(major, 0, false).size() == 1);   // on without any switch
    put("SLENDER_NV_KQ_DEFAULT", "1");
    for (int major : {8, 9, 10, 12}) {
        const auto k = nv_kq_default_env(major, 0, false);
        CHECK(k.size() == 1 && find(k, "SLENDER_MMQ_KQ") && *find(k, "SLENDER_MMQ_KQ") == "1");
    }
    CHECK(nv_kq_default_env(7, 5, false).size() == 1);   // Turing (sm_75): K-quant MMQ prompt path on by default
    CHECK(nv_kq_default_env(7, 0, false).empty());       // Volta / Pascal keep the FP16 prompt path
    CHECK(nv_kq_default_env(6, 0, false).empty());
    CHECK(nv_kq_default_env(12, 0, true).empty());     // SLENDER_DEFAULTS=026
    put("SLENDER_NV_KQ_DEFAULT", "0");
    CHECK(nv_kq_default_env(12, 0, false).empty());    // its own off switch
    unset("SLENDER_NV_KQ_DEFAULT");
    // the other tables are unchanged by it
    CHECK(nv_default_env(12, 0, false).size() == 21);
    // round 0212: the NVIDIA prompt-chunk ceiling of a bare `--prefill auto` (nv_chunk.hpp)
    CHECK(nv_chunk_ceiling(nullptr, false) == 32768);
    CHECK(nv_chunk_ceiling("1", false) == 32768);
    CHECK(nv_chunk_ceiling("16", false) == 16384);
    CHECK(nv_chunk_ceiling("0", false) == 0);          // SLENDER_NV_CHUNK=0 keeps 8192
    CHECK(nv_chunk_ceiling(nullptr, true) == 0);       // SLENDER_DEFAULTS=026 keeps 8192
    CHECK(nv_chunk_ceiling("16", true) == 0);
    CHECK(!nv_chunk_card_ok(7) && !nv_chunk_card_ok(6) && nv_chunk_card_ok(8) && nv_chunk_card_ok(12));   // Volta / Turing / Pascal keep 8192
    CHECK(nv_chunk_step_down(32768) == 16384 && nv_chunk_step_down(16384) == 8192 && nv_chunk_step_down(8192) == 8192);
    // bw_dense_defaults: SLENDER_SMALL_UNR=3 default on sm_120 and sm_89 (Ada), off on sm_86 and under off switches
    CHECK(slender::small_unr_default(12, 0, false) == 3);
    CHECK(slender::small_unr_default(8, 9, false) == 3);
    CHECK(slender::small_unr_default(8, 6, false) == 0);
    CHECK(slender::small_unr_default(12, 0, true) == 0 && slender::small_unr_default(8, 9, true) == 0);
    put("SLENDER_SM89_PERF", "0");
    CHECK(slender::small_unr_default(8, 9, false) == 0);
    CHECK(slender::small_unr_default(12, 0, false) == 3);
    unset("SLENDER_SM89_PERF");
    put("SLENDER_NV_DEFAULTS", "0");
    CHECK(slender::small_unr_default(8, 9, false) == 0 && slender::small_unr_default(12, 0, false) == 0);
    unset("SLENDER_NV_DEFAULTS");
    // SLENDER_ADAPT_FETCH=2 auto-default: <= 16 GiB sm_120/sm_121 and <= 13 GiB sm_86/sm_89
    {
        CHECK(!adapt_fetch_default_card(12, 0, 0));
        CHECK(adapt_fetch_default_card(12, 0, 16ull << 30));
        CHECK(!adapt_fetch_default_card(12, 0, (16ull << 30) + 1));
        CHECK(!adapt_fetch_default_card(12, 0, 32ull << 30));
        CHECK(adapt_fetch_default_card(12, 1, 16ull << 30));
        CHECK(!adapt_fetch_default_card(12, 1, 128ull << 30));
        CHECK(!adapt_fetch_default_card(8, 6, 0));
        CHECK(adapt_fetch_default_card(8, 6, 8ull << 30));
        CHECK(adapt_fetch_default_card(8, 6, 12ull << 30));
        CHECK(adapt_fetch_default_card(8, 6, 13ull << 30));
        CHECK(!adapt_fetch_default_card(8, 6, 16ull << 30));
        CHECK(!adapt_fetch_default_card(8, 6, 24ull << 30));
        CHECK(adapt_fetch_default_card(8, 9, 12ull << 30));
        CHECK(adapt_fetch_default_card(8, 9, 13ull << 30));
        CHECK(!adapt_fetch_default_card(8, 9, 16ull << 30));
        CHECK(!adapt_fetch_default_card(8, 9, 24ull << 30));
        CHECK(!adapt_fetch_default_card(8, 0, 12ull << 30));
        CHECK(!adapt_fetch_default_card(9, 0, 12ull << 30));
        CHECK(!adapt_fetch_default_card(10, 0, 12ull << 30));
        CHECK(adapt_fetch_default_card(7, 5, 8ull << 30));
        CHECK(adapt_fetch_default_card(7, 5, 11ull << 30));
        CHECK(adapt_fetch_default_card(7, 5, 13ull << 30));
        CHECK(!adapt_fetch_default_card(7, 5, 16ull << 30));
        CHECK(!adapt_fetch_default_card(7, 0, 0));
        CHECK(adapt_fetch_default_card(7, 0, 16ull << 30));
        CHECK(adapt_fetch_default_card(7, 0, 17ull << 30));
        CHECK(!adapt_fetch_default_card(7, 0, 32ull << 30));
        CHECK(!adapt_fetch_default_card(6, 0, 12ull << 30));

        const auto v16 = nv_default_env(7, 0, false, 16ull << 30);
        CHECK(v16.size() == 21 && find(v16, "SLENDER_ADAPT_FETCH") && *find(v16, "SLENDER_ADAPT_FETCH") == "2");
        const auto v16_026 = nv_default_env(7, 0, true, 16ull << 30);
        CHECK(v16_026.size() == 19 && !find(v16_026, "SLENDER_ADAPT_FETCH") && !find(v16_026, "SLENDER_PF_WMMA"));
        const auto v32 = nv_default_env(7, 0, false, 32ull << 30);
        CHECK(v32.size() == 20 && !find(v32, "SLENDER_ADAPT_FETCH"));

        const auto b16 = nv_default_env(12, 0, false, 16ull << 30);
        CHECK(b16.size() == 22 && find(b16, "SLENDER_ADAPT_FETCH") && *find(b16, "SLENDER_ADAPT_FETCH") == "2");
        const auto b32 = nv_default_env(12, 0, false, 32ull << 30);
        CHECK(b32.size() == 21 && !find(b32, "SLENDER_ADAPT_FETCH"));
        CHECK(nv_default_env(12, 0, true, 16ull << 30).empty());

        const auto a12 = nv_default_env(8, 6, false, 12ull << 30);
        CHECK(a12.size() == 23 && find(a12, "SLENDER_ADAPT_FETCH") && *find(a12, "SLENDER_ADAPT_FETCH") == "2");
        const auto a12_026 = nv_default_env(8, 6, true, 12ull << 30);
        CHECK(a12_026.size() == 21 && !find(a12_026, "SLENDER_ADAPT_FETCH") && !find(a12_026, "SLENDER_PREFILL_EQUAL"));
        const auto a16 = nv_default_env(8, 6, false, 16ull << 30);
        CHECK(a16.size() == 22 && !find(a16, "SLENDER_ADAPT_FETCH"));

        const auto ada12 = nv_default_env(8, 9, false, 12ull << 30);
        CHECK(ada12.size() == 23 && find(ada12, "SLENDER_ADAPT_FETCH") && *find(ada12, "SLENDER_ADAPT_FETCH") == "2");
        const auto ada12_026 = nv_default_env(8, 9, true, 12ull << 30);
        CHECK(ada12_026.size() == 21 && !find(ada12_026, "SLENDER_ADAPT_FETCH") && !find(ada12_026, "SLENDER_PREFILL_EQUAL"));
        const auto ada24 = nv_default_env(8, 9, false, 24ull << 30);
        CHECK(ada24.size() == 22 && !find(ada24, "SLENDER_ADAPT_FETCH"));

        put("SLENDER_SM120_PERF", "0");
        CHECK(nv_default_env(12, 0, false, 16ull << 30).empty());
        unset("SLENDER_SM120_PERF");
        put("SLENDER_SM86_PERF", "0");
        CHECK(nv_default_env(8, 6, false, 12ull << 30).empty());
        unset("SLENDER_SM86_PERF");
        put("SLENDER_NV_DEFAULTS", "0");
        CHECK(nv_default_env(12, 0, false, 16ull << 30).empty());
        CHECK(nv_default_env(8, 9, false, 12ull << 30).empty());
        unset("SLENDER_NV_DEFAULTS");
    }
    // the one-argument form reads SLENDER_DEFAULTS
    put("SLENDER_DEFAULTS", "026");
    CHECK(nv_default_env(12, 1).empty());
    unset("SLENDER_DEFAULTS");
    if (fails == 0) std::printf("nv_defaults_test: ok\n");
    return fails == 0 ? 0 : 1;
}

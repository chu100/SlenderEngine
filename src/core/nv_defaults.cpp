// src/core/nv_defaults.cpp - see include/slender/core/nv_defaults.hpp.
#include "slender/core/nv_defaults.hpp"

#include "slender/core/defaults_026.hpp"
#include "slender/core/emulate.hpp"
#include "slender/platform/slender_env.hpp"

#include <cstdio>
#include <cstdlib>

namespace slender::core {

namespace {
bool off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}
}  // namespace

bool adapt_fetch_default_card(int major, int minor, uint64_t vram_bytes) {
    const int mj = slender::cc_major_of(major), mn = slender::cc_minor_of(minor);
    if (vram_bytes == 0) return false;
    if (mj == 12) return vram_bytes <= kAdaptFetchMaxVramBytes;
    if (mj == 7 && mn == 0) return vram_bytes <= kAdaptFetchVoltaVramBytes;
    if ((mj == 8 && (mn == 6 || mn == 9)) || (mj == 7 && mn == 5)) return vram_bytes <= kAdaptFetchLowVramBytes;
    return false;
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    return nv_default_env(major, minor, slender::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026) {
    return nv_default_env(major, minor, defaults026, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes) {
    std::vector<std::pair<std::string, std::string>> t;
    if (off("SLENDER_NV_DEFAULTS")) return t;
    const int mj = slender::cc_major_of(major), mn = slender::cc_minor_of(minor);
    if (mj == 12 && mn == 0) {
        if (off("SLENDER_SM120_PERF") || defaults026) return t;
        t = {
            // 0-ULP & fork-verified Blackwell (sm_120) defaults (all verified safe for N=2048/2560, HC=4, LR=256/320, HV=32/48, C=8192/10240)
            {"SLENDER_SIDE_MIXER", "2"},
            {"SLENDER_ATTN_DAILY", "1"},
            {"SLENDER_GR_UP75", "1"},
            {"SLENDER_GU_SWIGLU", "1"},
            {"SLENDER_QSA_ROWS", "1"},
            {"SLENDER_B6_MMVQ_ROWS", "1"},
            {"SLENDER_SPEC_COST", "1"},
            {"SLENDER_GDN_SPLIT", "1"},
            {"SLENDER_FUSE_CONVAB", "1"},
            {"SLENDER_FUSE_WAIT", "2"},
            {"SLENDER_DF_PLE", "1"},
            {"SLENDER_QFUSE", "1"},
            {"SLENDER_HC_UPMIX", "1"},
            {"SLENDER_GDN_TC", "1"},
            {"SLENDER_GDN_CONVL2", "1"},
            {"SLENDER_EXP_MODE", "8"},
            {"SLENDER_DEQUANT_SIDE", "1"},
            {"SLENDER_PLE_COPY_STREAM", "1"},
            {"SLENDER_LFUSE", "1"},
            {"SLENDER_Q80_ROWS1", "1"},
            {"SLENDER_PREFILL_EQUAL", "1"},
        };
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"SLENDER_ADAPT_FETCH", "2"});
    } else if (mj == 12 && mn == 1) {
        // GB10 (NVIDIA DGX Spark, 48 SMs, unified memory): only what was measured on that part goes in.  New in 0.2.7.1, so
        // SLENDER_DEFAULTS=026 (the master switch of everything since 0.2.6) leaves the table out, like SLENDER_SM121_PERF=0.
        if (off("SLENDER_SM121_PERF") || defaults026) return t;
        t = {
            // the fused IQ prompt kernels.  IQ3_S, 64K context, fresh 4K/16K/32K prompts at T=0, 3 paired rounds against
            // the same tree without it: prompt 1.139 / 1.149 / 1.121, decode unchanged; 5 of 5 greedy answers byte-
            // identical with it on and off (docs/DGX_SPARK_LINUX.md; HANDOVER §6.2).  It rounds differently from MMQ,
            // so it is a default with an off switch, like the sm_86 table.
            {"SLENDER_PF_FUSED", "1"},
            // NVFP4 prompt MMQ with FP4 activations (W4A4), the Blackwell path the engine keeps opt-in.  On this part, the
            // NVFP4 pack measured prompt 1.106x at 4K and 1.229x at 16K against the default W4A8 MMQ, decode unchanged
            // (1.015x), and 24 of 24 greedy answers byte-identical with it on and off.  Opt-in upstream because it is only
            // checked on Blackwell; switched on here for the same reason as the row above, with the same off switch.
            {"SLENDER_PREFILL_NVFP4", "w4a4"},
            // the hyper-connection read's fused up projection + mix (gr_upmix).  Measured on IQ3_S against the unfused read:
            // decode 1.054x [1.007, 1.089], prompt unchanged, and 24 of 24 greedy answers byte-identical (the parity test
            // src/prefill/gr_upmix_parity.cu covers it upstream).  The HC read is ~13% of a decode round here, which is
            // why a fusion on it moves the number at all.
            {"SLENDER_HC_UPMIX", "1"},
            // Run the mixer's input-only QSA/GDN work on graph branches.  With the grouped experts' mode 8 selected,
            // fixed-work IQ3_S decode measured +6.68% paired median and +6.67% geometric mean over 8 balanced pairs
            // (AB +11.60%, BA +6.68%, identical 512-token output and verifier work).  The branch changes no arithmetic.
            {"SLENDER_SIDE_MIXER", "2"},
            // the cost-aware MTP window: pick the verify window from what a draft costs against what it has been paying.
            // Measured on IQ3_S: decode 1.047x [1.019, 1.079], prompt unchanged, 24 of 24 greedy answers byte-identical.
            // It only changes which drafts are attempted, and every draft is verified, so the answers cannot drift.
            {"SLENDER_SPEC_COST", "1"},
        };
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"SLENDER_ADAPT_FETCH", "2"});
    } else if (mj >= 9 || (mj == 8 && (mn == 0 || mn == 6 || mn == 7 || mn == 9))) {
        // First-class Ampere (sm_80 A100/CMP 170HX, sm_86 RTX 30/A4000/A6000, sm_87 Orin), Ada (sm_89 RTX 40),
        // Hopper (sm_90 H100/H200), and Blackwell DC (sm_100/sm_103 B200/B300):
        // 7 exact kernels (no ADAPT_NOWAIT / ADAPT_LAG so evict_sync doesn't fire and ADAPT_OVERLAP isn't blocked)
        // + 9 audited 0-ULP & fork-verified decode/prefill switches (verified safe for N=2048/2560, HC=4, LR=256/320, HV=32/48, C=8192/10240).
        const char* perf_env = (mj == 8 && mn == 0) ? "SLENDER_SM80_PERF"
                             : (mj == 8 && mn == 6) ? "SLENDER_SM86_PERF"
                             : (mj == 8 && mn == 7) ? "SLENDER_SM87_PERF"
                             : (mj == 8 && mn == 9) ? "SLENDER_SM89_PERF"
                             : (mj == 9)            ? "SLENDER_SM90_PERF"
                                                    : "SLENDER_SM100_PERF";
        if (off(perf_env)) return t;
        t = {
            {"SLENDER_CPU_IQ_ALL_EXACT1", "1"},
            {"SLENDER_SIDE_MIXER", "2"},
            {"SLENDER_ATTN_DAILY", "1"},
            {"SLENDER_GR_UP75", "1"},
            {"SLENDER_GU_SWIGLU", "1"},
            {"SLENDER_QSA_ROWS", "1"},
            {"SLENDER_B6_MMVQ_ROWS", "1"},
            {"SLENDER_SPEC_COST", "1"},
            {"SLENDER_GDN_SPLIT", "1"},
            {"SLENDER_FUSE_CONVAB", "1"},
            {"SLENDER_FUSE_WAIT", "2"},
            {"SLENDER_DF_PLE", "1"},
            {"SLENDER_QFUSE", "1"},
            {"SLENDER_HC_UPMIX", "1"},
            {"SLENDER_GDN_TC", "1"},
            {"SLENDER_GDN_CONVL2", "1"},
            {"SLENDER_EXP_MODE", "8"},
            {"SLENDER_DEQUANT_SIDE", "1"},
            {"SLENDER_PLE_COPY_STREAM", "1"},
            {"SLENDER_LFUSE", "1"},
            {"SLENDER_Q80_ROWS1", "1"},
        };
        if (!defaults026) {
            t.push_back({"SLENDER_PREFILL_EQUAL", "1"});
            if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"SLENDER_ADAPT_FETCH", "2"});
        }
    } else if (mj == 7 && mn == 5) {
        // Turing (sm_75: RTX 20 series / T4 / GTX 16xx):
        // 18 verified 0-ULP / bitwise / portable Turing speed switches (no sm_80+-only GDN_TC/HC_UPMIX,
        // keeps Turing's custom iq_kernels mode 4 + sm75_down_em by omitting SLENDER_EXP_MODE, all <= 64 KiB SMEM)
        // + PREFILL_EQUAL & ADAPT_FETCH=2 (<= 13 GiB VRAM, e.g. 8-11 GB RTX 2060-2080 Ti) when !defaults026.
        if (off("SLENDER_SM75_PERF")) return t;
        t = {
            {"SLENDER_CPU_IQ_ALL_EXACT1", "1"},
            {"SLENDER_SIDE_MIXER", "2"},
            {"SLENDER_ATTN_DAILY", "1"},
            {"SLENDER_GR_UP75", "1"},
            {"SLENDER_GU_SWIGLU", "1"},
            {"SLENDER_QSA_ROWS", "1"},
            {"SLENDER_B6_MMVQ_ROWS", "1"},
            {"SLENDER_SPEC_COST", "1"},
            {"SLENDER_GDN_SPLIT", "1"},
            {"SLENDER_FUSE_CONVAB", "1"},
            {"SLENDER_FUSE_WAIT", "2"},
            {"SLENDER_DF_PLE", "1"},
            {"SLENDER_QFUSE", "1"},
            {"SLENDER_GDN_CONVL2", "1"},
            {"SLENDER_DEQUANT_SIDE", "1"},
            {"SLENDER_PLE_COPY_STREAM", "1"},
            {"SLENDER_LFUSE", "1"},
            {"SLENDER_Q80_ROWS1", "1"},
        };
        if (!defaults026) {
            t.push_back({"SLENDER_PREFILL_EQUAL", "1"});
            if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"SLENDER_ADAPT_FETCH", "2"});
        }
    } else if (mj == 7 && mn == 0) {
        // Volta (sm_70: Tesla V100 16/32 GB, Titan V):
        // 19 verified bitwise / exact / portable Volta speed switches + PF_WMMA (FP16->FP32 Tensor Core grouped MoE
        // prefill, 112-125 TF vs 28 TOPS dp4a) + ADAPT_FETCH=2 on 16 GB cards (<= 17 GiB). No sm_80+-only GDN_TC/HC_UPMIX.
        if (off("SLENDER_SM70_PERF")) return t;
        t = {
            {"SLENDER_SIDE_MIXER", "2"},
            {"SLENDER_ATTN_DAILY", "1"},
            {"SLENDER_GR_UP75", "1"},
            {"SLENDER_GU_SWIGLU", "1"},
            {"SLENDER_QSA_ROWS", "1"},
            {"SLENDER_B6_MMVQ_ROWS", "1"},
            {"SLENDER_SPEC_COST", "1"},
            {"SLENDER_GDN_SPLIT", "1"},
            {"SLENDER_FUSE_CONVAB", "1"},
            {"SLENDER_FUSE_WAIT", "2"},
            {"SLENDER_DF_PLE", "1"},
            {"SLENDER_QFUSE", "1"},
            {"SLENDER_GDN_CONVL2", "1"},
            {"SLENDER_DEQUANT_SIDE", "1"},
            {"SLENDER_PLE_COPY_STREAM", "1"},
            {"SLENDER_LFUSE", "1"},
            {"SLENDER_EXP_MODE", "8"},
            {"SLENDER_SM70_TABLE", "1"},
            {"SLENDER_Q80_ROWS1", "1"},
        };
        if (!defaults026) {
            t.push_back({"SLENDER_PF_WMMA", "1"});
            if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"SLENDER_ADAPT_FETCH", "2"});
        }
    } else if (mj == 6 && mn == 1) {
        // Pascal (sm_61: P40 / 1080 Ti):
        // safe 0-ULP / fork-verified speed switches (no sm_80+-only GDN_TC).
        if (off("SLENDER_SM61_PERF")) return t;
        t = {
            {"SLENDER_SPEC_COST", "1"},
            {"SLENDER_GDN_SPLIT", "1"},
            {"SLENDER_FUSE_CONVAB", "1"},
            {"SLENDER_FUSE_WAIT", "2"},
            {"SLENDER_DF_PLE", "1"},
            {"SLENDER_QFUSE", "1"},
            {"SLENDER_GDN_CONVL2", "1"},
        };
    } else if (mj == 6 && mn == 0) {
        if (off("SLENDER_SM60_PERF")) return t;
        t = {
            // 148-nv, Tesla P100 (IQ3_XXS, default flags, 8 pairs): the stack +17.8% (8/8), identity gate IDENTICAL.
            {"SLENDER_ADAPT_NOWAIT", "1"},        // -10 points when removed (with ADAPT_LAG)
            {"SLENDER_ADAPT_LAG", "2"},
            {"SLENDER_SIDE_MIXER", "2"},          // -1.8
            {"SLENDER_FUSE_WAIT", "2"},           // -1.6
            {"SLENDER_B6_MMVQ_ROWS", "1"},        // -1.3
            {"SLENDER_FUSE_DECODE", "1"},         // -1.3
            {"SLENDER_GR_UP75", "1"},             // -1.2
        };
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor, uint64_t main_vram_bytes) {
    const int mj = slender::cc_major_of(major), mn = slender::cc_minor_of(minor);
    std::vector<std::string> set;
    bool fetch_set = false;
    for (const auto& kv : nv_default_env(major, minor, slender::qwen_defaults_026(), main_vram_bytes)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
        if (kv.first == "SLENDER_ADAPT_FETCH") fetch_set = true;
    }
    adapt_fetch_default_flag() = fetch_set;
    if (!set.empty()) {
        const bool sm60 = mj == 6 && mn == 0;
        const bool sm120 = mj == 12 && mn == 0;
        const bool sm121 = mj == 12 && mn == 1;
        const char* arch_label = (mj == 8 && mn == 0) ? "sm_80 (Ampere)"
                               : (mj == 8 && mn == 6) ? "sm_86 (Ampere)"
                               : (mj == 8 && mn == 7) ? "sm_87 (Orin)"
                               : (mj == 8 && mn == 9) ? "sm_89 (Ada)"
                               : (mj == 9)            ? "sm_90 (Hopper)"
                               : (mj == 10)           ? "sm_100 (Blackwell)"
                               : sm120                ? "sm_120 (Blackwell)"
                               : sm121                ? "sm_121 (GB10)"
                               : (mj >= 11)           ? "sm_100+ (Blackwell+)"
                               : (mj == 7 && mn == 5) ? "sm_75 (Turing)"
                               : (mj == 7 && mn == 0) ? "sm_70 (Volta)"
                               : (mj == 6 && mn == 1) ? "sm_61 (Pascal)"
                                                      : "sm_60 (Pascal)";
        if (!slender::env_verbose()) {
            std::fprintf(stderr, "slenderengine: %s tuned profile active (%zu optimizations; pass --verbose for details)\n",
                         arch_label, set.size());
        } else {
            const char* perf_env = (mj == 8 && mn == 0) ? "SLENDER_SM80_PERF"
                                 : (mj == 8 && mn == 6) ? "SLENDER_SM86_PERF"
                                 : (mj == 8 && mn == 7) ? "SLENDER_SM87_PERF"
                                 : (mj == 8 && mn == 9) ? "SLENDER_SM89_PERF"
                                 : (mj == 9)            ? "SLENDER_SM90_PERF"
                                 : sm120                ? "SLENDER_SM120_PERF"
                                 : sm121                ? "SLENDER_SM121_PERF"
                                 : (mj >= 10)           ? "SLENDER_SM100_PERF"
                                 : (mj == 7 && mn == 5) ? "SLENDER_SM75_PERF"
                                 : (mj == 7 && mn == 0) ? "SLENDER_SM70_PERF"
                                 : (mj == 6 && mn == 1) ? "SLENDER_SM61_PERF"
                                                        : "SLENDER_SM60_PERF";
            std::fprintf(stderr, "slenderengine: %s: %zu %sspeed switches on by default (%s=0 or SLENDER_NV_DEFAULTS=0 turns them off%s; explicit overrides kept%s): ",
                         arch_label,
                         set.size(), (sm60 && !fetch_set) ? "exact " : "",
                         perf_env,
                         (sm120 || sm121) ? ", as does SLENDER_DEFAULTS=026" : "",
                         fetch_set ? ((mj == 12 || (mj == 7 && mn == 0))
                                          ? "; ADAPT_FETCH on for <=16 GiB VRAM (use --deterministic or SLENDER_ADAPT_FETCH=0 for bit-exact text)"
                                          : "; ADAPT_FETCH on for <=13 GiB VRAM (use --deterministic or SLENDER_ADAPT_FETCH=0 for bit-exact text)")
                                   : "");
            for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
            std::fprintf(stderr, "\n");
        }
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor) {
    return nv_kq_default_env(min_major, min_minor, slender::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (defaults026) return t;
    const int cc = slender::cc_major_of(min_major) * 10 + slender::cc_minor_of(min_minor);
    if (cc < 75) return t;   // Volta / Pascal: keep the FP16 prompt path
    const char* sw = std::getenv("SLENDER_NV_KQ_DEFAULT");
    if (sw != nullptr && sw[0] == '0') return t;
    if (!kNvKqDefaultOn && !(sw != nullptr && sw[0] == '1')) return t;
    t.push_back({"SLENDER_MMQ_KQ", "1"});
    return t;
}

std::vector<std::string> apply_nv_kq_default(int min_major, int min_minor) {
    std::vector<std::string> set;
    for (const auto& kv : nv_kq_default_env(min_major, min_minor)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (!set.empty() && slender::env_verbose())   // the engine says nothing more on a pack without K-quant experts: the variable is never read there
        std::fprintf(stderr, "slenderengine: K-quant expert prompt path using MMQ kernels "
                             "(SLENDER_MMQ_KQ=0 or SLENDER_NV_KQ_DEFAULT=0 turns it off)\n");
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    const int mj = slender::cc_major_of(major), mn = slender::cc_minor_of(minor);
    // sm_86 only: the P100 (sm_60) gained 4-16% on JSON/code/chat/tool calls but lost 3% on the 4K agent transcript (5/5 pairs), so there it stays opt-in
    // Owner round 9 (2026-10-22): on the z440 A4000s the 5-pair A/B against 0.2.2 was 0.995 (code 0.996, json 1.019, tool 0.973,
    // agent 0.991) and the 3060 was length-confounded, so the earlier +9..17% did not reproduce: opt-in (SLENDER_SPEC_ADAPT_SM86=1)
    // until a clean A/B shows it.
    const bool sm86 = mj == 8 && mn == 6;
    if (!sm86) return;
    if (const char* v = std::getenv("SLENDER_SPEC_ADAPT_SM86"); v == nullptr || v[0] != '1') return;
    if (off("SLENDER_SM86_PERF")) return;
    const std::pair<const char*, const char*> kv[2] = {{"SLENDER_SPEC_ADAPT_EVERY", "2"}, {"SLENDER_SPEC_ADAPT_WARM", "200"}};
    for (const auto& p : kv) {
        if (std::getenv(p.first) != nullptr) continue;
#if defined(_WIN32)
        _putenv_s(p.first, p.second);
#else
        setenv(p.first, p.second, 0);
#endif
    }
}

}  // namespace slender::core

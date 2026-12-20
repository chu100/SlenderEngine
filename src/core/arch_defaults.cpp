// src/core/arch_defaults.cpp - see include/slender/core/arch_defaults.hpp.
#include "slender/core/arch_defaults.hpp"
#include "slender/core/defaults_026.hpp"
#include "slender/core/amd_community.hpp"
#include "slender/core/gfx12_extra.hpp"

#include "slender/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace slender::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    return arch_default_env(gcn_arch, slender::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026) {
#if defined(_WIN32)
    return arch_default_env(gcn_arch, defaults026, true);
#else
    return arch_default_env(gcn_arch, defaults026, false);
#endif
}

namespace {
inline bool gfx_arch_is_gfx11_discrete(const char* gcn_arch) {
    return slender::kernels::gfx_arch_is(gcn_arch, "gfx1100") ||
           slender::kernels::gfx_arch_is(gcn_arch, "gfx1101") ||
           slender::kernels::gfx_arch_is(gcn_arch, "gfx1102");
}
inline bool gfx_arch_is_gfx110x(const char* gcn_arch) {
    return gfx_arch_is_gfx11_discrete(gcn_arch) || slender::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}
}  // namespace

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (slender::kernels::gfx_arch_is_gfx103(gcn_arch)) {
        // gfx1030 / gfx1031 / gfx1032 (RDNA2): 100% lossless wave32 speed defaults with 8 GB VRAM safety guard
        // (no SLENDER_Q8_PACKED=1 which costs ~1.28 GiB VRAM and halves the expert cache on 8 GB cards;
        // no lossy SLENDER_MMQ_KQ=1 [KL 0.031], no SLENDER_HIP_PROMPT_F16=1, and SLENDER_SELECT_SIMT=0 to
        // prevent lossy community simt2 [KL 0.0256] from being auto-forced while preserving explicit user overrides).
        const char* off103 = std::getenv("SLENDER_GFX103_DEFAULTS");
        if (off103 != nullptr && off103[0] == '0') return t;
        if (defaults026) return t;
        t = {
            {"SLENDER_KQ_SPLIT", "1"},
            {"SLENDER_GU_SWIGLU", "1"},
            {"SLENDER_GDN_HEAD", "1"},
            {"SLENDER_GDN_PP", "2"},
            {"SLENDER_GDN_CONVL2", "1"},
            {"SLENDER_GDN_NOY", "1"},
            {"SLENDER_GDN_SPLIT", "1"},
            {"SLENDER_CVEC_FUSE", "1"},
            {"SLENDER_ATTN_LANECELL", "1"},
            {"SLENDER_ATTN_MERGE_V2", "1"},
            {"SLENDER_TSUM", "1"},
            {"SLENDER_LFUSE", "1"},
            {"SLENDER_QFUSE", "1"},
            {"SLENDER_MMVF_ROWS", "1"},
            {"SLENDER_ADAPT_FETCH", "2"},
            {"SLENDER_Q6_PACKED", "1"},
            {"SLENDER_ONE_TOKEN_COMMIT", "1"},
            {"SLENDER_FUSE_WAIT", "1"},
            {"SLENDER_FUSE_HITS", "1"},
            {"SLENDER_SMALL_UNR", "3"},
            {"SLENDER_GR_Q32_G", "2"},
            {"SLENDER_GR_Q8_PFS", "1"},
            {"SLENDER_HEAD_MIX_MULTI", "1"},
            {"SLENDER_SELECT_SIMT", "0"},
        };
        return t;
    }
    if (gfx_arch_is_gfx11_discrete(gcn_arch)) {
        // gfx1100 / gfx1101 / gfx1102 (discrete RDNA3: RX 7900 XTX/XT/GRE, RX 7800/7700 XT, RX 7600/XT):
        // Complete 100% lossless wave32 prompt + decode defaults (8 GB RX 7600 VRAM-safe: no SLENDER_Q8_PACKED;
        // no cross-stream SLENDER_SH_STREAM fork; zero lossy MMQ/WMMA/FP16 prompt overrides).
        const char* off110 = std::getenv("SLENDER_GFX110_DEFAULTS");
        if (off110 != nullptr && off110[0] == '0') return t;
        if (defaults026) return t;
        t = {
            // prompt (100% lossless)
            {"SLENDER_GDN_HEAD", "1"},
            {"SLENDER_GDN_PP", "2"},
            {"SLENDER_GDN_CONVL2", "1"},
            {"SLENDER_GDN_NOY", "1"},
            {"SLENDER_CVEC_FUSE", "1"},
            {"SLENDER_TOPK_REG_MIN_BLOCKS", "4096"},
            // decode (100% lossless wave32)
            {"SLENDER_KQ_SPLIT", "1"},
            {"SLENDER_GU_SWIGLU", "1"},
            {"SLENDER_GDN_SPLIT", "1"},
            {"SLENDER_ATTN_LANECELL", "1"},
            {"SLENDER_ATTN_MERGE_V2", "1"},
            {"SLENDER_TSUM", "1"},
            {"SLENDER_EXPDEC", "1"},
            {"SLENDER_LFUSE", "1"},
            {"SLENDER_QFUSE", "1"},
            {"SLENDER_MMVF_ROWS", "1"},
            {"SLENDER_ADAPT_FETCH", "2"},
            {"SLENDER_Q6_PACKED", "1"},
            {"SLENDER_ONE_TOKEN_COMMIT", "1"},
            {"SLENDER_FUSE_WAIT", "1"},
            {"SLENDER_FUSE_HITS", "1"},
            {"SLENDER_SMALL_UNR", "3"},
            {"SLENDER_GR_Q32_G", "2"},
            {"SLENDER_GR_Q8_PFS", "1"},
            {"SLENDER_HEAD_MIX_MULTI", "1"},
        };
        return t;
    }
    if (slender::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        // gfx1200 / gfx1201 (discrete RDNA4: RX 9060/XT, RX 9070/XT, R9700):
        // Complete 100% lossless wave32 prompt + decode defaults (8 GB RX 9060 VRAM-safe: no SLENDER_Q8_PACKED;
        // no cross-stream SLENDER_SH_STREAM fork; no SLENDER_HCD_EXACT; zero lossy MMQ_KQ / SELECT_WMMA defaults).
        // Under SLENDER_DEFAULTS=026, returns v0.2.6's 5-switch prompt half only.
        const char* off12 = std::getenv("SLENDER_GFX12_DEFAULTS");
        if (off12 != nullptr && off12[0] == '0') return t;
        t = {
            {"SLENDER_GDN_HEAD", "1"},
            {"SLENDER_GDN_PP", "2"},
            {"SLENDER_GDN_CONVL2", "1"},
            {"SLENDER_GDN_NOY", "1"},
            {"SLENDER_CVEC_FUSE", "1"},
        };
        if (defaults026) return t;   // SLENDER_DEFAULTS=026: v0.2.6's table, the prompt half only
        t.push_back({"SLENDER_TOPK_REG_MIN_BLOCKS", "4096"});
        t.push_back({"SLENDER_KQ_SPLIT", "1"});
        t.push_back({"SLENDER_GU_SWIGLU", "1"});
        t.push_back({"SLENDER_GDN_SPLIT", "1"});
        t.push_back({"SLENDER_ATTN_LANECELL", "1"});
        t.push_back({"SLENDER_ATTN_MERGE_V2", "1"});
        t.push_back({"SLENDER_TSUM", "1"});
        t.push_back({"SLENDER_EXPDEC", "1"});
        t.push_back({"SLENDER_LFUSE", "1"});
        t.push_back({"SLENDER_QFUSE", "1"});
        t.push_back({"SLENDER_MMVF_ROWS", "1"});
        t.push_back({"SLENDER_ADAPT_FETCH", "2"});
        t.push_back({"SLENDER_Q6_PACKED", "1"});
        t.push_back({"SLENDER_ONE_TOKEN_COMMIT", "1"});
        t.push_back({"SLENDER_FUSE_WAIT", "1"});
        t.push_back({"SLENDER_FUSE_HITS", "1"});
        t.push_back({"SLENDER_SMALL_UNR", "3"});
        t.push_back({"SLENDER_GR_Q32_G", "2"});
        t.push_back({"SLENDER_GR_Q8_PFS", "1"});
        t.push_back({"SLENDER_HEAD_MIX_MULTI", "1"});
        return t;
    }
    if (!slender::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("SLENDER_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    // Exact (bitwise) on Aurora, each with its measured gain in aurora_s23.md:
    t = {
        // prompt
        {"SLENDER_GDN_HEAD", "1"},        // the GDN recurrence, four lanes a column + the grid-stride norm (S23)
        {"SLENDER_GDN_PP", "2"},          //   two columns per lane: 64K prompt +2.9% (stream A, round 2)
        {"SLENDER_GDN_CONVL2", "1"},      // conv + q/k L2 norm in one kernel: 64K -0.3 s (stream A)
        {"SLENDER_GDN_NOY", "1"},         // no dead FP32 store of the norm (stream A)
        {"SLENDER_CVEC_FUSE", "1"},       // a steered layer's write, control vector and next norm in one pass (S23)
        {"SLENDER_HCD_EXACT", "1"},       // the HC down GEMM in hipBLASLt solution 1176's k order: 64K +1.8% (stream S)
        {"SLENDER_PF_PAD", "1"},          // padded GEMM row strides (acts with SLENDER_PF_GEMM; inert without it) (S23)
        {"SLENDER_TOPK_REG_MIN_BLOCKS", "4096"},   // the register top-k from 16K cells, not 28K: same ids; per 2,048 queries the ref takes 1.0 / 2.4 / 3.9 ms at 16K / 20K / 24K cells, the scan 0.87 / 0.93 / 1.00
        // decode
        {"SLENDER_Q8_PACKED", "1"},       // the packed Q8_0 decode layout: +2.3% (S26)
        {"SLENDER_Q6_PACKED", "1"},       // the packed Q6_K heads (S26)
        {"SLENDER_MMVF_ROWS", "1"},       // bf16 multi-row GEMV, 4 rows per block (S25)
        {"SLENDER_ATTN_LANECELL", "1"},   // decode attention scores, one cell per thread (S25)
        {"SLENDER_EXPERT_V2", "1"},       // the grouped decode experts, IQ3_S gate/up + IQ4_NL down (S26)
        {"SLENDER_TSUM", "1"},            // several warp sums as one transposed butterfly (S26)
        {"SLENDER_LFUSE", "1"},           // fewer launches around the shared expert and the KV append (S26)
        {"SLENDER_GDN_SPLIT", "1"},       // the GDN step over 4 blocks per head (S25/S26)
        {"SLENDER_QFUSE", "1"},           // activation q8_1 images written by their producers (S26)
        {"SLENDER_PLE_BATCH", "1"},       // the verify window's PLE key / value projections at once (S25)
        {"SLENDER_SH_STREAM", "1"},       // the shared expert on its own stream: decode +1.8% / +6.7% (UD-Q4_K_XL) (140-m)
    };
    // 0.2.7: Windows gfx1151 leaves the shared-expert fork off (the HIP default).  Interleaved A/B on a Strix Halo Windows PC (Qwen
    // IQ3_S, engine 0.1.51, 9 chat answers each, 4K prompt): decode 43.9 / 43.6 / 43.2 tok/s with it, 48.3 / 46.0 / 46.6 without
    // (+6.9% median), prompts unchanged, the token ids identical either way (docs/STRIX_HALO_WINDOWS.md).  Linux gfx1151 keeps the
    // fork on until it is measured there.  SLENDER_SH_STREAM=1 turns it back on; SLENDER_DEFAULTS=026 keeps v0.2.6's table.
    if (windows && !defaults026) {
        for (auto it = t.begin(); it != t.end(); ++it) {
            if (it->first == "SLENDER_SH_STREAM") { t.erase(it); break; }
        }
    }
    return t;
}

bool gfx12_prefill_share_default(const char* gcn_arch, bool defaults026) {
    if (defaults026 || !slender::kernels::gfx_arch_is_gfx12(gcn_arch)) return false;
    const char* off12 = std::getenv("SLENDER_GFX12_DEFAULTS");
    return !(off12 != nullptr && off12[0] == '0');
}

bool gfx12_prefill_share_default(const char* gcn_arch) {
    return gfx12_prefill_share_default(gcn_arch, slender::qwen_defaults_026());
}

bool igpu_prompt_defaults_arch(const char* gcn_arch) {
    return slender::kernels::gfx_arch_is(gcn_arch, "gfx1103") || slender::kernels::gfx_arch_is(gcn_arch, "gfx1150") ||
           slender::kernels::gfx_arch_is(gcn_arch, "gfx1151");
}

bool igpu_prompt_set_enabled(const char* gcn_arch, bool windows) {
    const char* off = std::getenv("SLENDER_IGPU_DEFAULTS");
    if (off != nullptr && off[0] == '0') return false;
    const char* e = std::getenv("SLENDER_IGPU_PROMPT_SET");
    if (e != nullptr && e[0] == '1') return true;
    if (e != nullptr && e[0] == '0') return false;
    // 0.2.8: Strix Halo (gfx1151) gets the matrix-core prompt set on Windows by default.  Measured on the strix box
    // (Qwen3.8-Flash-Next IQ3_S, engine 0.1.52, ids prompts of 4,095 / 8,191 tokens, interleaved pairs, one engine at a
    // time): 4K 690 -> 1,090 and 8K 785 -> 1,183 on the f-024-strix-pp branch (0.2.3 engine, the same switches as
    // environment variables), i.e. x1.58 / x1.51; the first-token KL against the accepted HC_Q8 bar was 0.0088 mean
    // (0.0228 allowed), top-1 the same on every prompt.  Linux gfx1151 stays opt-in until it is measured there; gfx1103
    // keeps its own rule below.
    if (windows && slender::kernels::gfx_arch_is(gcn_arch, "gfx1151")) return true;
    return kIgpuPromptSetDefaultOn && !windows && slender::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on) {
    if (!integrated) return false;
    const char* reg = std::getenv("SLENDER_UMA_REGISTER");
    if (reg != nullptr && reg[0] == '1') return false;
    // 0.2.1.2: a Strix Halo (gfx1151) on Windows.  Registering the 47 GiB arena with the driver took ALL the free VRAM (91 GiB before,
    // 0 after; BIOS carve-out 64 GB + 32 GB shared): the expert cache got 0 slots and the engine exited ("the embedding buffer
    // failed"), 3 of 3 starts (notes-022-strix.md).  Unregistered, the arena is held by the working-set lock and the cache gets
    // 24,576 slots.  Independent of `on` (that is the 780M's opt-in).  SLENDER_ARENA_PIN_GIB=N / 0 still registers it.
    if (windows) return slender::kernels::gfx_arch_is(gcn_arch, "gfx1151");
    return on && slender::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

std::vector<std::pair<std::string, std::string>> igpu_default_env(const char* gcn_arch, bool integrated) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!integrated || !igpu_prompt_defaults_arch(gcn_arch)) return t;
#if defined(_WIN32)
    const bool win = true;
#else
    const bool win = false;
#endif
    if (!igpu_prompt_set_enabled(gcn_arch, win)) return t;
    // Measured on a Radeon 780M (gfx1103, P2006, Q2_0, notes-153-igpu.md / notes-148-amd.md): prompts 109.5 -> 214.7 tok/s
    // with the first four, 233 with HC_UPMIX, decode unchanged.  Dense projections are 63% of a prompt's GPU time there.
    t = {
        {"SLENDER_HIP_WMMA", "1"},      // the prompt attention on matrix cores
        {"SLENDER_PF_GEMM", "1"},       // the prompt's FP16 projections on the 128 x 256 WMMA GEMM
        {"SLENDER_PA_FAST", "1"},       // the prompt attention with single FP16 q and p
        {"SLENDER_SELECT_WMMA", "1"},   // the block scorer on matrix cores
        {"SLENDER_HC_UPMIX", "1"},      // the hyper-connection up projection with its epilogue
    };
    // gfx1151 (Strix Halo) on Windows: SELECT_WMMA is in since 0.2.9 (x1.008 at 8K, x1.037 at 32K, x1.077 at 64K), and PF_FUSED (the
    // fused int8 gate/up prompt experts, #136) measured x1.12 there and joins the set.  The 780M and the 890M keep the
    // table above exactly as measured on them.
    if (win && slender::kernels::gfx_arch_is(gcn_arch, "gfx1151")) {
        t = {
            {"SLENDER_HIP_WMMA", "1"},
            {"SLENDER_PF_GEMM", "1"},
            {"SLENDER_PA_FAST", "1"},
            {"SLENDER_HC_UPMIX", "1"},
            {"SLENDER_PF_FUSED", "1"},
            {"SLENDER_SELECT_WMMA", "1"},   // 0.2.9: the block scorer on matrix cores; not bitwise (about 10 of 2,051 selected cells flip at the cutoff
                                           // for queries past ~5K tokens), x1.008 at 8K, x1.037 at 32K, x1.077 at 64K (STRIX-Q-RESULTS.md)
            // 0.2.9 (owner, 10-30: a consistent Strix Halo speed gain goes on by default): the prompt experts of every covered
            // format on the F16 matrix-core kernels (the Q8_0 down layers of the Unsloth files included).  Windows gfx1151,
            // interleaved x3, same 16 greedy ids: IQ3_S 4K 1,187 -> 1,296 and 8K 1,285 -> 1,399 tok/s (x1.09), UD-IQ4_XS 4K 1,119 ->
            // 1,221 and 8K 1,180 -> 1,270; decode unchanged.  The rounding differs from the int8 kernels (KL is information only).
            {"SLENDER_PF_F16", "1"},
        };
    }
    return t;
}

static void set_default(const std::pair<std::string, std::string>& kv) {
#if defined(_WIN32)
    _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
    setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
}

std::vector<std::pair<std::string, std::string>> parallel_default_env(const char* gcn_arch, bool windows, int batch_slots) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!windows || batch_slots < 2 || !slender::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("SLENDER_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    t = {
        {"SLENDER_CKPT_POOL", "1"},
        {"SLENDER_CKPT_POOL_READY", "4"},
        {"SLENDER_SLOT_CKPT_MOVE", "1"},
        {"SLENDER_SLOT_COPY_DIRECT", "1"},
        {"SLENDER_SLOT_COPY_BATCHSYNC", "1"},
        {"SLENDER_BATCH_GDN_GROUPS", "1"},
        {"SLENDER_BATCH_ATTN_ROWS", "1"},
        {"SLENDER_BATCH_SELF_COMMIT", "1"},
        {"SLENDER_QSA_SLOTS", "1"},
    };
    return t;
}

std::vector<std::pair<std::string, std::string>> launch_default_env(const char* gcn_arch, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!windows) return t;
    // Pillar A09: Enable persistent helper-thread graph launch on Windows WDDM across all
    // RDNA2 (gfx103x), RDNA3 (gfx110x), RDNA3.5 (gfx1151), and RDNA4 (gfx120x) GPUs so
    // blocking WDDM hipGraphLaunch never stalls CPU doorbell service.
    const char* off_var = nullptr;
    if (slender::kernels::gfx_arch_is_gfx103(gcn_arch)) {
        off_var = "SLENDER_GFX103_DEFAULTS";
    } else if (gfx_arch_is_gfx110x(gcn_arch)) {
        off_var = "SLENDER_GFX110_DEFAULTS";
    } else if (slender::kernels::gfx_arch_is_gfx1151(gcn_arch)) {
        off_var = "SLENDER_GFX1151_DEFAULTS";
    } else if (slender::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        off_var = "SLENDER_GFX12_DEFAULTS";
    } else {
        return t;
    }
    const char* off = std::getenv(off_var);
    if (off != nullptr && off[0] == '0') return t;
    t = {{"SLENDER_VERIFY_ASYNC_LAUNCH", "1"}};
    return t;
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated, int batch_slots) {
    std::vector<std::string> set;
    // the community-made gfx1010 / gfx1030 changes (amd_community.hpp): one line, and only on those two cards
    if (const std::string note = slender::amd_community::startup_line(gcn_arch); !note.empty())
        std::fprintf(stderr, "%s\n", note.c_str());
    for (const auto& kv : arch_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        set_default(kv);
        set.push_back(kv.first);
    }
    {   // gfx12 extras kept apart from the table (gfx12_extra.hpp); not counted in the returned list.
        // Pillar A09 lossless mandate: value-changing gfx12 switches (SLENDER_MMQ_KQ=1, SLENDER_SELECT_WMMA=1)
        // are NOT auto-enabled by default; users may opt in explicitly via environment variables.
        std::vector<std::string> extra;
        for (const auto& kv : gfx12_exact_extra_env(gcn_arch)) {
            if (std::getenv(kv.first.c_str()) != nullptr) continue;
            set_default(kv);
            extra.push_back(kv.first);
        }
        if (!extra.empty()) {
            std::fprintf(stderr, "slenderengine: gfx12 (RDNA4): exact extra switches on by default (SLENDER_GFX12_DEFAULTS=0 turns them off; a switch you set is kept): ");
            for (size_t i = 0; i < extra.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", extra[i].c_str() + 7);
            std::fprintf(stderr, "\n");
        }
    }
    if (!set.empty()) {
        const bool g103 = slender::kernels::gfx_arch_is_gfx103(gcn_arch);
        const bool g110 = gfx_arch_is_gfx11_discrete(gcn_arch);
        const bool g12 = slender::kernels::gfx_arch_is_gfx12(gcn_arch);
        const char* arch_label = g103 ? "gfx103 (RDNA2)" : (g110 ? "gfx110 (RDNA3)" : (g12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)"));
        const char* off_name = g103 ? "SLENDER_GFX103_DEFAULTS" : (g110 ? "SLENDER_GFX110_DEFAULTS" : (g12 ? "SLENDER_GFX12_DEFAULTS" : "SLENDER_GFX1151_DEFAULTS"));
        std::fprintf(stderr, "slenderengine: %s: %zu lossless speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     arch_label, set.size(), off_name);
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    std::vector<std::string> igpu;
    for (const auto& kv : igpu_default_env(gcn_arch, integrated)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        igpu.push_back(kv.first);
    }
    if (!igpu.empty()) {
        std::fprintf(stderr, "slenderengine: integrated GPU (%s): the matrix-core prompt set is on (1.6x to 2x faster prompts on a "
                             "Radeon 780M, the answers differ in the last bits): ", gcn_arch);
        for (size_t i = 0; i < igpu.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", igpu[i].c_str() + 7);
        std::fprintf(stderr, ".  Turn one off with NAME=0 (for example SLENDER_HC_UPMIX=0), all of them with SLENDER_IGPU_PROMPT_SET=0");
#if defined(_WIN32)
        std::fprintf(stderr, ".  Not yet tested on Windows");
#endif
        std::fprintf(stderr, "\n");
        set.insert(set.end(), igpu.begin(), igpu.end());
    }
    std::vector<std::string> par;
#if defined(_WIN32)
    const bool win_host = true;
#else
    const bool win_host = false;
#endif
    for (const auto& kv : parallel_default_env(gcn_arch, win_host, batch_slots)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        par.push_back(kv.first);
    }
    if (!par.empty()) {
        std::fprintf(stderr, "slenderengine: gfx1151 (Strix Halo): the exact parallel-request switches are on for %d batch slots (SLENDER_GFX1151_DEFAULTS=0 turns them off; a switch you set is kept): ", batch_slots);
        for (size_t i = 0; i < par.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", par[i].c_str() + 7);
        std::fprintf(stderr, "\n");
        set.insert(set.end(), par.begin(), par.end());
    }
    std::vector<std::string> lau;
    for (const auto& kv : launch_default_env(gcn_arch, win_host)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        lau.push_back(kv.first);
    }
    if (!lau.empty()) {
        const bool g103 = slender::kernels::gfx_arch_is_gfx103(gcn_arch);
        const bool g110 = gfx_arch_is_gfx110x(gcn_arch);
        const bool g12 = slender::kernels::gfx_arch_is_gfx12(gcn_arch);
        const char* arch_label = g103 ? "gfx103 (RDNA2)" : (g110 ? "gfx110 (RDNA3)" : (g12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)"));
        const char* off_name = g103 ? "SLENDER_GFX103_DEFAULTS" : (g110 ? "SLENDER_GFX110_DEFAULTS" : (g12 ? "SLENDER_GFX12_DEFAULTS" : "SLENDER_GFX1151_DEFAULTS"));
        std::fprintf(stderr, "slenderengine: %s: the verify window's graph is launched from a persistent helper thread (the main thread serves the doorbells meanwhile; %s=0 or SLENDER_VERIFY_ASYNC_LAUNCH=0 turns it off)\n",
                     arch_label, off_name);
        set.insert(set.end(), lau.begin(), lau.end());
    }
    return set;
}

}  // namespace slender::core

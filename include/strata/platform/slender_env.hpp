#pragma once
// SlenderEngine runtime environment helper:
//   - Accepts SLENDER_<NAME> as the canonical public env var prefix, with transparent
//     backwards-compatible fallback to legacy STRATA_<NAME>.
//   - propagate_slender_env() mirrors any user-set SLENDER_* variable to STRATA_* once at
//     startup so internal engine/kernel lookups honor SLENDER_* everywhere (SLENDER_* wins).
//   - env_verbose() / set_verbose() gates verbose internal tuning logs behind --verbose or
//     SLENDER_VERBOSE=1 so normal startup output stays clean and free of internal knob noise.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
// NOMINMAX: windows.h otherwise defines min/max as macros, breaking
// std::numeric_limits<T>::max() here and in every TU that includes this header.
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
extern "C" char** environ;
#endif

namespace slender {

inline std::atomic<int>& verbose_state() {
    static std::atomic<int> st{-1};   // -1 = uninitialized, 0 = quiet, 1 = verbose
    return st;
}

inline void env_set_raw(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

inline void set_verbose(bool on) {
    verbose_state().store(on ? 1 : 0, std::memory_order_release);
    env_set_raw("SLENDER_VERBOSE", on ? "1" : "0");
}

inline bool env_truthy(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0 &&
           std::strcmp(v, "OFF") != 0;
}

inline const char* env_get(const char* suffix) {
    if (suffix == nullptr || suffix[0] == '\0') return nullptr;
    std::string k = std::string("SLENDER_") + suffix;
    if (const char* v = std::getenv(k.c_str()); v != nullptr && v[0] != '\0') return v;
    k = std::string("STRATA_") + suffix;
    if (const char* v = std::getenv(k.c_str()); v != nullptr && v[0] != '\0') return v;
    return nullptr;
}

inline bool env_verbose() {
    int st = verbose_state().load(std::memory_order_acquire);
    if (st >= 0) return st != 0;
    const bool v = env_truthy(env_get("VERBOSE"));
    verbose_state().store(v ? 1 : 0, std::memory_order_release);
    return v;
}

// Mirror every SLENDER_<X>=<V> in the process environment to STRATA_<X>=<V> (SLENDER_* wins).
// Call once at process startup before defaults or kernels read std::getenv().
inline void propagate_slender_env() {
    constexpr const char* kPrefix = "SLENDER_";
    constexpr size_t kPrefixLen = 8;
    std::vector<std::pair<std::string, std::string>> pairs;
#if defined(_WIN32)
    LPCH env_block = GetEnvironmentStringsA();
    if (env_block != nullptr) {
        for (const char* p = env_block; *p != '\0'; p += std::strlen(p) + 1) {
            if (std::strncmp(p, kPrefix, kPrefixLen) == 0) {
                const char* eq = std::strchr(p, '=');
                if (eq != nullptr && eq > p + kPrefixLen) {
                    pairs.emplace_back(std::string(p + kPrefixLen, (size_t) (eq - (p + kPrefixLen))),
                                       std::string(eq + 1));
                }
            }
        }
        FreeEnvironmentStringsA(env_block);
    }
#else
    if (environ != nullptr) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            const char* p = *ep;
            if (std::strncmp(p, kPrefix, kPrefixLen) == 0) {
                const char* eq = std::strchr(p, '=');
                if (eq != nullptr && eq > p + kPrefixLen) {
                    pairs.emplace_back(std::string(p + kPrefixLen, (size_t) (eq - (p + kPrefixLen))),
                                       std::string(eq + 1));
                }
            }
        }
    }
#endif
    for (const auto& kv : pairs) {
        if (kv.first == "VERBOSE") {
            set_verbose(env_truthy(kv.second.c_str()));
            continue;
        }
        env_set_raw((std::string("STRATA_") + kv.first).c_str(), kv.second.c_str());
    }
}

// Canonical registry of public SLENDER_* environment variables (with full literal names for grep/tooling
// and `--help-env`). Legacy STRATA_* aliases remain accepted transparently via env_get() / propagate_slender_env().
struct EnvSpec {
    const char* name;         ///< Full literal "SLENDER_<NAME>"
    const char* default_val;  ///< Default behavior / value
    const char* scope;        ///< Subsystem: decode | prefill | memory | dflash2 | split | diag
    bool lossy;               ///< true if enabling may alter logits (>0 ULP vs FP32/BF16 reference)
    const char* desc;         ///< Short description
};

inline constexpr EnvSpec kPublicEnvVars[] = {
    {"SLENDER_VERBOSE",               "0",      "diag",    false, "Print detailed architecture tuning switches and internal diagnostics (same as --verbose)"},
    {"SLENDER_DETERMINISTIC",         "0",      "diag",    false, "Disable async/adaptive heuristics and split-K atomics for bit-exact repeatability (same as --deterministic)"},
    {"SLENDER_FORK_DEFAULTS",         "1",      "diag",    false, "Apply fork default CUDA/WDDM pack tuning switches (0 restores legacy defaults)"},
    {"SLENDER_DF2_OVERLAP",           "1",      "dflash2", false, "Overlap DFlash2 context ingest with target verify tail and LM head on CUDA (0 opts out)"},
    {"SLENDER_DF2_OVERLAP_POINT",     "last",   "dflash2", false, "Taps-event overlap handoff point: last (after last tapped layer) or head (before LM head)"},
    {"SLENDER_DF2_SCREEN_PAR",        "1",      "dflash2", false, "Parallel 2-bit Q8_0 vocabulary screener for DFlash2 draft head (0 opts out)"},
    {"SLENDER_DF2_SCREEN_VOCAB",      "0",      "dflash2", false, "Compact prefix vocabulary size for 2-bit DFlash2 screener when no draft_vocab.bin is present (e.g. 65536)"},
    {"SLENDER_DF2_DYNAMIC_VOCAB",     "1",      "dflash2", false, "Dynamically admit prompt/output OOV tokens into compact DFlash2 screened vocabulary"},
    {"SLENDER_DF2_RING_LOG",          "auto",   "dflash2", false, "DFlash2 host ring log for multi-turn KV replay (auto: 1 in --serve, 0 in CLI)"},
    {"SLENDER_DF2_TAP",               "auto",   "dflash2", false, "DFlash2 tap style override: output or block-input (auto selects by architecture)"},
    {"SLENDER_DF2_CONF",              "auto",   "dflash2", false, "DFlash2 cumulative confidence cutoff for spec >= 5 (auto: 0.16 on N=2048, 0.35 on N=2560; 0 disables)"},
    {"SLENDER_DF2_SHADOW_SKIP",       "8",      "dflash2", false, "Defer DFlash2 draft when ShadowSam match >= N tokens (0 disables; <0 JSON-only at -N)"},
    {"SLENDER_SUFFIX_V3",             "1",      "decode",  false, "SuffixDrafter v3: reverse-chunked ShadowSam, [cursor,+512] proximity re-lock, line-number stripping, <think> shadow, prose SilenceTracker (0 opts out)"},
    {"SLENDER_SUFFIX_SHADOW",         "1",      "decode",  false, "Lazy JSON/diff/line-number/<think> ShadowSam proposers using PackBpeCodec (0 opts out)"},
    {"SLENDER_QSA_RESOLVE_OVERLAP",   "1",      "decode",  false, "Overlap QSA streamed-KV host-to-VRAM resolve with prior layer compute on CUDA (0 opts out)"},
    {"SLENDER_QSA_SHARED_KV",         "1",      "decode",  false, "Shared-KV multi-query QSA decode attention on CUDA (0 opts out)"},
    {"SLENDER_QSA_MTP_SHARE",         "1",      "decode",  true,  "Share row 0 QSA top-k KV selection across speculative verify window rows (0 opts out for exact per-row top-k)"},
    {"SLENDER_TOPK_SPLIT_MIN_BLOCKS", "auto",   "decode",  false, "Minimum KV block count to engage multi-CTA split QSA top-k selection"},
    {"SLENDER_HC_V2",                 "1",      "decode",  false, "Fused v2 hyper-connection GEMV on sm_80+ CUDA (0 opts out)"},
    {"SLENDER_GR_DOWN_NOSPILL",       "1",      "decode",  false, "Spill-free Q8_0 HC-down kernel (STACK:0 LOCAL:0 across T=1..8 on CUDA; 0 opts out)"},
    {"SLENDER_HC_Q8_UP_FAST",         "auto",   "decode",  false, "Fast PDL + cp.async INT8 TC Q8_0 HC-up kernel (1=sm_90+ DSM cluster, 2=no cluster on sm_80..89, 0=off; 0-ULP exact vs TC up)"},
    {"SLENDER_DENSE_I8_TC",           "0",      "decode",  false, "Opt-in INT8 Tensor Core dense decode (+8.4% decode boost at T>=3 on sm_80+ CUDA; non-bitwise vs T=1; 1 enables)"},
    {"SLENDER_HC_Q8",                 "auto",   "memory",  true,  "Store hyper-connection projections as Q8_0 on <=16 GB GPUs to save ~335 MiB VRAM (0 keeps BF16)"},
    {"SLENDER_IDX_FP16",              "auto",   "memory",  true,  "Store QSA pooled indexer keys as FP16 on <=6 GB or long-context <=12.5 GB GPUs (-160 MiB at 262K; 0 keeps FP32)"},
    {"SLENDER_ROPE_TABLE_SKIP",       "auto",   "memory",  false, "Skip unused 64-256 MiB QSA RoPE cos/sin table under native RoPE/indexer with exact float64 fallback (0 restores table)"},
    {"SLENDER_ROPE_ON_HOST",          "auto",   "memory",  false, "Keep RoPE cos/sin table in UVA pinned host RAM on <=6 GB / long-context <=12.5 GB GPUs (-64 MiB at 262K, 0-ULP exact)"},
    {"SLENDER_KV_STREAM_FAST",        "1",      "decode",  false, "Fast 0-ULP streamed-KV resolve + 256-thread pipelined multi-run copy with PDL on CUDA & HIP (0 opts out)"},
    {"SLENDER_KV_UNSTAGE_ASYNC",      "auto",   "prefill", false, "Async KV unstage copy during prefill (default 1 on Linux, 0 on Windows WDDM)"},
    {"SLENDER_LAZY_HOST_KV",          "1",      "memory",  false, "Allocate streamed host KV in lazy 16K-token pinned chunks instead of upfront max_context (0 disables)"},
    {"SLENDER_KV_HOST_SHRINK",        "1",      "memory",  false, "Shrink lazy streamed host KV tail chunks via unregister + MAP_FIXED (Linux/ROCm KFD) or MEM_DECOMMIT (Windows) on reset (0 disables)"},
    {"SLENDER_GDN_STATE",             "auto",   "memory",  true,  "GDN recurrent state storage dtype: f32, bf16, or auto (bf16 on sm_80+ <=13 GB or batch>=2)"},
    {"SLENDER_GDN_W64_PIPE",          "1",      "decode",  false, "Double-buffered cp.async.cg GDN recurrence + 128-thread PDL output norm for 8-row+ windows on sm_80+ CUDA (1/2/4 warps, 8=T>=2, 0 opts out)"},
    {"SLENDER_GDN_BV8",               "2",      "decode",  false, "0-barrier 512-CTA 1-warp BV=8 GDN recurrence + 128-thread PDL norm for T=2..15 on sm_80+ CUDA (min T threshold, 0 opts out)"},
    {"SLENDER_GDN_TC_NP",             "1",      "prefill", false, "Tensor-core GDN non-padded prefill kernel on sm_80+ CUDA (0 opts out)"},
    {"SLENDER_PF_WMMA",               "auto",   "prefill", true,  "Use FP16 tensor-core WMMA grouped expert tiles during prefill (auto ON for Volta sm_70 per device; 0 disables)"},
    {"SLENDER_PF_BF16_SMALL",         "0",      "prefill", true,  "Opt-in gfx11 WMMA path for narrow BF16 prefill GEMMs (N<=512, K>=64; e.g. Strix Halo Qwen4)"},
    {"SLENDER_COALESCE_PREFILL",      "4",      "prefill", false, "Max concurrent text prompts coalesced via BCO/BCOK in one prefill pass when batch_slots > 1 (0/1 disables)"},
    {"SLENDER_NUMA_STAGE_ORDER",      "1",      "split",   false, "Order multi-GPU layer-split stages contiguously by NUMA socket to cap UPI crossings at 1 (0 opts out)"},
    {"SLENDER_HIER_NUMA",             "1",      "split",   false, "3-card NUMA-aware socket-local hierarchical all-reduce in slenderengine-split when 2 cards share a socket (0 opts out)"},
    {"SLENDER_AUTO_RESIDENT_EXPERTS", "1",      "memory",  false, "Auto-enable --resident-experts (RAM complement mode) when full expert arena crowds host RAM or WDDM pin limit (0 opts out)"},
    {"SLENDER_BG_COMPLEMENT",         "0",      "memory",  false, "1 enables background host-RAM staging after READY; default 0 stages synchronously before READY for full Turn-1 speed and guaranteed resident complement"},
    {"SLENDER_LAZY_VISION",           "1",      "memory",  false, "Defer mmproj vision projector weight staging to background after READY / first image (0 stages synchronously at startup)"},
    {"SLENDER_PLE_PROBE",             "0",      "prefill", false, "Force synchronous PLE direct-read benchmark probe at startup even when SLENDER_PLE_AUTO_MMAP is off (1 enables)"},
    {"SLENDER_OWNED_PRICE",           "exact",  "memory",  false, "Price owned prefill buffers by exact bytes_needed_owned (+64 MiB margin) instead of legacy heuristic (0/legacy reverts)"},
    {"SLENDER_PIN_BY_NEED",           "auto",   "memory",  false, "Prioritize pinning non-GPU-resident experts first in RAM arena (auto on WDDM when arena > RAM/2 with profile; 0 opts out)"},
    {"SLENDER_WDDM_RESERVE_MIB",      "auto",   "memory",  false, "Override extra Windows WDDM VRAM safety reserve (MiB) during expert cache auto-sizing"},
    {"SLENDER_RAM_KEEP_GIB",          "0",      "memory",  false, "Host RAM headroom to leave free in GiB (same as --ram-keep-gib; CLI flag wins)"},
    {"SLENDER_MEMORY_LIMIT_MIB",      "0",      "memory",  false, "Explicit container/cgroup RAM limit in MiB for memory guard (same as --memory-limit-mib)"},
    {"SLENDER_Q36_KV_RAM",            "0",      "memory",  false, "Page Qwen3.6 8-bit KV cache in pinned host RAM for 262K on 12 GB GPUs (same as --kv-ram)"},
    {"SLENDER_HOST_CORE",             "auto",   "decode",  false, "Pin spinning host doorbell thread to first, last, or sibling core (same as --host-core)"},
    {"SLENDER_ADAPT_ASYNC",           "auto",   "decode",  false, "Asynchronous adaptive expert-cache swaps in --serve (0 disables, 1 forces on; same as --adapt-async)"},
    {"SLENDER_ADAPT_FETCH",           "auto",   "decode",  false, "Direct PCIe-share VRAM slot admission for hot misses (0 disables, 1/2 selects mode)"},
    {"SLENDER_ADAPT_OVERLAP",         "0",      "decode",  false, "Overlap blocking adaptive tier H2D swaps with the following decode window (single-GPU arena)"},
    {"SLENDER_EXPERT_LOOKAHEAD",      "0",      "decode",  false, "L->L+1 lookahead expert pre-copy on CUDA (0=off, 1=post-MoE pre-attn, 2=post-attn)"},
    {"SLENDER_EXPERT_LOOKAHEAD_CAP",  "4",      "decode",  false, "Maximum predicted L+1 experts pre-copied per step when SLENDER_EXPERT_LOOKAHEAD is enabled (1..8)"},
    {"SLENDER_EXPERT_LOOKAHEAD_MIN_VOTES", "1", "decode",  false, "Minimum co-activation votes required for an L->L+1 lookahead expert pre-copy candidate"},
    {"SLENDER_EXPERT_LOOKAHEAD_STATS","0",      "diag",    false, "Print L->L+1 expert lookahead hit/prefetch statistics on decode completion (1 enables)"},
    {"SLENDER_LM_GPU_ROUTE",          "1",      "prefill", false, "GPU-side deterministic layer-major prefill routing and float4 direct scatter-add on CUDA (0 opts out)"},
    {"SLENDER_LM_ISSUER",             "1",      "prefill", false, "Cross-layer background expert issuer with group-level event coalescing in layer-major prefill (0 opts out)"},
    {"SLENDER_SM70_TABLE",            "auto",   "decode",  false, "Volta (sm_70) lookup-table decode kernels (auto ON on Volta V100 per device; 0 disables)"},
    {"SLENDER_LOW_VRAM_PROFILE",      "auto",   "memory",  false, "Automatic low-VRAM profile for <=4.5 GiB total or <=3.0 GiB free VRAM GPUs (0 opts out)"},
    {"SLENDER_PCIE_OVERLAP",          "1",      "decode",  false, "Overlap narrow-grid UVA PCIe expert staging on a side CUDA stream with VRAM-resident hits (0 opts out)"},
    {"SLENDER_ZERO_DOORBELL",         "auto",   "decode",  false, "Zero-doorbell device-paged GPU routing for VRAM hits and UVA PCIe misses (auto when pcie_frac>=0.85 and T<=4; 0/1 overrides)"},
    {"SLENDER_CACHE_RECENCY_FRAC",    "0.0",    "memory",  false, "Segmented SLRU recency tail fraction of VRAM expert cache in [0.0, 0.30] (e.g. 0.10; 0.0 disables)"},
    {"SLENDER_GPU_HIT_PLAN",          "0",      "decode",  false, "GPU-side partial-hit planner launching VRAM-resident experts directly from d_res without waiting for host plan (1 enables)"},
    {"SLENDER_RING_X4",               "1",      "split",   false, "4-way ring-allreduce vectorization in multi-GPU slenderengine-split (0 opts out)"},
    {"SLENDER_TP4_HIER_AR",           "auto",   "split",   false, "4-card PIX-first hierarchical all-reduce in slenderengine-split (0=flat, 1=2-phase -50% PXB, 2=3-phase -75% PXB, auto)"},
    {"SLENDER_HEAD_SCREEN",           "1",      "split",   false, "2-bit proxy Q8S LM-head screener for T<=8 in Qwen4 slenderengine-split (0 opts out)"},
    {"SLENDER_DF2_SHARD_HEAD",        "1",      "split",   false, "Share sharded Q8S 2-bit screen + weights across GPUs for full-vocab DFlash2 in Qwen4 slenderengine-split (0 opts out)"},
    {"SLENDER_QSA_HSHARD",            "1",      "split",   false, "Head-sharded QSA attention across GPUs in slenderengine-split (0 opts out)"},
    {"SLENDER_DOWN_Q41",              "1",      "split",   true,  "Pack Q4_K down-proj weights as Q4_1 in slenderengine-split (-16.7% VRAM vs Q5_1; 0 falls back to Q5_1)"},
    {"SLENDER_TP_WEIGHTS",            "auto",   "split",   false, "Per-card tensor-parallel weight ratios for mismatched GPUs (auto or w0,w1,...)"},
};

inline void print_public_env_vars(std::FILE* out = stdout) {
    std::fprintf(out, "SlenderEngine canonical environment variables (legacy STRATA_* aliases also accepted):\n\n");
    std::fprintf(out, "  %-34s  %-7s  %-8s  %-6s  %s\n", "VARIABLE", "DEFAULT", "SCOPE", "MODE", "DESCRIPTION");
    std::fprintf(out, "  %-34s  %-7s  %-8s  %-6s  %s\n", "----------------------------------", "-------", "--------", "------", "-----------");
    for (const EnvSpec& e : kPublicEnvVars) {
        std::fprintf(out, "  %-34s  %-7s  %-8s  %-6s  %s\n",
                     e.name, e.default_val, e.scope, e.lossy ? "approx" : "exact", e.desc);
    }
}

}  // namespace slender

// src/models/nemochonk/nc_forward.cu - NemoChonk Day-0 loader, device state, exact single-token text trunk.
//
// Design: parity first.  Every plain trunk weight outside the routed MXFP4 bank is resident in VRAM as BF16 bits
// (uint16_t, 2 B/param) and widened to FP32 in-register; for a linear that carries a `qscale_weight` and when
// SLENDER_NC_BF16_TRUNK is not set, it is stored as F8_E4M3 + E8M0 block scales with dynamic per-32-block FP8
// activation quantisation.  SLENDER_NC_HOST_EMBED=1 (or --host-embed) keeps `tok_embeddings.weight` in host RAM as
// BF16 and uploads one token row per forward; when neither --host-embed/--no-host-embed nor SLENDER_NC_HOST_EMBED is
// given, free VRAM < 10.5 GiB auto-enables it before load_weights.  Routed experts stream through NcExpertPager
// (optionally split across two banks/drives by expert_id & 1).  The pinned RAM cache budget is --ram-cache-gib/--ram,
// else SLENDER_NC_RAM_CACHE_GIB, else auto-sized as clamp(available host RAM - 10 GiB, 0, 8 GiB) so the default never
// pins the last 10 GiB of host memory; 0 means pure SSD streaming.  Activations are FP32 end to end; only the
// specified precision points are emulated (MXFP8 weights/activations, the per-32 E8M0 expert scales, and the BF16
// rounding of the MoE clamped_relu2 clamp value).  None of the CLI flags or auto defaults change that math: explicit
// flags and env values always win, and the auto rules only choose placement/routing.
#include "nc_forward.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <immintrin.h>
#endif

#include <cuda_runtime.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "nc_config.hpp"
#include "nc_cpu_expert.hpp"
#include "nc_dump.hpp"
#include "nc_expert_bank.hpp"
#include "nc_kernels.hpp"
#include "nc_pager.hpp"
#include "nc_pal12_cache.hpp"
#include "nc_prefill_seed.hpp"
#include "nc_ram_kv.hpp"
#include "nc_weights.hpp"

namespace slender::nemochonk {
namespace {

bool cuda_ok(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("NEMOCHONK CUDA ") + what + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

float host_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

std::vector<int> select_topk(const float* values, int n, int k) {
    std::vector<char> used((size_t) n, 0);
    std::vector<int> out;
    out.reserve((size_t) k);
    for (int j = 0; j < k; ++j) {
        int best = -1;
        float bestv = 0.0f;
        for (int i = 0; i < n; ++i) {
            if (used[(size_t) i]) continue;
            if (best < 0 || values[i] > bestv) {
                best = i;
                bestv = values[i];
            }
        }
        if (best < 0) break;
        used[(size_t) best] = 1;
        out.push_back(best);
    }
    return out;
}

bool parse_env_double(const char* name, double fallback, double& out, std::string& err) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        out = fallback;
        return true;
    }
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0) {
        err = std::string("NEMOCHONK: invalid ") + name + " value";
        return false;
    }
    out = parsed;
    return true;
}

// ---- OOM-safe auto defaults (host embedding placement + RAM cache budget) --------------------------------------

/// Free-VRAM threshold below which the ~1.5 GiB BF16 `tok_embeddings` table stays in host RAM (`host_embed`) instead
/// of being uploaded to VRAM.  Chosen so a card that cannot also hold the embedding next to the trunk does not OOM
/// while loading `tok_embeddings`.  An explicit --host-embed/--no-host-embed or SLENDER_NC_HOST_EMBED always wins.
constexpr double kHostEmbedFreeVramThresholdGib = 10.5;
/// Host-RAM headroom the automatic RAM-cache sizing keeps free (GiB): the checkpoint's shard loading peak plus the
/// desktop.  The cache never eats the last 10 GiB of available RAM.
constexpr double kRamCacheHeadroomGib = 10.0;
/// Largest automatic RAM-cache budget (GiB): matches the documented ~10 GiB RAM-tier target for this model while
/// leaving the rest of the machine alone on larger-RAM systems.
constexpr double kRamCacheAutoCapGib = 8.0;
/// Safe fallback when available host RAM cannot be read: small enough for a 16 GiB machine, still a useful cache.
constexpr double kRamCacheFallbackGib = 4.0;

/// Available host physical RAM in bytes: `GlobalMemoryStatusEx().ullAvailPhys` on Windows, `/proc/meminfo`
/// `MemAvailable` on Linux.  Returns false when the value cannot be read (the caller then uses a safe fallback and
/// says so); never returns an uninitialised value.
bool available_host_ram_bytes(uint64_t& out) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    out = (uint64_t) status.ullAvailPhys;
    return true;
#else
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return false;
    char line[256];
    bool found = false;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            out = (uint64_t) kb * 1024ull;
            found = true;
            break;
        }
    }
    std::fclose(f);
    return found;
#endif
}

/// Resolves where the `tok_embeddings` BF16 table lives, in precedence order: explicit CLI flag, explicit
/// SLENDER_NC_HOST_EMBED, then the free-VRAM auto rule (`free VRAM < 10.5 GiB` -> host RAM).  Logs one line stating
/// the decision, the measured free VRAM (or the explicit source) and how to override it.  Host-embed is numerically
/// identical to the VRAM path (the same BF16 row is copied to a small device staging row), so the auto rule cannot
/// change forward results.  Called before load_weights so the auto query sees free VRAM before the trunk uploads.
void resolve_host_embed(int flag_value, bool& out) {
    if (flag_value >= 0) {
        out = flag_value != 0;
        std::fprintf(stderr, "nemochonk: host_embed: %s (explicit flag %s)\n", out ? "ON" : "OFF",
                     out ? "--host-embed" : "--no-host-embed");
        return;
    }
    const char* env = std::getenv("SLENDER_NC_HOST_EMBED");
    if (env != nullptr && env[0] != '\0') {
        out = (env[0] == '1');
        std::fprintf(stderr, "nemochonk: host_embed: %s (explicit env SLENDER_NC_HOST_EMBED=%s)\n", out ? "ON" : "OFF",
                     env);
        return;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    const cudaError_t queried = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (queried != cudaSuccess) {
        (void) cudaGetLastError();
        out = true;
        std::fprintf(stderr,
                     "nemochonk: host_embed: auto ON (could not read free VRAM: cudaMemGetInfo: %s; keeping the ~1.5 "
                     "GiB BF16 embedding in host RAM to stay safe; override with --no-host-embed or "
                     "SLENDER_NC_HOST_EMBED=0)\n",
                     cudaGetErrorString(queried));
        return;
    }
    const double free_gib = (double) free_bytes / (1024.0 * 1024.0 * 1024.0);
    if (free_gib < kHostEmbedFreeVramThresholdGib) {
        out = true;
        std::fprintf(stderr,
                     "nemochonk: host_embed: auto ON (free VRAM %.2f GiB < %.2f GiB threshold; keeps the ~1.5 GiB BF16 "
                     "embedding in host RAM; override with --no-host-embed or SLENDER_NC_HOST_EMBED=0)\n",
                     free_gib, kHostEmbedFreeVramThresholdGib);
    } else {
        out = false;
        std::fprintf(stderr,
                     "nemochonk: host_embed: auto OFF (free VRAM %.2f GiB >= %.2f GiB threshold; the embedding stays in "
                     "VRAM; override with --host-embed or SLENDER_NC_HOST_EMBED=1)\n",
                     free_gib, kHostEmbedFreeVramThresholdGib);
    }
}

/// Resolves the pinned RAM-cache budget in GiB: explicit CLI flag, explicit SLENDER_NC_RAM_CACHE_GIB, then the
/// OOM-safe auto rule `clamp(available host RAM - 10 GiB - extra_pinned_bytes, 0, 8 GiB)`.  `extra_pinned_bytes` is
/// the pinned-RAM FP8 KV arena + staging + selected bytes when RAM KV is on (outside the expert cache; 0 otherwise),
/// so the automatic rule never pins the last 10 GiB after the KV arena.  Logs one line with the chosen budget, its
/// source and (for auto) the measured available RAM, headroom, extra pinned bytes and cap.  Explicit values are
/// never overridden.
bool resolve_ram_cache_gib(double flag_value, double extra_pinned_bytes, double& out, std::string& err) {
    if (flag_value >= 0.0) {
        if (!std::isfinite(flag_value)) {
            err = "NEMOCHONK: invalid ram_cache_gib option (expected a finite non-negative number of GiB)";
            return false;
        }
        out = flag_value;
        std::fprintf(stderr, "nemochonk: RAM cache: %.2f GiB (explicit flag --ram-cache-gib/--ram%s)\n", out,
                     out == 0.0 ? "; 0 = pure SSD streaming" : "");
        return true;
    }
    const char* env = std::getenv("SLENDER_NC_RAM_CACHE_GIB");
    if (env != nullptr && env[0] != '\0') {
        if (!parse_env_double("SLENDER_NC_RAM_CACHE_GIB", 0.0, out, err)) return false;
        std::fprintf(stderr, "nemochonk: RAM cache: %.2f GiB (explicit env SLENDER_NC_RAM_CACHE_GIB=%s%s)\n", out, env,
                     out == 0.0 ? "; 0 = pure SSD streaming" : "");
        return true;
    }
    uint64_t avail_bytes = 0;
    const double extra_gib = (extra_pinned_bytes > 0.0) ? (extra_pinned_bytes / (1024.0 * 1024.0 * 1024.0)) : 0.0;
    if (available_host_ram_bytes(avail_bytes)) {
        const double avail_gib = (double) avail_bytes / (1024.0 * 1024.0 * 1024.0);
        const double raw_gib = avail_gib - kRamCacheHeadroomGib - extra_gib;
        out = std::clamp(raw_gib, 0.0, kRamCacheAutoCapGib);
        if (raw_gib <= 0.0) {
            std::fprintf(stderr,
                         "nemochonk: RAM cache: auto 0.00 GiB (available host RAM %.2f GiB - %.2f GiB headroom - "
                         "%.2f GiB pinned RAM KV = %.2f GiB, clamped to 0 = pure SSD streaming, %.2f GiB cap; "
                         "override with --ram-cache-gib <N> or SLENDER_NC_RAM_CACHE_GIB)\n",
                         avail_gib, kRamCacheHeadroomGib, extra_gib, raw_gib, kRamCacheAutoCapGib);
        } else if (raw_gib > kRamCacheAutoCapGib) {
            std::fprintf(stderr,
                         "nemochonk: RAM cache: auto %.2f GiB (available host RAM %.2f GiB - %.2f GiB headroom - "
                         "%.2f GiB pinned RAM KV = %.2f GiB, capped at %.2f GiB; override with --ram-cache-gib <N> or "
                         "SLENDER_NC_RAM_CACHE_GIB)\n",
                         out, avail_gib, kRamCacheHeadroomGib, extra_gib, raw_gib, kRamCacheAutoCapGib);
        } else {
            std::fprintf(stderr,
                         "nemochonk: RAM cache: auto %.2f GiB (available host RAM %.2f GiB - %.2f GiB headroom - "
                         "%.2f GiB pinned RAM KV = %.2f GiB, %.2f GiB cap; override with --ram-cache-gib <N> or "
                         "SLENDER_NC_RAM_CACHE_GIB)\n",
                         out, avail_gib, kRamCacheHeadroomGib, extra_gib, raw_gib, kRamCacheAutoCapGib);
        }
        return true;
    }
    out = kRamCacheFallbackGib;
    std::fprintf(stderr,
                 "nemochonk: RAM cache: auto fallback %.2f GiB (could not read available host RAM; safe default %.2f "
                 "GiB; override with --ram-cache-gib <N> or SLENDER_NC_RAM_CACHE_GIB)\n",
                 out, kRamCacheFallbackGib);
    return true;
}

// ---- loaded weight descriptions --------------------------------------------------------------------------------

struct LinearW {
    bool mxfp8 = false;
    int in = 0;
    int out = 0;
    uint16_t* w = nullptr;     // plain BF16 bits [out, in]
    uint8_t* wq = nullptr;     // F8_E4M3 [out, in]
    uint8_t* ws = nullptr;     // E8M0 [out, in/32]
};

struct GdpW {
    int q_dim = 0, k_dim = 0, v_dim = 0, out_dim = 0, conv_dim = 0;
    uint16_t* wq = nullptr;
    uint16_t* wk = nullptr;
    uint16_t* wv = nullptr;
    uint16_t* wo_gate = nullptr;
    uint16_t* wo = nullptr;
    uint16_t* w_decay = nullptr;
    uint16_t* w_beta = nullptr;
    NcPal12Dev wq_pal;
    NcPal12Dev wk_pal;
    NcPal12Dev wv_pal;
    NcPal12Dev wo_gate_pal;
    NcPal12Dev wo_pal;
    NcPal12Dev w_decay_pal;
    NcPal12Dev w_beta_pal;
    uint16_t* conv = nullptr;
    uint16_t* A_log = nullptr;
    uint16_t* dt_bias = nullptr;
    uint16_t* o_norm = nullptr;
};

struct SparseW {
    LinearW wq, wk, wv, wo;
    bool has_indexer = false;
    LinearW idx_wq_b, idx_wk, idx_weights;
    uint16_t* qnorm_w = nullptr;
    uint16_t* qnorm_b = nullptr;
    uint16_t* knorm_w = nullptr;
    uint16_t* knorm_b = nullptr;
};

struct DenseW {
    LinearW w1, w2;
};

struct MoeW {
    int ordinal = -1;
    uint16_t* gate = nullptr;
    std::vector<float> biases_host;
    float* biases_dev = nullptr;
    uint16_t* down = nullptr;
    uint16_t* up = nullptr;
    uint16_t* routed_norm = nullptr;
    uint16_t* shortcut_norm = nullptr;
    float shortcut_read_f[3] = {0.0f, 0.0f, 0.0f};
    LinearW shared_w1, shared_w2;
};

struct BlockW {
    MixerKind mixer = MixerKind::Gdp;
    FfnKind ffn = FfnKind::None;
    bool has_indexer = false;
    float read_f[3] = {0.0f, 0.0f, 0.0f};
    float write_f[3] = {0.0f, 0.0f, 0.0f};
    float ret_f[3] = {0.0f, 0.0f, 0.0f};
    float ffn_read_f[3] = {0.0f, 0.0f, 0.0f};
    float ffn_write_f[3] = {0.0f, 0.0f, 0.0f};
    float ffn_ret_f[3] = {0.0f, 0.0f, 0.0f};
    uint16_t* attn_norm = nullptr;
    uint16_t* ffn_norm = nullptr;
    GdpW gdp;
    SparseW sparse;
    DenseW dense;
    MoeW moe;
};

// ----------------------------------------------------------------------------------------------------------------
// Phase 3B.5a startup helpers (PAL12 sidecar cache path + key)
// ----------------------------------------------------------------------------------------------------------------

struct GdpSpecDims {
    const char* suffix;
    int out_dim;
    int in_dim;
};

// The 7 GDP matrices of a layer, in the fixed order the loader and the PAL12 cache use.
void gdp_mat_dims(const NemochonkConfig& cfg, GdpSpecDims out[7]) {
    const int H = cfg.hidden_size;
    const int heads = cfg.gdp_heads;
    const int qk = cfg.gdp_qk_head_dim;
    const int vd = cfg.gdp_v_head_dim;
    const int Hh = cfg.gdp_householder;
    const int q_dim = heads * qk;
    const int k_dim = heads * Hh * qk;
    const int v_dim = heads * Hh * vd;
    const int out_dim = heads * vd;
    const GdpSpecDims d[7] = {
        {"attention.wq.weight", q_dim, H},        {"attention.wk.weight", k_dim, H},
        {"attention.wv.weight", v_dim, H},        {"attention.wo_gate.weight", out_dim, H},
        {"attention.wo.weight", H, out_dim},      {"attention.w_decay.weight", heads, H},
        {"attention.w_beta.weight", heads * Hh, H},
    };
    for (int i = 0; i < 7; ++i) out[i] = d[i];
}

// Bank path precedence (explicit flag, env, default beside the model); shared by the pager open and the PAL12
// cache-path default so the cache can be resolved before load_weights.
std::string resolve_bank_path(const NcOpenOptions& opts) {
    std::string bank = opts.bank_path;
    if (bank.empty()) {
        const char* env_bank = std::getenv("SLENDER_NC_BANK");
        if (env_bank != nullptr && env_bank[0] != '\0') bank = env_bank;
    }
    if (bank.empty()) bank = opts.model_dir + "/nc_experts.bank";
    return bank;
}

void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xFFu));
}
void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xFFu));
}
void append_str(std::vector<uint8_t>& out, const std::string& s) {
    append_u32(out, (uint32_t) s.size());
    out.insert(out.end(), s.begin(), s.end());
}

// Cache key: PAL12 layout/format version + model geometry + the GDP layer/matrix shape list + the checkpoint
// identity (index + each shard's name, size and mtime).  Any weight change, geometry change or PAL12 version bump
// invalidates the cache; a stale file is rejected and silently rebuilt.
std::vector<uint8_t> build_pal12_cache_key(const NemochonkConfig& cfg, const NemochonkCheckpoint& ck,
                                           const std::string& model_dir) {
    std::vector<uint8_t> key;
    append_str(key, "NCPAL12K");
    append_u32(key, 2);   // key + arena layout version (bump with the cache format / PAL12 pack format)
    append_u32(key, (uint32_t) cfg.hidden_size);
    append_u32(key, (uint32_t) cfg.gdp_heads);
    append_u32(key, (uint32_t) cfg.gdp_qk_head_dim);
    append_u32(key, (uint32_t) cfg.gdp_v_head_dim);
    append_u32(key, (uint32_t) cfg.gdp_householder);
    append_u32(key, (uint32_t) cfg.n_moe_blocks);
    append_u32(key, (uint32_t) cfg.num_experts);
    auto append_file_id = [&](const std::string& tag, const std::filesystem::path& p) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(p, ec);
        const uint64_t size = ec ? 0 : (uint64_t) sz;
        ec.clear();
        const auto mt = std::filesystem::last_write_time(p, ec);
        const uint64_t mtime = ec ? 0 : (uint64_t) mt.time_since_epoch().count();
        append_str(key, tag);
        append_u64(key, size);
        append_u64(key, mtime);
    };
    append_file_id("index", std::filesystem::path(model_dir) / "consolidated.safetensors.index.json");
    for (const auto& entry : ck.shards()) append_file_id(entry.first, std::filesystem::path(entry.second->path()));
    GdpSpecDims dims[7];
    gdp_mat_dims(cfg, dims);
    for (const BlockDesc& bd : cfg.blocks) {
        if (bd.mixer != MixerKind::Gdp) continue;
        append_str(key, "layers." + std::to_string(bd.mixer_sublayer) + ".");
        for (int i = 0; i < 7; ++i) {
            append_str(key, dims[i].suffix);
            append_u32(key, (uint32_t) dims[i].out_dim);
            append_u32(key, (uint32_t) dims[i].in_dim);
        }
    }
    return key;
}

}  // namespace

struct NcEngine::Impl {
    NemochonkConfig cfg;
    bool bf16_trunk = false;
    bool host_embed = false;
    bool use_codestrips_mxfp4 = false;
    bool bank_is_col4 = false;
    bool use_cuda_graphs = true;
    bool use_batched_prefill = true;
    bool use_pal12 = true;
    bool decode_profile = false;
    struct DecodeProfSpan {
        int bucket = 0;
        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;
    };
    enum DecodeProfBucket : int {
        DP_GDP_PROJ = 0,
        DP_GDP_REC,
        DP_ATTN_PROJ,
        DP_ATTN_IDX_TOPK,
        DP_ATTN_SP,
        DP_DENSE,
        DP_MOE_ROUTER,
        DP_MOE_SHARED,
        DP_MOE_EXPERT_GPU,
        DP_MOE_TAIL,
        DP_MOE_PAGER_H2D,
        DP_CPU_EXPERT_WAIT,   // NC-4: GPU-visible wait for the P-core CPU-expert layer (hot GPU work runs first)
        DP_LMHEAD,
        DP_MISC,
        DP_GRAPH_SEG,   // 3B.5b local graphs: static per-block GPU segments (front / mix / whole)
        DP_RAM_KV,      // 3B.5c Task 3: pinned-RAM KV decode: mapped store/publish + host gate/gather + bulk H2D
        DP_COUNT
    };
    std::vector<DecodeProfSpan> dp_spans;
    size_t dp_span_cursor = 0;
    double dp_ms[DP_COUNT] = {};
    double dp_wall_ms = 0.0;
    double dp_pager_cpu_ms = 0.0;
    double dp_router_cpu_ms = 0.0;
    double dp_cpu_wall_ms = 0.0;   // NC-4: host wall ms spent inside the P-core CPU-expert layer (incl. join launch)
    uint64_t dp_tokens = 0;
    uint64_t dp_launches = 0;
    uint64_t dp_graph_launches = 0;
    uint64_t dp_graph_kernels = 0;
    uint64_t dp_syncs = 0;
    double dp_span_ms = 0.0;
    // Phase 3B.5c P9: host-timeline decomposition of the P-core CPU-expert phase.  Enabled when
    // SLENDER_NC_CPU_PROF=1 OR SLENDER_NC_DECODE_PROFILE=1 (then P9 rows also appear under
    // [NC_DECODE_PROFILE]); zero clock reads when off.  `cpu_phase_wall` spans from just after the router ids/weights
    // host copy (graph-on: before pager.begin_layer()) to after the mode-A1 join launch; the 4 buckets + misc sum to
    // it: wait_h_latent (host wall in cudaEventSynchronize(ev_latent)), pool_wake (max over active workers of
    // epoch bump -> first vpdpwssd strip, summed over waves), vpdpwssd_pure (max over active workers of the W1 + W2
    // loops, summed over waves), nvme_wait (all blocking DirectFile/IOCP waits and cold-path stream syncs inside the
    // phase, including fetch_host drains and async prefetch waits), misc_dispatch (remainder: hot split, hot M1
    // launch, fetch_host, promotion, lookahead, dispatch/quant, barrier/skew, sum, join).  old_wall is the legacy
    // pool+join interval (old cpu_layer_wall).  misc is the balancing bucket so the buckets sum to cpu_phase_wall.
    using P9Clock = std::chrono::steady_clock;
    bool cpu_prof = false;
    bool cpu_prof_layers = false;
    uint64_t p9_tokens = 0, p9_layers = 0, p9_jobs = 0, p9_ready_jobs = 0, p9_cold_jobs = 0, p9_waves = 0;
    double p9_phase_us = 0.0, p9_old_wall_us = 0.0, p9_wait_h_us = 0.0, p9_wake_us = 0.0, p9_pure_us = 0.0;
    double p9_nvme_us = 0.0, p9_misc_us = 0.0;
    double p9_pin_us = 0.0, p9_quant_us = 0.0, p9_fetch_us = 0.0, p9_promo_us = 0.0, p9_la_us = 0.0;
    double p9_barrier_us = 0.0, p9_sum_us = 0.0, p9_join_us = 0.0;
    struct P9Layer {
        double phase_us = 0.0, old_wall_us = 0.0, wait_h_us = 0.0, wake_us = 0.0, pure_us = 0.0, nvme_us = 0.0;
        double misc_us = 0.0, pin_us = 0.0, quant_us = 0.0, fetch_us = 0.0, promo_us = 0.0, la_us = 0.0;
        double barrier_us = 0.0, sum_us = 0.0, join_us = 0.0;
        int n_cpu = 0, n_ready = 0, n_cold = 0, waves = 0;
    };
    static double p9_us_since(P9Clock::time_point t) {
        return std::chrono::duration<double, std::micro>(P9Clock::now() - t).count();
    }
    void p9_add_layer(const P9Layer& L, int ordinal) {
        ++p9_layers;
        p9_jobs += (uint64_t) L.n_cpu;
        p9_ready_jobs += (uint64_t) L.n_ready;
        p9_cold_jobs += (uint64_t) L.n_cold;
        p9_waves += (uint64_t) L.waves;
        p9_phase_us += L.phase_us;
        p9_old_wall_us += L.old_wall_us;
        p9_wait_h_us += L.wait_h_us;
        p9_wake_us += L.wake_us;
        p9_pure_us += L.pure_us;
        p9_nvme_us += L.nvme_us;
        p9_misc_us += L.misc_us;
        p9_pin_us += L.pin_us;
        p9_quant_us += L.quant_us;
        p9_fetch_us += L.fetch_us;
        p9_promo_us += L.promo_us;
        p9_la_us += L.la_us;
        p9_barrier_us += L.barrier_us;
        p9_sum_us += L.sum_us;
        p9_join_us += L.join_us;
        if (cpu_prof_layers) {
            std::fprintf(stderr,
                         "[P9L] tok=%llu ord=%d n_cpu=%d ready=%d cold=%d waves=%d phase=%.1fus old=%.1fus | "
                         "wait_h=%.1f wake=%.1f pure=%.1f nvme=%.1f misc=%.1f | "
                         "pin=%.1f quant=%.1f fetch=%.1f promo=%.1f la=%.1f barrier=%.1f sum=%.1f join=%.1f\n",
                         (unsigned long long) p9_tokens, ordinal, L.n_cpu, L.n_ready, L.n_cold, L.waves, L.phase_us,
                         L.old_wall_us, L.wait_h_us, L.wake_us, L.pure_us, L.nvme_us, L.misc_us, L.pin_us,
                         L.quant_us, L.fetch_us, L.promo_us, L.la_us, L.barrier_us, L.sum_us, L.join_us);
        }
    }
    // P9 rows under the [NC_DECODE_PROFILE] block (ms/tok, us/layer, share of cpu_phase_wall).
    void p9_print_rows(FILE* f) const {
        const double inv_l = p9_layers > 0 ? 1.0 / (double) p9_layers : 0.0;
        const double inv_t = p9_tokens > 0 ? 1.0 / (double) p9_tokens : 0.0;
        const double denom = p9_phase_us > 0.0 ? p9_phase_us : 1.0;
        auto row = [&](const char* name, double us) {
            std::fprintf(f, "  %-18s: %7.3f ms/tok (%8.1f us/layer, %5.1f%%)\n", name, us * inv_t / 1000.0, us * inv_l,
                         100.0 * us / denom);
        };
        row("p9_wait_h_latent", p9_wait_h_us);
        row("p9_pool_wake", p9_wake_us);
        row("p9_vpdpwssd_pure", p9_pure_us);
        row("p9_nvme_wait", p9_nvme_us);
        row("p9_misc_dispatch", p9_misc_us);
        row("p9_cpu_phase", p9_phase_us);
    }
    // Machine-readable [P9_CPU] line: totals + ms/tok + us/layer + bucket shares + zero-residual check.
    void p9_print_line(FILE* f) const {
        const double inv_l = p9_layers > 0 ? 1.0 / (double) p9_layers : 0.0;
        const double inv_t = p9_tokens > 0 ? 1.0 / (double) p9_tokens : 0.0;
        const double denom = p9_phase_us > 0.0 ? p9_phase_us : 1.0;
        const double resid_us = nc_p9_bucket_residual_us(p9_phase_us, p9_wait_h_us, p9_wake_us, p9_pure_us, p9_nvme_us,
                                                         p9_misc_us);
        const double resid_pct = nc_p9_bucket_residual_pct(p9_phase_us, p9_wait_h_us, p9_wake_us, p9_pure_us,
                                                           p9_nvme_us, p9_misc_us);
        std::fprintf(
            f,
            "[P9_CPU] tokens=%llu layers=%llu jobs=%llu jobs_tok=%.1f ready=%llu cold=%llu waves=%llu | "
            "phase_wall=%.3fms/tok(%.1fus/layer) old_wall=%.3fms/tok(%.1fus/layer) | "
            "wait_h_latent=%.3fms/tok(%.1fus/layer,%.1f%%) pool_wake=%.3fms/tok(%.1fus/layer,%.1f%%) "
            "vpdpwssd_pure=%.3fms/tok(%.1fus/layer,%.1f%%) nvme_wait=%.3fms/tok(%.1fus/layer,%.1f%%) "
            "misc_dispatch=%.3fms/tok(%.1fus/layer,%.1f%%) | resid=%.3f%%(%.2fus) | "
            "sub_us_layer pin=%.1f quant=%.1f fetch=%.1f promo=%.1f la=%.1f barrier=%.1f sum=%.1f join=%.1f\n",
            (unsigned long long) p9_tokens, (unsigned long long) p9_layers, (unsigned long long) p9_jobs,
            p9_tokens > 0 ? (double) p9_jobs / (double) p9_tokens : 0.0, (unsigned long long) p9_ready_jobs,
            (unsigned long long) p9_cold_jobs, (unsigned long long) p9_waves, p9_phase_us * inv_t / 1000.0,
            p9_phase_us * inv_l, p9_old_wall_us * inv_t / 1000.0, p9_old_wall_us * inv_l, p9_wait_h_us * inv_t / 1000.0,
            p9_wait_h_us * inv_l, 100.0 * p9_wait_h_us / denom, p9_wake_us * inv_t / 1000.0, p9_wake_us * inv_l,
            100.0 * p9_wake_us / denom, p9_pure_us * inv_t / 1000.0, p9_pure_us * inv_l, 100.0 * p9_pure_us / denom,
            p9_nvme_us * inv_t / 1000.0, p9_nvme_us * inv_l, 100.0 * p9_nvme_us / denom, p9_misc_us * inv_t / 1000.0,
            p9_misc_us * inv_l, 100.0 * p9_misc_us / denom, resid_pct, resid_us, p9_pin_us * inv_l,
            p9_quant_us * inv_l, p9_fetch_us * inv_l, p9_promo_us * inv_l, p9_la_us * inv_l, p9_barrier_us * inv_l,
            p9_sum_us * inv_l, p9_join_us * inv_l);
    }
    cudaEvent_t dp_tok_ev0 = nullptr;
    cudaEvent_t dp_tok_ev1 = nullptr;
    uint16_t* pal12_unpack_dev = nullptr;
    size_t pal12_unpack_cap = 0;
    std::vector<cudaGraphExec_t> gdp_graphs;
    std::vector<cudaGraphExec_t> ffn_graphs;
    slender::kernels::IntGroups cs_w1_desc;
    slender::kernels::IntGroups cs_w2_desc;
    slender::kernels::StripLayout cs_w1_layout;
    slender::kernels::StripLayout cs_w2_layout;
    cudaStream_t stream = nullptr;
    std::vector<void*> allocs;   // every device allocation (weights + state + scratch)

    // globals
    uint16_t* embed = nullptr;       // full [vocab, hidden] BF16 table (host_embed == false)
    uint16_t* embed_row = nullptr;   // one [hidden] BF16 row staging buffer (host_embed == true)
    std::vector<uint16_t> embed_host;   // host RAM BF16 copy (host_embed == true)
    uint16_t* output_w = nullptr;
    uint16_t* final_norm = nullptr;
    float readout_f[3] = {0.0f, 0.0f, 0.0f};
    std::vector<BlockW> blocks;

    // pager
    NcExpertPager pager;
    NcExpertLayout expert_layout;

    // session state
    int64_t capacity_val = 0;
    int64_t position_val = 0;
    int32_t prev_argmax = 0;
    std::vector<float> logits_host;
    std::vector<float*> conv_state;      // per block (GDP)
    std::vector<float*> gdp_state;       // per block (GDP)
    std::vector<uint8_t*> k_cache;       // per block (sparse)
    std::vector<uint8_t*> v_cache;
    std::vector<float*> k_scales;
    std::vector<float*> v_scales;
    std::vector<uint8_t*> idx_k_cache;
    std::vector<float*> idx_k_scales;

    // scratch
    float* streams = nullptr;    // [3 * hidden], S0/S1/S2 contiguous
    float* streams0 = nullptr;
    float* streams1 = nullptr;
    float* streams2 = nullptr;
    float* h0 = nullptr;
    float* h_mix = nullptr;
    float* h_sc = nullptr;
    float* h_ffn = nullptr;
    float* mixer_out = nullptr;
    float* update = nullptr;
    float* read_tmp = nullptr;
    float* ffn_mid = nullptr;
    float* act_buf = nullptr;
    float* gq = nullptr;
    float* gk = nullptr;
    float* gv = nullptr;
    float* ggate = nullptr;
    float* gdecay = nullptr;
    float* gbeta = nullptr;
    float* gmixed = nullptr;
    float* gconv = nullptr;
    float* gqn = nullptr;
    float* gkn = nullptr;
    float* gg = nullptr;
    float* gbeta_s = nullptr;
    float* gdpo = nullptr;
    float* gdpnorm = nullptr;
    float* sq = nullptr;
    float* sk = nullptr;
    float* sv = nullptr;
    float* s_attn = nullptr;
    float* idx_qin = nullptr;
    float* idx_qraw = nullptr;
    float* idx_weights = nullptr;
    float* idx_kraw = nullptr;
    float* idx_wprime = nullptr;
    float* scores = nullptr;
    int32_t* selected = nullptr;
    uint8_t* idx_qbytes = nullptr;
    float* router_logits = nullptr;
    int32_t* router_ids_dev = nullptr;
    float* router_weights_dev = nullptr;
    // Phase 3A.7: 4-byte device ticket counter for the fused-router last-gate-warp top-k (zeroed once at open;
    // the last gate row warp resets it in-kernel before running top-k, so graph replay needs no host write).
    uint32_t* router_gate_done = nullptr;
    // NC-3: Grouped M=1 MoE, MQA Split-K attention, and non-WC mapped pinned router polling scratch.
    float* m1_expert_act = nullptr;
    float* m1_expert_out = nullptr;
    int32_t* m1_done_cnt = nullptr;
    float* m1_sp_split_scratch = nullptr;
    int32_t* h_mapped_rids = nullptr;
    int32_t* d_mapped_rids = nullptr;
    float* h_mapped_rwts = nullptr;
    float* d_mapped_rwts = nullptr;
    uint32_t* h_mapped_rseq = nullptr;
    uint32_t* d_mapped_rseq = nullptr;
    uint32_t router_seq_counter = 0;
    cudaEvent_t ev_router = nullptr;
    bool use_mapped_router = true;
    bool use_fused_router = true;
    bool all_vram_preloaded = false;
    bool use_full_graph = true;
    // NC-4 (Phase 3B): lossless CPU-expert path + d=+1 cold-only lookahead.
    //   - cpu_experts_live: non-VRAM routed experts execute directly on NcCpuExpertPool (P-core vpdpwssd); VRAM-hot
    //     experts stay on GPU via the grouped M1 kernel; zero weight H2D for non-VRAM experts.
    //   - lookahead_k: predicted next-ordinal top-K (0 = off).
    // Phase 3B.5b: the d=+1 lookahead GEMV + top-K runs on the GPU (nc_lookahead_topk_gpu) against the resident
    // W_router targets and writes only <= K ids + K+1 confidence scores (~100 B) into non-WC mapped pinned memory.
    // The host side only confidence-gates and submits the async cold-only prefetch; there is no h_sc D2H and no
    // CPU BF16 predictor in the decode hot path anymore.
    std::unique_ptr<NcCpuExpertPool> cpu_pool;
    bool cpu_experts_requested = true;
    // Phase 3B.5c: wave split of the CPU-expert phase (SLENDER_NC_CPU_WAVE_SPLIT=0 restores the old prefetch-all
    // order).  RAM-ready experts run while this layer's exact cold reads are in flight; cold experts run after the
    // reads complete.  Lookahead / promotion / hot-M1 / join semantics unchanged.
    bool use_wave_split = true;
    bool cpu_experts_live = false;
    int lookahead_k = 10;
    bool lookahead_live = false;
    float lookahead_min_score = 0.0f;   // SLENDER_NC_LOOKAHEAD_MIN_SCORE: absolute score floor (<=0 off)
    float lookahead_margin = 0.0f;      // SLENDER_NC_LOOKAHEAD_MARGIN: max distance below top-1 (<=0 off)
    float* h_latent_pinned = nullptr;   // [LD] D2H staging of the router's latent
    float* h_cpu_partial = nullptr;     // [LD] NON-WC mapped pinned CPU-expert partial routed sum (Mode A1)
    float* d_cpu_partial = nullptr;     // device alias of h_cpu_partial
    cudaEvent_t ev_latent = nullptr;
    // GPU lookahead outputs: non-WC mapped pinned [n_moe][64] ids and [n_moe][65] scores (device aliases d_la_*);
    // scores[0..K-1] = chosen scores, scores[K] = rank-(K+1) score.  Written by nc_lookahead_topk_gpu.
    int32_t* h_la_ids = nullptr;
    int32_t* d_la_ids = nullptr;
    float* h_la_scores = nullptr;
    float* d_la_scores = nullptr;
    float* la_score_scratch = nullptr;  // device [E]
    uint32_t* la_ticket = nullptr;      // device 4-byte ticket counter (zeroed at open, self-reset in kernel)
    std::vector<int> moe_block_by_ord;  // MoE ordinal -> block index (for next-layer router tables)
    // Per-request lookahead accounting (diagnostics + gate tuning): predictions for the next MoE ordinal, the cold
    // reads the pager actually issued for them, and whether the next layer's exact top-K used them.
    std::vector<int32_t> la_pred_ids;    // [n_moe][64]
    std::vector<uint8_t> la_pred_cold;   // [n_moe][64]
    std::vector<int> la_pred_n;          // [n_moe]
    uint64_t la_stat_layers = 0;
    uint64_t la_stat_pred = 0;
    uint64_t la_stat_gated = 0;
    uint64_t la_stat_cold = 0;
    uint64_t la_stat_cold_used = 0;
    uint64_t la_stat_used = 0;
    uint64_t la_stat_tokens = 0;
    // Phase 3B.5b Task 2: rate-limited async decode VRAM promotion (SLENDER_NC_VRAM_PROMOTE, default ON).
    bool vram_promote_enabled = false;
    int vram_promote_min_hits = 3;
    int vram_promote_max_per_tok = 3;
    int vram_promote_budget = 0;         // remaining promotions for the current decode token
    uint64_t la_stat_promoted = 0;
    uint64_t la_stat_promoted_bytes = 0;
    // Phase 3B.5b Task 3: local multi-segment CUDA graphs for the streamed (!all_vram_resident) decode path.
    bool use_local_graphs = true;
    bool profile_graphs = false;         // SLENDER_NC_PROFILE_GRAPHS: keep local graphs on while profiling
    bool local_graphs_live = false;      // set per token when the local-graph path is eligible
    struct LocalGraphEntry {
        uint64_t key = 0;
        cudaGraphExec_t exec = nullptr;
    };
    std::vector<LocalGraphEntry> lg_front;  // MoE blocks: [prev MoE tail +] h_mix read + lookahead + router + latent D2H
    std::vector<LocalGraphEntry> lg_mix;    // MoE blocks: mixer + post-mixer write+rmsnorm + shared expert
    // Phase 3B.5c Task 3: RAM-KV sparse blocks split the mixer into pre (proj + indexer + top-k + publish + KV store
    // to pinned RAM, plus the pre event outside capture) and post (compact sparse attention on the H2D scratch + wo +
    // post-mixer write/rmsnorm + shared expert); host gather/H2D sits between the two launches.
    std::vector<LocalGraphEntry> lg_ram_pre;
    std::vector<LocalGraphEntry> lg_ram_post;
    std::vector<LocalGraphEntry> lg_whole;  // non-MoE blocks: [prev MoE tail +] [h_mix read +] mixer + dense FFN + write
    std::vector<LocalGraphEntry> lg_lmhead; // lm_head: wide read + rmsnorm + output GEMV
    uint32_t* d_router_seq = nullptr;       // device mapped-router sequence counter (graphed router: GPU-issued seq)
    bool local_dp_tok = false;              // decode-profile instrumentation enabled for this local-graph token
    int local_dp_bucket = 0;                // cached sparse bucket for local_dp_tok
    bool local_dp_captured = false;         // a graph capture happened in this token (skip dp accounting)
    // Phase 3B.5c Task 3: pinned-RAM FP8 KV for the sparse layers (150K flatness).  Resolved in open() before
    // alloc_state: auto ON when the effective max context > 36,864; SLENDER_NC_RAM_KV=1/0 forces; invalid warns + auto;
    // unsupported geometry / tensor-dump runs force OFF.  With RAM_KV ON the sparse layers' K/V/scales live in a pinned
    // mapped host arena (ram_kv_geom.pinned_kv_bytes, outside the 10 GiB expert RAM cache) for decode; a VRAM mirror
    // (same 4,224 B/tok layout) holds them during batched prefill and is copied D2H + freed at the first decode
    // forward().  Indexer K stays in VRAM.  Decode: each sparse layer gathers its <=2,048 selected rows on the E-core
    // pool into a pinned 4-region staging buffer, one bulk H2D into a VRAM scratch, and the existing full-cache
    // attention kernels read the scratch via a static VRAM iota `selected` (bitwise identical to full-cache).
    bool ram_kv_enabled = false;
    bool ram_kv_forced = false;
    bool ram_kv_auto_on = false;
    bool ram_kv_geometry_ok = false;
    int64_t ram_kv_effective_ctx = 0;
    NcRamKvGeometry ram_kv_geom;
    std::vector<int> sparse_layer_of_block;  // block index -> sparse ordinal, -1 for non-sparse blocks
    std::vector<int> sparse_blocks;          // sparse ordinal -> block index
    int ram_kv_n_sparse = 0;
    uint8_t* h_ram_kv = nullptr;         // pinned mapped host KV arena (all sparse layers; cudaHostAllocMapped)
    uint8_t* d_ram_kv = nullptr;         // device alias of h_ram_kv
    uint8_t* d_ram_kv_mirror = nullptr;  // VRAM prefill mirror (same layout as h_ram_kv; freed at first decode)
    bool ram_kv_mirror_live = false;
    bool ram_kv_mirror_dirty = false;
    int32_t* d_ram_kv_iota = nullptr;    // static VRAM iota selected 0..dsa_topk-1 (8 KiB), built once
    uint8_t* d_ram_kv_scratch = nullptr; // VRAM 4-region scratch KV (2,048 rows, 1,081,344 B)
    uint8_t* h_ram_kv_stage = nullptr;   // pinned host 4-region staging (1,081,344 B, cudaHostAllocDefault)
    int32_t* h_ram_kv_sel = nullptr;     // mapped non-WC pinned selected publish (8 KiB)
    int32_t* d_ram_kv_sel = nullptr;     // device alias of h_ram_kv_sel
    std::vector<int32_t> ram_kv_iota_host;   // host identity ids 0..dsa_topk-1 (bypass gather ids)
    cudaEvent_t ev_ram_pre = nullptr;
    std::unique_ptr<NcRamKvGatherPool> ram_kv_pool;
    struct RamKvLayerPtrs {
        uint8_t* h_k = nullptr;
        uint8_t* h_v = nullptr;
        float* h_ksc = nullptr;
        float* h_vsc = nullptr;
        uint8_t* d_k = nullptr;
        uint8_t* d_v = nullptr;
        float* d_ksc = nullptr;
        float* d_vsc = nullptr;
    };
    std::vector<RamKvLayerPtrs> ram_kv_layers;  // per sparse ordinal
    // Host-side RAM-KV decode accounting (always accumulated; printed under [NC_DECODE_PROFILE] and at teardown).
    uint64_t rk_tokens = 0;
    uint64_t rk_layers = 0;
    uint64_t rk_gathers = 0;
    uint64_t rk_h2d_bytes = 0;
    double rk_wait_ms = 0.0;
    double rk_gather_ms = 0.0;
    double rk_h2d_ms = 0.0;
    double rk_mirror_d2h_ms = 0.0;
    // Phase 3B.5a Task 1: PAL12 sidecar cache (validated binary cache of the packed coalesced GDP arenas).
    //   SLENDER_NC_PAL12_CACHE=0 disables; an explicit path overrides the default "<bank dir>/nc_pal12_cache.bin".
    //   A cache hit uploads the cached arena bytes directly (bitwise identical to the cold pack); a miss/stale/corrupt
    //   cache is rebuilt from the checkpoint and rewritten.
    bool pal12_cache_enabled = false;
    std::string pal12_cache_path;
    std::unique_ptr<NcPal12CacheReader> pal12_reader;
    std::unique_ptr<NcPal12CacheWriter> pal12_writer;
    bool pal12_cache_hit = false;
    uint32_t pal12_layer_cursor = 0;
    uint32_t pal12_expected_layers = 0;
    int pal12_layers_loaded = 0;
    double pal12_read_ms = 0.0;     // cold: BF16 GDP reads + warm: sidecar read/verify
    double pal12_pack_ms = 0.0;     // cold: CPU pack
    double pal12_upload_ms = 0.0;   // H2D of the arenas
    double pal12_write_ms = 0.0;    // cold: sidecar write
    double ld_quant_read_ms = 0.0;  // startup: BF16 read of the MXFP8-quantized tensors
    double ld_quant_conv_ms = 0.0;  // startup: BF16+qscale -> MXFP8 conversion
    double ld_q_prep_ms = 0.0;      // startup: qscale read + output buffer allocation (inside the conv span)
    double ld_quant_up_ms = 0.0;    // startup: MXFP8 H2D upload
    double ld_plain_ms = 0.0;       // startup: plain BF16 linear reads + uploads
    double ld_ck_open_ms = 0.0;     // startup: checkpoint index + shard header open
    double open_pre_ms = 0.0;       // startup: everything in open() before load_weights
    // Phase 3B.5a Task 2: prefill-guided domain-warm VRAM seeding + per-layer RAM retention.
    //   SLENDER_NC_PREFILL_VRAM_SEED=0 opts out for clean A/B.  `prefill_expert_counts` accumulates exact per
    //   (MoE ordinal, expert) activation counts across the prompt; the epilogue after the borrowed VRAM tail is
    //   released pins the top experts of every layer in RAM, then bulk-seeds the top `vram_slots` experts into VRAM.
    bool prefill_seed_enabled = false;
    std::vector<uint32_t> prefill_expert_counts;   // [n_moe_blocks * num_experts]
    bool prefill_counts_dirty = false;
    bool prefill_seeded = false;
    bool prefill_borrowed_tail = false;   // set when a prefill chunk borrowed the VRAM tail (C > 512)
    double prefill_seed_ms = 0.0;
    uint64_t prefill_seed_h2d_bytes = 0;
    uint64_t prefill_seed_from_ram = 0;
    uint64_t prefill_seed_from_ssd = 0;
    uint64_t prefill_seed_nvme = 0;
    int seed_recent = 0;                  // SLENDER_NC_SEED_RECENT: recency window (tokens); 0 = whole prompt only
    int seed_recent_w = 1;                // SLENDER_NC_SEED_RECENT_W: blend weight of the recency-window rate
    std::vector<uint32_t> recent_expert_counts;   // [n_moe_blocks * num_experts] counts over the last seed_recent tokens
    uint64_t prefill_tokens_counted = 0;  // prompt tokens counted into prefill_expert_counts (for rate normalisation)
    std::vector<uint32_t> decode_expert_counts;   // [n_moe_blocks * num_experts] decode routing stats (reporting only)
    uint64_t decode_requests = 0;
    uint64_t decode_vram_hits_base = 0;   // pager.vram_hits() at the end of the prefill seed epilogue
    uint64_t decode_nvme_base = 0;        // pager.nvme_reads() at the end of prefill (decode I/O attribution)
    uint64_t decode_ram_hits_base = 0;    // pager.ram_hits() at the end of prefill
    // Phase 3A.7: decode-only fused elementwise kernels (embed+3 copies, post-mixer write+FFN RMSNorm,
    // post-FFN write+next mixer RMSNorm, moe_tail copy+scale_add). SLENDER_NC_FUSED_MISC=0 disables them
    // for A/B measurement or parity bisection; default ON.
    bool use_fused_misc = true;
    // Phase 3A.7: short-context indexer bypass (identity selection while seq_len <= dsa_topk).
    // SLENDER_NC_IDX_BYPASS=0 disables it for A/B or parity bisection; default ON.
    bool use_idx_bypass = true;
    struct FullTokGraphEntry {
        int key = 0;
        cudaGraphExec_t exec = nullptr;
    };
    std::vector<FullTokGraphEntry> full_tok_graphs;
    int32_t* d_tok_pos = nullptr;
    int32_t* d_argmax = nullptr;
    int32_t* h_tok_pos = nullptr;
    int32_t* h_argmax = nullptr;
    // Phase 3A.7: pinned logits staging for the generic-geometry full-token graph (local synth). The graph
    // captures a D2H logits copy so FULL_GRAPH=0/1 can be compared bitwise; stays nullptr for 16x256 (real
    // 95B keeps its argmax-only graph, unchanged).
    float* h_logits_pinned = nullptr;
    float* latent = nullptr;
    float* expert_mid = nullptr;
    float* expert_act = nullptr;
    float* expert_out = nullptr;
    float* routed_sum = nullptr;
    float* routed_normed = nullptr;
    float* routed_out = nullptr;
    float* shared_mid = nullptr;
    float* shared_out = nullptr;
    uint8_t* quant_qbytes = nullptr;
    uint8_t* quant_scales = nullptr;
    uint8_t* cs_w1_dev = nullptr;
    uint8_t* cs_w2_dev = nullptr;
    size_t cs_w1_bytes = 0;
    size_t cs_w2_bytes = 0;
    std::vector<uint8_t> cs_w1_host;
    std::vector<uint8_t> cs_w2_host;
    float* logits_dev = nullptr;

    NcTensorDump dump;

    // Persistent prefill arena + pinned staging buffers (allocated lazily on first chunk, reused across chunks).
    struct PrefillArena {
        int cap_c = 0;
        std::vector<void*> dev_ptrs;
        std::vector<void*> host_pinned_ptrs;
        float *c_S0 = nullptr, *c_S1 = nullptr, *c_S2 = nullptr;
        float *c_read = nullptr, *c_h_mix = nullptr, *c_h_sc = nullptr, *c_h_ffn = nullptr;
        float *c_update = nullptr, *c_mixer_out = nullptr;
        float *c_router_logits = nullptr, *c_router_weights = nullptr;
        int32_t *c_router_ids = nullptr, *c_flat_ids = nullptr;
        float *c_flat_weights = nullptr;
        float *c_latent = nullptr, *c_routed_sum = nullptr, *c_routed_normed = nullptr;
        float *c_routed_out = nullptr, *c_shared_out = nullptr;
        float *c_bucket_x = nullptr, *c_bucket_y = nullptr;
        // Aliased big scratch buffers (GDP conv_dim, Dense FFN dense_ffn_dim, Shared/Bucket EH never overlap!).
        float *c_work_a = nullptr;
        float *c_work_b = nullptr;
        float *c_ggate = nullptr, *c_gdecay = nullptr, *c_gbeta = nullptr;
        float *c_gdpo = nullptr, *c_gdpnorm = nullptr;
        float *c_sq = nullptr, *c_sk = nullptr, *c_sv = nullptr, *c_sattn = nullptr;
        uint16_t* c_embed_dev = nullptr;
        // NC-2b: Fixed-cap batched GDP tile scratch (T_gdp <= 512; zero growth with C_win).
        int cap_gdp_tile = 0;
        float *gdp_conv_tile = nullptr;
        float *gdp_qkn_tile = nullptr;
        float *gdp_gbeta_tile = nullptr;
        // NC-2b: Fixed-tile batched DSA indexer + parallel top-k scratch.
        uint8_t* idx_qbytes_tile = nullptr;
        float* idx_wprime_tile = nullptr;
        int32_t* idx_ids_tile = nullptr;
        float* scores_tile = nullptr;
        int cap_scores_ld = 0;
        // Phase 1b: Batched sparse-attn/indexer tile scratch + Tensor Core E4M3->BF16 buffers.
        float* idx_qin_tile = nullptr;
        float* idx_qraw_tile = nullptr;
        float* idx_kraw_tile = nullptr;
        float* idx_w_tile = nullptr;
        uint16_t* idx_k_bf16_cache = nullptr;
        int cap_k_bf16_ld = 0;
        uint16_t* idx_q_bf16_scratch = nullptr;
        float* idx_dots_scratch = nullptr;
        size_t cap_dots_f32 = 0;
        // Phase 1b: Cached unpacked pal12 GDP weight matrices (unpack once per layer per C_win).
        uint16_t* gdp_layer_bf16 = nullptr;
        size_t cap_gdp_layer_bf16 = 0;
        // Phase 1b+: Split-K (kSplits=8) scratch for MQA-shared sparse attention (2.02 MiB at tq=16).
        float* sp_split_scratch = nullptr;

        int32_t* h_rids = nullptr;
        float* h_rwts = nullptr;
        int32_t* h_flat_ids = nullptr;
        float* h_flat_wts = nullptr;
        uint16_t* h_embed_stage = nullptr;

        void release() {
            for (void* p : dev_ptrs) cudaFree(p);
            dev_ptrs.clear();
            for (void* p : host_pinned_ptrs) cudaFreeHost(p);
            host_pinned_ptrs.clear();
            c_S0 = c_S1 = c_S2 = nullptr;
            c_read = c_h_mix = c_h_sc = c_h_ffn = nullptr;
            c_update = c_mixer_out = nullptr;
            c_router_logits = c_router_weights = nullptr;
            c_router_ids = c_flat_ids = nullptr;
            c_flat_weights = nullptr;
            c_latent = c_routed_sum = c_routed_normed = nullptr;
            c_routed_out = c_shared_out = nullptr;
            c_bucket_x = c_bucket_y = nullptr;
            c_work_a = c_work_b = nullptr;
            c_ggate = c_gdecay = c_gbeta = nullptr;
            c_gdpo = c_gdpnorm = nullptr;
            c_sq = c_sk = c_sv = c_sattn = nullptr;
            c_embed_dev = nullptr;
            gdp_conv_tile = gdp_qkn_tile = gdp_gbeta_tile = nullptr;
            cap_gdp_tile = 0;
            idx_qbytes_tile = nullptr;
            idx_wprime_tile = nullptr;
            idx_ids_tile = nullptr;
            scores_tile = nullptr;
            cap_scores_ld = 0;
            idx_qin_tile = idx_qraw_tile = idx_kraw_tile = idx_w_tile = nullptr;
            idx_k_bf16_cache = nullptr;
            cap_k_bf16_ld = 0;
            idx_q_bf16_scratch = nullptr;
            idx_dots_scratch = nullptr;
            cap_dots_f32 = 0;
            gdp_layer_bf16 = nullptr;
            cap_gdp_layer_bf16 = 0;
            sp_split_scratch = nullptr;
            h_rids = nullptr;
            h_rwts = nullptr;
            h_flat_ids = nullptr;
            h_flat_wts = nullptr;
            h_embed_stage = nullptr;
            cap_c = 0;
        }
    } prefill_arena;

    ~Impl() {
        // NC-4: stop the P-core worker threads first so no pool thread can touch pinned RAM during teardown.
        cpu_pool.reset();
        // Phase 3B.5c Task 3: stop the E-core gather workers before freeing the pinned RAM KV arena / staging.
        ram_kv_pool.reset();
        if (h_latent_pinned) { cudaFreeHost(h_latent_pinned); h_latent_pinned = nullptr; }
        if (h_cpu_partial) { cudaFreeHost(h_cpu_partial); h_cpu_partial = nullptr; d_cpu_partial = nullptr; }
        if (ev_latent) { cudaEventDestroy(ev_latent); ev_latent = nullptr; }
        if (decode_profile && dp_tokens > 0) {
            const double inv = 1.0 / (double) dp_tokens;
            double gpu_sum = 0.0;
            for (int i = 0; i < DP_COUNT; ++i) gpu_sum += dp_ms[i];
            const double gap_ms = dp_wall_ms - gpu_sum;
            const double resid_ms = dp_wall_ms - (gpu_sum + gap_ms);
            const double rk_tok = rk_tokens > 0 ? (double) rk_tokens : 1.0;
            std::fprintf(stderr,
                         "\n[NC_DECODE_PROFILE] tokens=%llu wall=%.3f ms/tok (%.2f tok/s) gpu_span=%.3f ms/tok gpu_sum=%.3f ms/tok\n"
                         "  gdp_proj        : %7.3f ms/tok\n"
                         "  gdp_rec         : %7.3f ms/tok\n"
                         "  attn_proj       : %7.3f ms/tok\n"
                         "  attn_idx_topk   : %7.3f ms/tok\n"
                         "  attn_sp         : %7.3f ms/tok\n"
                         "  dense           : %7.3f ms/tok\n"
                         "  moe_router_sync : %7.3f ms/tok (cpu_sync=%.3f)\n"
                         "  moe_shared      : %7.3f ms/tok\n"
                         "  moe_expert_gpu  : %7.3f ms/tok\n"
                         "  moe_tail        : %7.3f ms/tok\n"
                         "  moe_pager_h2d   : %7.3f ms/tok (cpu_pager_wall=%.3f)\n"
                         "  cpu_expert_wait : %7.3f ms/tok (cpu_layer_wall=%.3f)\n"
                         "  lmhead          : %7.3f ms/tok\n"
                         "  misc            : %7.3f ms/tok\n"
                         "  graph_seg       : %7.3f ms/tok (local graph segments; graphs on)\n"
                         "  ram_kv          : %7.3f ms/tok (gather=%.3f wait_event=%.3f h2d=%.3f ms/tok; "
                         "layers/tok=%.1f, h2d_MB/tok=%.2f)\n"
                         "  host_launch_gap : %7.3f ms/tok (wall - gpu_sum; resid=%.3f%%)\n"
                         "  launches/tok    : %.1f (graph_launches=%.1f, graph_inner_kernels=%.1f, syncs/tok=%.1f)\n",
                         (unsigned long long) dp_tokens,
                         dp_wall_ms * inv,
                         dp_wall_ms > 0.0 ? (1000.0 * (double) dp_tokens / dp_wall_ms) : 0.0,
                         dp_span_ms * inv,
                         gpu_sum * inv,
                         dp_ms[DP_GDP_PROJ] * inv,
                         dp_ms[DP_GDP_REC] * inv,
                         dp_ms[DP_ATTN_PROJ] * inv,
                         dp_ms[DP_ATTN_IDX_TOPK] * inv,
                         dp_ms[DP_ATTN_SP] * inv,
                         dp_ms[DP_DENSE] * inv,
                         dp_ms[DP_MOE_ROUTER] * inv, dp_router_cpu_ms * inv,
                         dp_ms[DP_MOE_SHARED] * inv,
                         dp_ms[DP_MOE_EXPERT_GPU] * inv,
                         dp_ms[DP_MOE_TAIL] * inv,
                         dp_ms[DP_MOE_PAGER_H2D] * inv, dp_pager_cpu_ms * inv,
                         dp_ms[DP_CPU_EXPERT_WAIT] * inv, dp_cpu_wall_ms * inv,
                         dp_ms[DP_LMHEAD] * inv,
                         dp_ms[DP_MISC] * inv,
                         dp_ms[DP_GRAPH_SEG] * inv,
                         dp_ms[DP_RAM_KV] * inv, rk_gather_ms / rk_tok, rk_wait_ms / rk_tok, rk_h2d_ms / rk_tok,
                         (double) rk_layers / rk_tok, (double) rk_h2d_bytes / rk_tok / (1024.0 * 1024.0),
                         gap_ms * inv,
                         dp_wall_ms > 0.0 ? (100.0 * resid_ms / dp_wall_ms) : 0.0,
                         (double) dp_launches * inv,
                         (double) dp_graph_launches * inv,
                         (double) dp_graph_kernels * inv,
                         (double) dp_syncs * inv);
        }
        // Phase 3B.5c P9: P9 rows belong under [NC_DECODE_PROFILE] when both are on; the machine-readable [P9_CPU]
        // line is always printed when P9 is enabled (SLENDER_NC_CPU_PROF=1 or SLENDER_NC_DECODE_PROFILE=1).
        if (decode_profile && cpu_prof && p9_layers > 0) p9_print_rows(stderr);
        if (cpu_prof && p9_layers > 0) p9_print_line(stderr);
        // Phase 3B.5a reporting: actual decode VRAM hit rate of the prefill seed vs. the oracle coverage of the same
        // VRAM slot budget over the experts decode actually chose.
        if (prefill_seed_enabled && decode_requests > 0 && pager.is_open() &&
            (int) decode_expert_counts.size() == cfg.n_moe_blocks * cfg.num_experts) {
            const uint64_t dhits = pager.vram_hits() - decode_vram_hits_base;
            const NcPrefillSeedPlan dp = nc_build_prefill_seed_plan(decode_expert_counts.data(), cfg.n_moe_blocks,
                                                                    cfg.num_experts, pager.vram_slots(),
                                                                    (int) pager.ram_slots());
            const double actual = 100.0 * (double) dhits / (double) decode_requests;
            const double oracle =
                dp.total_counts > 0 ? 100.0 * (double) dp.vram_predicted_hits / (double) dp.total_counts : 0.0;
            const uint64_t dnvme = pager.nvme_reads() > decode_nvme_base ? pager.nvme_reads() - decode_nvme_base : 0;
            const uint64_t dram =
                pager.ram_hits() > decode_ram_hits_base ? pager.ram_hits() - decode_ram_hits_base : 0;
            std::fprintf(stderr,
                         "nemochonk: decode routing: vram hits %llu/%llu = %.1f%%; oracle top-%d coverage %.1f%%; "
                         "decode nvme reads %llu, ram hits %llu; seed-recent=%d\n",
                         (unsigned long long) dhits, (unsigned long long) decode_requests, actual, pager.vram_slots(),
                         oracle, (unsigned long long) dnvme, (unsigned long long) dram, seed_recent);
        }
        // Phase 3B.5b: GPU lookahead + async promotion diagnostics (gate tuning / A-B accounting).
        if (lookahead_live && la_stat_tokens > 0) {
            const double rec_mb = (double) expert_layout.record_bytes / (1024.0 * 1024.0);
            const double toks = (double) la_stat_tokens;
            const uint64_t over = la_stat_cold > la_stat_cold_used ? la_stat_cold - la_stat_cold_used : 0;
            std::fprintf(stderr,
                         "nemochonk: lookahead: K=%d min_score=%.3f margin=%.3f layers=%llu pred=%llu gated_out=%llu "
                         "used=%llu cold_reads=%llu cold_used=%llu cold_read_MB/tok=%.2f overfetch_MB/tok=%.2f\n",
                         lookahead_k, lookahead_min_score, lookahead_margin, (unsigned long long) la_stat_layers,
                         (unsigned long long) la_stat_pred, (unsigned long long) la_stat_gated,
                         (unsigned long long) la_stat_used, (unsigned long long) la_stat_cold,
                         (unsigned long long) la_stat_cold_used, (double) la_stat_cold * rec_mb / toks,
                         (double) over * rec_mb / toks);
        }
        if (vram_promote_enabled && la_stat_tokens > 0) {
            std::fprintf(stderr,
                         "nemochonk: async VRAM promotion: promoted %llu experts (%.1f MB H2D), min_hits=%d, "
                         "max_per_tok=%d\n",
                         (unsigned long long) la_stat_promoted,
                         (double) la_stat_promoted_bytes / (1024.0 * 1024.0), vram_promote_min_hits,
                         vram_promote_max_per_tok);
        }
        // Phase 3B.5c Task 3: pinned-RAM KV decode accounting (gather / event wait / bulk H2D per token).
        if (ram_kv_enabled && rk_tokens > 0) {
            const double t = (double) rk_tokens;
            std::fprintf(stderr,
                         "nemochonk: NC-RAMKV decode: tokens=%llu layers=%llu (%.1f/tok) gathers=%llu gather=%.3f "
                         "ms/tok wait_event=%.3f ms/tok h2d=%.3f ms/tok h2d_MB/tok=%.2f (total %.1f MB) "
                         "mirror_d2h=%.1f ms\n",
                         (unsigned long long) rk_tokens, (unsigned long long) rk_layers, (double) rk_layers / t,
                         (unsigned long long) rk_gathers, rk_gather_ms / t, rk_wait_ms / t, rk_h2d_ms / t,
                         (double) rk_h2d_bytes / t / (1024.0 * 1024.0),
                         (double) rk_h2d_bytes / (1024.0 * 1024.0), rk_mirror_d2h_ms);
        }
        for (DecodeProfSpan& sp : dp_spans) {
            if (sp.ev0) cudaEventDestroy(sp.ev0);
            if (sp.ev1) cudaEventDestroy(sp.ev1);
        }
        dp_spans.clear();
        if (dp_tok_ev0) { cudaEventDestroy(dp_tok_ev0); dp_tok_ev0 = nullptr; }
        if (dp_tok_ev1) { cudaEventDestroy(dp_tok_ev1); dp_tok_ev1 = nullptr; }
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (h_mapped_rids) { cudaFreeHost(h_mapped_rids); h_mapped_rids = nullptr; d_mapped_rids = nullptr; }
        if (h_mapped_rwts) { cudaFreeHost(h_mapped_rwts); h_mapped_rwts = nullptr; d_mapped_rwts = nullptr; }
        if (h_mapped_rseq) { cudaFreeHost(h_mapped_rseq); h_mapped_rseq = nullptr; d_mapped_rseq = nullptr; }
        if (h_tok_pos) { cudaFreeHost(h_tok_pos); h_tok_pos = nullptr; }
        if (h_argmax) { cudaFreeHost(h_argmax); h_argmax = nullptr; }
        if (h_logits_pinned) { cudaFreeHost(h_logits_pinned); h_logits_pinned = nullptr; }
        // Phase 3B.5c Task 3: pinned RAM KV arena / staging / mapped selected + prefill event (mirror/scratch/iota
        // are device allocations freed through `allocs` below; the mirror may already be freed at finalize).
        if (h_ram_kv) { cudaFreeHost(h_ram_kv); h_ram_kv = nullptr; d_ram_kv = nullptr; }
        if (h_ram_kv_stage) { cudaFreeHost(h_ram_kv_stage); h_ram_kv_stage = nullptr; }
        if (h_ram_kv_sel) { cudaFreeHost(h_ram_kv_sel); h_ram_kv_sel = nullptr; d_ram_kv_sel = nullptr; }
        if (ev_ram_pre) { cudaEventDestroy(ev_ram_pre); ev_ram_pre = nullptr; }
        for (FullTokGraphEntry& fe : full_tok_graphs) {
            if (fe.exec != nullptr) cudaGraphExecDestroy(fe.exec);
        }
        full_tok_graphs.clear();
        prefill_arena.release();
        for (cudaGraphExec_t g : gdp_graphs) {
            if (g != nullptr) cudaGraphExecDestroy(g);
        }
        gdp_graphs.clear();
        for (cudaGraphExec_t g : ffn_graphs) {
            if (g != nullptr) cudaGraphExecDestroy(g);
        }
        ffn_graphs.clear();
        for (LocalGraphEntry& e : lg_front) {
            if (e.exec != nullptr) cudaGraphExecDestroy(e.exec);
        }
        lg_front.clear();
        for (LocalGraphEntry& e : lg_mix) {
            if (e.exec != nullptr) cudaGraphExecDestroy(e.exec);
        }
        lg_mix.clear();
        for (LocalGraphEntry& e : lg_whole) {
            if (e.exec != nullptr) cudaGraphExecDestroy(e.exec);
        }
        lg_whole.clear();
        for (LocalGraphEntry& e : lg_lmhead) {
            if (e.exec != nullptr) cudaGraphExecDestroy(e.exec);
        }
        lg_lmhead.clear();
        for (LocalGraphEntry& e : lg_ram_pre) {
            if (e.exec != nullptr) cudaGraphExecDestroy(e.exec);
        }
        lg_ram_pre.clear();
        for (LocalGraphEntry& e : lg_ram_post) {
            if (e.exec != nullptr) cudaGraphExecDestroy(e.exec);
        }
        lg_ram_post.clear();
        if (h_la_ids) { cudaFreeHost(h_la_ids); h_la_ids = nullptr; d_la_ids = nullptr; }
        if (h_la_scores) { cudaFreeHost(h_la_scores); h_la_scores = nullptr; d_la_scores = nullptr; }
        if (pal12_unpack_dev != nullptr) {
            cudaFree(pal12_unpack_dev);
            pal12_unpack_dev = nullptr;
            pal12_unpack_cap = 0;
        }
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    bool alloc_f32(size_t n, float** out, std::string& err) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
            err = "NEMOCHONK: cudaMalloc failed (float buffer)";
            return false;
        }
        allocs.push_back(p);
        *out = static_cast<float*>(p);
        return true;
    }

    bool alloc_u8(size_t n, uint8_t** out, std::string& err) {
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) {
            err = "NEMOCHONK: cudaMalloc failed (byte buffer)";
            return false;
        }
        allocs.push_back(p);
        *out = static_cast<uint8_t*>(p);
        return true;
    }

    bool upload_f32(const std::vector<float>& host, float** out, std::string& err) {
        if (!alloc_f32(host.size(), out, err)) return false;
        if (!host.empty()) {
            const cudaError_t e = cudaMemcpy(*out, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) {
                err = std::string("NEMOCHONK: weight upload failed: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

    bool upload_u8_raw(const uint8_t* data, size_t n, uint8_t** out, std::string& err) {
        if (!alloc_u8(n, out, err)) return false;
        if (n != 0) {
            const cudaError_t e = cudaMemcpy(*out, data, n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) {
                err = std::string("NEMOCHONK: weight upload failed: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

    bool upload_u8(const std::vector<uint8_t>& host, uint8_t** out, std::string& err) {
        return upload_u8_raw(host.data(), host.size(), out, err);
    }

    bool alloc_u16(size_t n, uint16_t** out, std::string& err) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(uint16_t)) != cudaSuccess) {
            err = "NEMOCHONK: cudaMalloc failed (bf16 buffer)";
            return false;
        }
        allocs.push_back(p);
        *out = static_cast<uint16_t*>(p);
        return true;
    }

    bool upload_pal12(const NcPal12Host& hp, NcPal12Dev& dp, std::string& err) {
        dp = NcPal12Dev{};
        dp.in = hp.in;
        dp.out = hp.out;
        if (!upload_u8(hp.sm, &dp.sm, err)) return false;
        if (!upload_u8(hp.e4, &dp.e4, err)) return false;
        void* p_pal = nullptr;
        if (cudaMalloc(&p_pal, 16 * sizeof(uint32_t)) != cudaSuccess) {
            err = "NEMOCHONK: cudaMalloc failed (pal12 palette)";
            return false;
        }
        allocs.push_back(p_pal);
        if (cudaMemcpy(p_pal, hp.pal32, 16 * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "NEMOCHONK: pal12 palette upload failed";
            return false;
        }
        dp.pal32 = static_cast<uint32_t*>(p_pal);
        void* p_off = nullptr;
        if (cudaMalloc(&p_off, hp.esc_off.size() * sizeof(uint32_t)) != cudaSuccess) {
            err = "NEMOCHONK: cudaMalloc failed (pal12 esc_off)";
            return false;
        }
        allocs.push_back(p_off);
        if (cudaMemcpy(p_off, hp.esc_off.data(), hp.esc_off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            err = "NEMOCHONK: pal12 esc_off upload failed";
            return false;
        }
        dp.esc_off = static_cast<uint32_t*>(p_off);
        if (!hp.esc_col.empty()) {
            void* p_col = nullptr;
            if (cudaMalloc(&p_col, hp.esc_col.size() * sizeof(uint32_t)) != cudaSuccess) {
                err = "NEMOCHONK: cudaMalloc failed (pal12 esc_col)";
                return false;
            }
            allocs.push_back(p_col);
            if (cudaMemcpy(p_col, hp.esc_col.data(), hp.esc_col.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
                err = "NEMOCHONK: pal12 esc_col upload failed";
                return false;
            }
            dp.esc_col = static_cast<uint32_t*>(p_col);
            if (!upload_u8(hp.esc_exp, &dp.esc_exp, err)) return false;
        }
        return true;
    }

    bool read_upload_gdp_mat(const NemochonkCheckpoint& ck, const std::string& name, int out_dim, int in_dim,
                             uint16_t** raw_out, NcPal12Dev& pal_out, std::string& err) {
        std::vector<uint16_t> host;
        if (!read_host_bf16_bits(ck, name, {out_dim, in_dim}, host, err)) return false;
        if (use_pal12 && (in_dim % 16) == 0) {
            NcPal12Host hp;
            if (!nc_pal12_pack(host.data(), in_dim, out_dim, hp, err)) return false;
            return upload_pal12(hp, pal_out, err);
        }
        return upload_u16(host, raw_out, err);
    }

    // NC-4 / P6.1: one contiguous device allocation for all 7 lossless PAL12 GDP matrices of a layer.
    // Before NC-4 each matrix used 5-6 cudaMalloc calls (sm, e4, palette, esc_off, esc_col, esc_exp), and WDDM rounds
    // every allocation > 1 MiB up to the next 2 MiB multiple, which wasted ~306 MiB (~90 VRAM slots) across 32 layers.
    // One arena per layer keeps the exact same lossless bytes with a single 2 MiB rounding step per layer.  Every
    // sub-buffer is 256 B aligned, so all kernel vector loads and pointer arithmetic are unchanged.
    struct GdpMatSpec {
        const char* suffix;
        int out_dim;
        int in_dim;
        uint16_t** raw;
        NcPal12Dev* pal;
    };

    bool read_upload_gdp_layer(const NemochonkCheckpoint& ck, const std::string& mpre, int H, int heads, int Hh,
                               GdpW& g, std::string& err) {
        GdpSpecDims dims[7];
        gdp_mat_dims(cfg, dims);
        GdpMatSpec specs[7] = {
            {dims[0].suffix, dims[0].out_dim, dims[0].in_dim, &g.wq, &g.wq_pal},
            {dims[1].suffix, dims[1].out_dim, dims[1].in_dim, &g.wk, &g.wk_pal},
            {dims[2].suffix, dims[2].out_dim, dims[2].in_dim, &g.wv, &g.wv_pal},
            {dims[3].suffix, dims[3].out_dim, dims[3].in_dim, &g.wo_gate, &g.wo_gate_pal},
            {dims[4].suffix, dims[4].out_dim, dims[4].in_dim, &g.wo, &g.wo_pal},
            {dims[5].suffix, dims[5].out_dim, dims[5].in_dim, &g.w_decay, &g.w_decay_pal},
            {dims[6].suffix, dims[6].out_dim, dims[6].in_dim, &g.w_beta, &g.w_beta_pal},
        };
        bool all_pal = use_pal12;
        for (const GdpMatSpec& s : specs) all_pal = all_pal && ((s.in_dim % 16) == 0);
        if (!all_pal) {
            // PAL12 off or a shape in_dim % 16 != 0: per-matrix upload, exactly the pre-NC-4 path.
            for (const GdpMatSpec& s : specs) {
                if (!read_upload_gdp_mat(ck, mpre + s.suffix, s.out_dim, s.in_dim, s.raw, *s.pal, err)) return false;
            }
            return true;
        }
        auto ms_since = [](std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        // ---- Phase 3B.5a warm path: upload the validated sidecar arena directly (bitwise identical to the cold
        // pack; the payload checksum was verified in load_weights before any layer is reached). ----
        if (pal12_cache_hit && pal12_reader != nullptr) {
            const uint32_t li = pal12_layer_cursor;
            if (li >= pal12_reader->layers()) {
                err = "NEMOCHONK: PAL12 sidecar cache has too few layers";
                return false;
            }
            const NcPal12LayerMeta& lm = pal12_reader->layer(li);
            if (lm.mats.size() != 7 || lm.arena_bytes == 0) {
                err = "NEMOCHONK: PAL12 sidecar cache layer metadata invalid";
                return false;
            }
            for (int i = 0; i < 7; ++i) {
                if (lm.mats[(size_t) i].in != specs[i].in_dim || lm.mats[(size_t) i].out != specs[i].out_dim) {
                    err = "NEMOCHONK: PAL12 sidecar cache shape mismatch";
                    return false;
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            void* arena = nullptr;
            if (cudaMalloc(&arena, (size_t) lm.arena_bytes) != cudaSuccess) {
                err = "NEMOCHONK: cudaMalloc failed (pal12 layer arena)";
                return false;
            }
            allocs.push_back(arena);
            if (cudaMemcpy(arena, pal12_reader->layer_arena(li), (size_t) lm.arena_bytes, cudaMemcpyHostToDevice) !=
                cudaSuccess) {
                err = "NEMOCHONK: pal12 layer arena upload failed";
                return false;
            }
            uint8_t* base = static_cast<uint8_t*>(arena);
            for (int i = 0; i < 7; ++i) {
                const NcPal12MatMeta& mm = lm.mats[(size_t) i];
                NcPal12Dev& d = *specs[i].pal;
                d = NcPal12Dev{};
                d.in = mm.in;
                d.out = mm.out;
                d.sm = base + mm.sm_off;
                d.e4 = base + mm.e4_off;
                d.pal32 = reinterpret_cast<uint32_t*>(base + mm.pal_off);
                d.esc_off = reinterpret_cast<uint32_t*>(base + mm.off_off);
                d.esc_col = mm.esc_col_count ? reinterpret_cast<uint32_t*>(base + mm.col_off) : nullptr;
                d.esc_exp = mm.esc_exp_count ? (base + mm.exp_off) : nullptr;
            }
            pal12_upload_ms += ms_since(t0);
            ++pal12_layer_cursor;
            ++pal12_layers_loaded;
            return true;
        }
        // ---- cold path: read the 7 BF16 matrices, pack, assemble the coalesced arena, upload, write the sidecar ----
        constexpr size_t kSubAlign = 256;
        auto up = [](size_t v) { return (v + kSubAlign - 1) & ~(kSubAlign - 1); };
        std::vector<NcPal12Host> hp(7);
        for (int i = 0; i < 7; ++i) {
            const auto tr0 = std::chrono::steady_clock::now();
            std::vector<uint16_t> host;
            if (!read_host_bf16_bits(ck, mpre + specs[i].suffix, {specs[i].out_dim, specs[i].in_dim}, host, err))
                return false;
            const auto tr1 = std::chrono::steady_clock::now();
            if (!nc_pal12_pack(host.data(), specs[i].in_dim, specs[i].out_dim, hp[(size_t) i], err)) return false;
            pal12_read_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
            pal12_pack_ms += ms_since(tr1);
        }
        struct Slice {
            size_t sm = 0, e4 = 0, pal = 0, off = 0, col = 0, exp = 0;
        };
        Slice sl[7];
        size_t cursor = 0;
        for (int i = 0; i < 7; ++i) {
            const NcPal12Host& h = hp[(size_t) i];
            Slice& s = sl[i];
            cursor = up(cursor);
            s.sm = cursor;
            cursor = up(cursor + h.sm.size());
            s.e4 = cursor;
            cursor = up(cursor + h.e4.size());
            s.pal = cursor;
            cursor = up(cursor + 16 * sizeof(uint32_t));
            s.off = cursor;
            cursor = up(cursor + h.esc_off.size() * sizeof(uint32_t));
            s.col = cursor;
            cursor = up(cursor + h.esc_col.size() * sizeof(uint32_t));
            s.exp = cursor;
            cursor = up(cursor + h.esc_exp.size());
        }
        // Assemble the exact arena bytes in host memory: one H2D, and the sidecar stores these same bytes.
        std::vector<uint8_t> arena_host(cursor, 0);
        for (int i = 0; i < 7; ++i) {
            const NcPal12Host& h = hp[(size_t) i];
            const Slice& s = sl[i];
            auto put = [&](size_t off, const void* src, size_t bytes) {
                if (bytes != 0) std::memcpy(arena_host.data() + off, src, bytes);
            };
            put(s.sm, h.sm.data(), h.sm.size());
            put(s.e4, h.e4.data(), h.e4.size());
            put(s.pal, h.pal32, 16 * sizeof(uint32_t));
            put(s.off, h.esc_off.data(), h.esc_off.size() * sizeof(uint32_t));
            put(s.col, h.esc_col.data(), h.esc_col.size() * sizeof(uint32_t));
            put(s.exp, h.esc_exp.data(), h.esc_exp.size());
        }
        const auto tu0 = std::chrono::steady_clock::now();
        void* arena = nullptr;
        if (cursor == 0 || cudaMalloc(&arena, cursor) != cudaSuccess) {
            err = "NEMOCHONK: cudaMalloc failed (pal12 layer arena)";
            return false;
        }
        allocs.push_back(arena);
        if (cudaMemcpy(arena, arena_host.data(), cursor, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "NEMOCHONK: pal12 layer arena upload failed";
            return false;
        }
        uint8_t* base = static_cast<uint8_t*>(arena);
        for (int i = 0; i < 7; ++i) {
            const NcPal12Host& h = hp[(size_t) i];
            const Slice& s = sl[i];
            NcPal12Dev& d = *specs[i].pal;
            d = NcPal12Dev{};
            d.in = h.in;
            d.out = h.out;
            d.sm = base + s.sm;
            d.e4 = base + s.e4;
            d.pal32 = reinterpret_cast<uint32_t*>(base + s.pal);
            d.esc_off = reinterpret_cast<uint32_t*>(base + s.off);
            d.esc_col = h.esc_col.empty() ? nullptr : reinterpret_cast<uint32_t*>(base + s.col);
            d.esc_exp = h.esc_exp.empty() ? nullptr : (base + s.exp);
        }
        pal12_upload_ms += ms_since(tu0);
        if (pal12_writer != nullptr) {
            NcPal12LayerMeta lm;
            lm.arena_bytes = (uint64_t) cursor;
            lm.mats.resize(7);
            for (int i = 0; i < 7; ++i) {
                const NcPal12Host& h = hp[(size_t) i];
                const Slice& s = sl[i];
                NcPal12MatMeta& mm = lm.mats[(size_t) i];
                mm.in = h.in;
                mm.out = h.out;
                std::memcpy(mm.pal32, h.pal32, sizeof(mm.pal32));
                mm.sm_off = s.sm;
                mm.e4_off = s.e4;
                mm.pal_off = s.pal;
                mm.off_off = s.off;
                mm.col_off = s.col;
                mm.exp_off = s.exp;
                mm.esc_col_count = (uint64_t) h.esc_col.size();
                mm.esc_exp_count = (uint64_t) h.esc_exp.size();
            }
            std::string werr;
            if (!pal12_writer->add_layer(lm, arena_host.data(), cursor, werr)) {
                std::fprintf(stderr, "nemochonk: PAL12 sidecar cache write skipped: %s\n", werr.c_str());
                pal12_writer->abandon();
                pal12_writer.reset();
            }
        }
        ++pal12_layer_cursor;
        ++pal12_layers_loaded;
        return true;
    }

    // Phase 3B.5a Task 2 helpers -----------------------------------------------------------------------------------
    // Top-`retain` experts of one MoE layer from the cumulative prefill counts (count desc, expert id asc), pinned in
    // the RAM cache as sticky so later layers' streaming cannot evict them.  Called at the end of each MoE layer's
    // prefill stage, when every expert this layer used is still RAM-resident, so no SSD read is issued.
    bool pin_prefill_ram_layer(int ordinal, std::string& err) {
        if (!prefill_seed_enabled || ordinal < 0 || ordinal >= cfg.n_moe_blocks || pager.ram_slots() == 0) return true;
        const int E = cfg.num_experts;
        int retain = 0;
        nc_prefill_seed_quota(cfg.n_moe_blocks, E, (int) pager.ram_slots(), nullptr, &retain);
        if (retain <= 0) return true;
        const uint32_t* row = prefill_expert_counts.data() + (size_t) ordinal * (size_t) E;
        std::vector<int> ids;
        ids.reserve((size_t) E);
        for (int e = 0; e < E; ++e) {
            if (row[e] > 0) ids.push_back(e);
        }
        if (ids.empty()) return true;
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            if (row[a] != row[b]) return row[a] > row[b];
            return a < b;
        });
        if ((int) ids.size() > retain) ids.resize((size_t) retain);
        std::vector<int32_t> blocks(ids.size(), (int32_t) ordinal);
        std::vector<int32_t> experts(ids.begin(), ids.end());
        int resident = 0;
        if (!pager.pin_ram_retained(blocks.data(), experts.data(), (int) blocks.size(), /*load_missing=*/false,
                                    &resident, err))
            return false;
        return true;
    }

    // Epilogue after the borrowed VRAM tail is released: pin the per-layer RAM retention set (loading anything
    // still missing), then bulk-seed the VRAM seed set from pinned RAM in one async H2D pass.  Call only when no GPU
    // work is in flight using the VRAM/RAM caches (right after the prefill stream sync, before decode).
    bool finish_prefill_seed(std::string& err) {
        if (!prefill_seed_enabled || !prefill_counts_dirty) return true;
        if (all_vram_preloaded || pager.ram_slots() == 0 || pager.vram_slots() <= 0) return true;
        if (!prefill_borrowed_tail) {
            // C <= 512: the prefill did not borrow the VRAM tail, so the normal prefill fetch path already populated
            // the VRAM cache from the prompt itself and the tiny prefill cannot evict far-layer RAM records.  Keep
            // that state (measured at ctx=32: 44.6% natural VRAM hits vs 25.9% for a count-ranked re-seed whose
            // top-46/layer is tie-biased at 32 prompt tokens) and drop the speculative sticky pins.
            pager.clear_ram_retained();
            prefill_counts_dirty = false;
            prefill_seeded = false;
            decode_vram_hits_base = pager.vram_hits();
            return true;
        }
        const int n_layers = cfg.n_moe_blocks;
        const int E = cfg.num_experts;
        if ((int) prefill_expert_counts.size() != n_layers * E) return true;
        const int vram_slots = pager.vram_slots();
        const int ram_slots = (int) pager.ram_slots();
        // MRC-aware selection score: per-token expert rate over the whole prompt, plus (when a recency window is
        // configured) `seed_recent_w` times the per-token rate over the prompt tail (domain drift hedge: the prompt
        // average and the state near the decode boundary are both evidence).  seed_recent==0 = whole prompt only.
        std::vector<uint32_t> scores = prefill_expert_counts;
        if (seed_recent > 0 && seed_recent_w > 0 && prefill_tokens_counted > 0 &&
            recent_expert_counts.size() == prefill_expert_counts.size()) {
            const uint64_t full_n = prefill_tokens_counted;
            const uint64_t rec_n = std::min<uint64_t>((uint64_t) seed_recent, full_n);
            for (size_t i = 0; i < scores.size(); ++i) {
                const uint64_t a = (uint64_t) prefill_expert_counts[i] * 4096ULL / full_n;
                const uint64_t b = (uint64_t) recent_expert_counts[i] * 4096ULL / rec_n;
                scores[i] = (uint32_t) std::min<uint64_t>(0xFFFFFFFFULL, a + (uint64_t) seed_recent_w * b);
            }
        }
        const NcPrefillSeedPlan plan = nc_build_prefill_seed_plan(scores.data(), n_layers, E, vram_slots, ram_slots);
        if (plan.total_counts == 0 || plan.vram_blocks.empty()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        // RAM retention: the per-layer top-V experts are seeded into VRAM (resident across all 28 layers); retain the
        // next `retain_extra` ranked experts of every layer in pinned RAM (sticky) so prefill can never leave a
        // layer's top-ranked experts evicted, and leave the rest of the 10 GiB cache to the decode streaming /
        // lookahead working set.  Measured: pinning the whole top-retain quota (91/layer = 2548 slots) left only 663
        // streaming slots and roughly doubled 32K / ctx32 decode time, because the synthetic prompt's routing and
        // the decode attractor differ (prompt-top ranks V..91 add little decode coverage).  The prefill phase pins
        // top-retain per layer while it is hot (pin_prefill_ram_layer), so the kept keys are already RAM-resident.
        constexpr int kRetainExtraPerLayer = 8;
        std::vector<uint8_t> in_vram((size_t) n_layers * (size_t) E, 0u);
        for (size_t i = 0; i < plan.vram_blocks.size(); ++i) {
            in_vram[(size_t) plan.vram_blocks[i] * (size_t) E + (size_t) plan.vram_experts[i]] = 1u;
        }
        std::vector<int> keep_mb;
        std::vector<int> keep_e;
        int kept_per_layer = 0;
        int cur_layer = -1;
        for (size_t i = 0; i < plan.ram_blocks.size(); ++i) {
            const int mb = plan.ram_blocks[i];
            const int e = plan.ram_experts[i];
            if (mb != cur_layer) {
                cur_layer = mb;
                kept_per_layer = 0;
            }
            if (kept_per_layer >= kRetainExtraPerLayer) continue;
            if (in_vram[(size_t) mb * (size_t) E + (size_t) e] != 0u) continue;
            keep_mb.push_back(mb);
            keep_e.push_back(e);
            ++kept_per_layer;
        }
        int resident = 0;
        pager.clear_ram_retained();
        if (!keep_mb.empty()) {
            if (!pager.pin_ram_retained(keep_mb.data(), keep_e.data(), (int) keep_mb.size(), /*load_missing=*/false,
                                        &resident, err))
                return false;
        }
        const uint64_t nvme_before = pager.nvme_reads();
        uint64_t h2d_bytes = 0;
        int from_ram = 0;
        int from_ssd = 0;
        // 3B.5b: cap post-prefill bulk seeding to min(vram_slots, unique prompt experts touched) and seed only
        // RAM-resident keys: a short/medium prompt never pulls cold SSD reads during seeding.
        int unique_touched = 0;
        for (uint32_t c : prefill_expert_counts)
            if (c > 0) ++unique_touched;
        const int seed_cap = std::min(vram_slots, unique_touched);
        int seed_count = (int) plan.vram_blocks.size();
        if (seed_count > seed_cap) seed_count = seed_cap;
        if (!pager.seed_vram_from_ram(plan.vram_blocks.data(), plan.vram_experts.data(), seed_count, err, stream,
                                      &h2d_bytes, &from_ram, &from_ssd, /*read_missing=*/false))
            return false;
        const double seed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        prefill_seed_ms += seed_ms;
        prefill_seed_h2d_bytes += h2d_bytes;
        prefill_seed_from_ram += (uint64_t) from_ram;
        prefill_seed_from_ssd += (uint64_t) from_ssd;
        prefill_seed_nvme += pager.nvme_reads() - nvme_before;
        prefill_seeded = true;
        prefill_counts_dirty = false;
        decode_vram_hits_base = pager.vram_hits();
        // Prompt coverage of the selected set under the raw whole-prompt counts (the domain-warm prediction) and the
        // oracle coverage of the same slot budget over the raw prompt counts.
        uint64_t raw_total = 0, raw_hits = 0, oracle_hits = 0;
        {
            const NcPrefillSeedPlan raw_plan =
                nc_build_prefill_seed_plan(prefill_expert_counts.data(), n_layers, E, vram_slots, ram_slots);
            raw_total = raw_plan.total_counts;
            oracle_hits = raw_plan.vram_predicted_hits;
            for (size_t i = 0; i < plan.vram_blocks.size(); ++i) {
                raw_hits += prefill_expert_counts[(size_t) plan.vram_blocks[i] * (size_t) E +
                                                   (size_t) plan.vram_experts[i]];
            }
        }
        const double hit_pct = raw_total > 0 ? 100.0 * (double) raw_hits / (double) raw_total : 0.0;
        std::fprintf(stderr,
                     "nemochonk: prefill seed: vram %d/%d slots in %.1f ms (%d from RAM, %d from SSD, %.2f GiB H2D, "
                     "nvme+%llu; unique touched %d); ram retained %d keys (%d non-VRAM/layer + top-V in VRAM); prompt coverage %.1f%% "
                     "(oracle prompt %.1f%%, recent=%d w=%d)\n",
                     seed_count, vram_slots, seed_ms, from_ram, from_ssd,
                     (double) h2d_bytes / (1024.0 * 1024.0 * 1024.0), (unsigned long long) prefill_seed_nvme,
                     unique_touched, resident,
                     kRetainExtraPerLayer, hit_pct,
                     raw_total > 0 ? 100.0 * (double) oracle_hits / (double) raw_total : 0.0, seed_recent,
                     seed_recent_w);
        return true;
    }

    bool ensure_pal12_unpack(size_t n_elems, std::string& err) {
        if (n_elems <= pal12_unpack_cap && pal12_unpack_dev != nullptr) return true;
        if (pal12_unpack_dev != nullptr) {
            cudaFree(pal12_unpack_dev);
            pal12_unpack_dev = nullptr;
            pal12_unpack_cap = 0;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, n_elems * sizeof(uint16_t)) != cudaSuccess) {
            err = "NEMOCHONK: cudaMalloc failed (pal12 unpack scratch)";
            return false;
        }
        pal12_unpack_dev = static_cast<uint16_t*>(p);
        pal12_unpack_cap = n_elems;
        return true;
    }

    bool gdp_linear_m1(const float* x, const uint16_t* raw_w, const NcPal12Dev& pal_w, int in_dim, int out_dim,
                       float* y, std::string& err) const {
        if (pal_w.valid()) return nc_linear_pal12(x, pal_w, y, err, stream);
        return nc_linear(x, raw_w, in_dim, out_dim, y, err, stream);
    }

    bool gdp_linear_batched(const float* x, const uint16_t* raw_w, const NcPal12Dev& pal_w, int in_dim, int out_dim,
                            int m, float* y, int ldy, std::string& err) {
        const uint16_t* wptr = raw_w;
        if (pal_w.valid()) {
            const size_t n = (size_t) in_dim * (size_t) out_dim;
            if (!ensure_pal12_unpack(n, err)) return false;
            if (!nc_pal12_unpack_to_bf16(pal_w, pal12_unpack_dev, err, stream)) return false;
            wptr = pal12_unpack_dev;
        }
        if (ldy == out_dim) return nc_linear_batched(x, wptr, in_dim, out_dim, m, y, err, stream);
        return nc_linear_batched_strided(x, wptr, in_dim, out_dim, m, y, ldy, err, stream);
    }

    // Phase 3B.5b: launch the GPU d=+1 lookahead for the next MoE ordinal.  Reads the current layer's pre-mixer
    // streams S0/S1/S2 (contracted with the current layer's shortcut_read scales and normalized with the current
    // layer's shortcut norm, exactly like the old host predictor) and the target layer's resident router gate+bias;
    // writes the predicted top-K ids and K+1 confidence scores to the mapped pinned output slot of the target.
    bool launch_gpu_lookahead(const MoeW& m, const float* S0, const float* S1, const float* S2, std::string& err) {
        if (!lookahead_live || m.ordinal < 0 || m.ordinal + 1 >= cfg.n_moe_blocks) return true;
        const int target = m.ordinal + 1;
        if ((int) moe_block_by_ord.size() != cfg.n_moe_blocks || moe_block_by_ord[(size_t) target] < 0) return true;
        if (h_la_ids == nullptr || h_la_scores == nullptr) return true;
        const int K = std::min(std::min(lookahead_k, 64), cfg.num_experts);
        if (K <= 0) return true;
        const MoeW& tm = blocks[(size_t) moe_block_by_ord[(size_t) target]].moe;
        return nc_lookahead_topk_gpu(S0, S1, S2, m.shortcut_read_f[0], m.shortcut_read_f[1], m.shortcut_read_f[2],
                                     m.shortcut_norm, cfg.hidden_size, cfg.norm_eps, tm.gate, tm.biases_dev,
                                     cfg.num_experts, K, d_la_ids + (size_t) target * 64,
                                     d_la_scores + (size_t) target * 65, la_score_scratch, la_ticket, err, stream);
    }

    // Phase 3B.5b: account the previous layer's prediction for `cur_ord` against this layer's actual top-K, then
    // confidence-gate the GPU prediction for `cur_ord + 1` and submit the async cold-only lookahead prefetch.
    // At most one lookahead batch is in flight; the next layer's exact prefetch drains it before its own reads.
    bool lookahead_step(int cur_ord, const int* actual_ids, int actual_n, std::string& err) {
        if (!lookahead_live || cur_ord < 0 || cur_ord + 1 >= cfg.n_moe_blocks) return true;
        if ((int) la_pred_n.size() != cfg.n_moe_blocks || h_la_ids == nullptr || h_la_scores == nullptr) return true;
        // 1) accuracy accounting for the prediction made for this ordinal at the previous MoE layer.
        if (la_pred_n[(size_t) cur_ord] > 0) {
            const size_t base = (size_t) cur_ord * 64;
            int used_all = 0, used_cold = 0;
            for (int i = 0; i < la_pred_n[(size_t) cur_ord]; ++i) {
                const int32_t pid = la_pred_ids[base + (size_t) i];
                bool hit = false;
                for (int k = 0; k < actual_n; ++k) {
                    if (actual_ids[k] == pid) {
                        hit = true;
                        break;
                    }
                }
                if (hit) {
                    ++used_all;
                    if (la_pred_cold[base + (size_t) i] != 0) ++used_cold;
                }
            }
            la_stat_used += (uint64_t) used_all;
            la_stat_cold_used += (uint64_t) used_cold;
            la_pred_n[(size_t) cur_ord] = 0;
        }
        // 2) gate + submit the prediction for the next MoE ordinal.
        const int target = cur_ord + 1;
        const int K = std::min(std::min(lookahead_k, 64), cfg.num_experts);
        const int32_t* pids = h_la_ids + (size_t) target * 64;
        const float* psc = h_la_scores + (size_t) target * 65;
        int32_t gated[64];
        const int ng = nc_lookahead_gate_select(pids, psc, K, lookahead_min_score, lookahead_margin, gated, 64);
        la_stat_pred += (uint64_t) ng;
        la_stat_gated += (uint64_t) (K - ng);
        uint8_t cold[64];
        for (int i = 0; i < 64; ++i) cold[i] = 0;
        if (ng > 0 && !pager.submit_lookahead_async(target, gated, ng, err, cold)) return false;
        const size_t pbase = (size_t) target * 64;
        for (int i = 0; i < 64; ++i) {
            la_pred_ids[pbase + (size_t) i] = 0;
            la_pred_cold[pbase + (size_t) i] = 0;
        }
        for (int i = 0; i < ng; ++i) {
            la_pred_ids[pbase + (size_t) i] = gated[i];
            la_pred_cold[pbase + (size_t) i] = cold[i];
            la_stat_cold += (uint64_t) cold[i];
        }
        la_pred_n[(size_t) target] = ng;
        ++la_stat_layers;
        if (const char* dmp = std::getenv("SLENDER_NC_LOOKAHEAD_DUMP"); dmp != nullptr && dmp[0] == '1') {
            std::fprintf(stderr, "[LA] tok=%llu ord=%d actual:", (unsigned long long) la_stat_tokens, cur_ord);
            for (int k = 0; k < actual_n; ++k) std::fprintf(stderr, " %d", actual_ids[k]);
            std::fprintf(stderr, " | pred:");
            for (int i = 0; i < K; ++i)
                std::fprintf(stderr, " %d:%.4f:%d", pids[i], psc[i], (i < ng && cold[i] != 0) ? 1 : 0);
            std::fprintf(stderr, " | rankK+1=%.4f\n", psc[K]);
        }
        return true;
    }

    bool upload_u16(const std::vector<uint16_t>& host, uint16_t** out, std::string& err) {
        if (!alloc_u16(host.size(), out, err)) return false;
        if (!host.empty()) {
            const cudaError_t e = cudaMemcpy(*out, host.data(), host.size() * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice);
            if (e != cudaSuccess) {
                err = std::string("NEMOCHONK: weight upload failed: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

    static bool read_host_f32(const NemochonkCheckpoint& ck, const std::string& name,
                              std::initializer_list<int64_t> shape, std::vector<float>& out, std::string& err) {
        const StTensor* t = nullptr;
        const uint8_t* data = ck.tensor_bytes(name, &t, err);
        if (data == nullptr) return false;
        const std::vector<int64_t> want(shape);
        if (t->shape != want) {
            err = "NEMOCHONK weights: shape mismatch for " + name;
            return false;
        }
        if (t->dtype != StDtype::BF16 && t->dtype != StDtype::F32) {
            err = "NEMOCHONK weights: unexpected dtype for " + name;
            return false;
        }
        const int64_t n = t->elements();
        out.resize((size_t) n);
        if (t->dtype == StDtype::F32) {
            std::memcpy(out.data(), data, (size_t) n * sizeof(float));
        } else {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, data + (size_t) i * 2, 2);
                out[(size_t) i] = bf16_to_float(b);
            }
        }
        return true;
    }

    static bool read_host_bf16_bits(const NemochonkCheckpoint& ck, const std::string& name,
                                    std::initializer_list<int64_t> shape, std::vector<uint16_t>& out,
                                    std::string& err) {
        const StTensor* t = nullptr;
        const uint8_t* data = ck.tensor_bytes(name, &t, err);
        if (data == nullptr) return false;
        if (t->shape != std::vector<int64_t>(shape)) {
            err = "NEMOCHONK weights: shape mismatch for " + name;
            return false;
        }
        if (t->dtype != StDtype::BF16) {
            err = "NEMOCHONK weights: expected BF16 for " + name;
            return false;
        }
        const int64_t n = t->elements();
        out.resize((size_t) n);
        // Phase 3B.5a: large BF16 copies (embedding table, output head, quantized linear weights) are page-faulted
        // from the mmapped checkpoint in parallel; the bytes are identical to a serial memcpy.
        if ((size_t) n * 2 >= (2u << 20)) nc_parallel_copy(out.data(), data, (size_t) n * 2);
        else std::memcpy(out.data(), data, (size_t) n * 2);
        return true;
    }

    bool read_upload_bf16(const NemochonkCheckpoint& ck, const std::string& name,
                          std::initializer_list<int64_t> shape, uint16_t** out, std::string& err) {
        std::vector<uint16_t> bits;
        if (!read_host_bf16_bits(ck, name, shape, bits, err)) return false;
        return upload_u16(bits, out, err);
    }

    bool load_linear(const NemochonkCheckpoint& ck, const std::string& base, int out_dim, int in_dim,
                     bool force_plain, LinearW& L, std::string& err) {
        L = LinearW{};
        L.in = in_dim;
        L.out = out_dim;
        const std::string wname = base + ".weight";
        const std::string qname = base + ".qscale_weight";
        const bool has_qscale = ck.weight_map().count(qname) != 0;
        const auto tl0 = std::chrono::steady_clock::now();
        if (!force_plain && has_qscale) {
            // Phase 3B.5a: convert straight from the mmapped checkpoint (the worker threads page the weights in in
            // parallel while converting); only a tensor whose mapping is not 2-byte aligned is copied first.  The
            // output buffers are left uninitialized (every byte is written by the converter).
            const auto tr0 = std::chrono::steady_clock::now();
            const slender::StTensor* wt = nullptr;
            const uint8_t* wdata = ck.tensor_bytes(wname, &wt, err);
            if (wdata == nullptr) return false;
            if (wt->shape != std::vector<int64_t>{out_dim, in_dim} || wt->dtype != StDtype::BF16) {
                err = "NEMOCHONK weights: shape or dtype mismatch for " + wname;
                return false;
            }
            std::vector<uint16_t> wcopy;
            const uint16_t* wbits = nullptr;
            if ((reinterpret_cast<uintptr_t>(wdata) & 1u) == 0) {
                wbits = reinterpret_cast<const uint16_t*>(wdata);
            } else {
                wcopy.resize((size_t) out_dim * (size_t) in_dim);
                std::memcpy(wcopy.data(), wdata, wcopy.size() * sizeof(uint16_t));
                wbits = wcopy.data();
            }
            std::vector<float> qscale;
            if (!read_host_f32(ck, qname, {out_dim, in_dim / 32}, qscale, err)) return false;
            std::unique_ptr<uint8_t[]> fp8(new uint8_t[(size_t) out_dim * (size_t) in_dim]);
            std::unique_ptr<uint8_t[]> e8(new uint8_t[(size_t) out_dim * (size_t) (in_dim / 32)]);
            const auto tr1 = std::chrono::steady_clock::now();
            ld_q_prep_ms += std::chrono::duration<double, std::milli>(tr1 - tl0).count();
            (void) tr0;
            if (!convert_bf16_qscale_to_mxfp8(wbits, qscale.data(), out_dim, in_dim, fp8.get(), e8.get(), err))
                return false;
            const auto tr2 = std::chrono::steady_clock::now();
            ld_quant_conv_ms += std::chrono::duration<double, std::milli>(tr2 - tr1).count();
            if (!upload_u8_raw(fp8.get(), (size_t) out_dim * (size_t) in_dim, &L.wq, err)) return false;
            if (!upload_u8_raw(e8.get(), (size_t) out_dim * (size_t) (in_dim / 32), &L.ws, err)) return false;
            ld_quant_up_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr2).count();
            L.mxfp8 = true;
            return true;
        }
        if (!read_upload_bf16(ck, wname, {out_dim, in_dim}, &L.w, err)) return false;
        ld_plain_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        L.mxfp8 = false;
        return true;
    }

    bool load_weights(const std::string& model_dir, std::string& err) {
        // The 4 mmapped safetensors shards live only inside this function: every helper below copies its tensor bytes
        // (into VRAM or a host vector), so the checkpoint is destroyed on return, unmapping the shard views before
        // the pager allocates the pinned RAM cache.  Keeping the mappings alive past load made ~9.8 GiB of
        // file-backed shard pages overlap the 8 GiB cache allocation in the process working set.
        NemochonkCheckpoint ck;
        const auto t_ck0 = std::chrono::steady_clock::now();
        if (!ck.open_dir(model_dir, err)) return false;
        ld_ck_open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ck0).count();
        const auto t_start = std::chrono::steady_clock::now();
        auto ms_since = [](std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        const int H = cfg.hidden_size;
        // Phase 3B.5a: open the PAL12 sidecar cache (if enabled and every GDP matrix is PAL12-eligible).  A hit reads
        // and checksum-verifies the whole packed payload up front; a miss/stale/corrupt file falls back to the cold
        // pack and is rewritten at the end of load_weights.
        pal12_cache_hit = false;
        pal12_layer_cursor = 0;
        pal12_layers_loaded = 0;
        pal12_read_ms = pal12_pack_ms = pal12_upload_ms = pal12_write_ms = 0.0;
        {
            GdpSpecDims dims[7];
            gdp_mat_dims(cfg, dims);
            bool all_pal = use_pal12;
            for (int i = 0; i < 7; ++i) all_pal = all_pal && ((dims[i].in_dim % 16) == 0);
            pal12_expected_layers = all_pal ? (uint32_t) cfg.n_gdp_blocks : 0u;
            if (pal12_cache_enabled && pal12_expected_layers > 0) {
                const std::vector<uint8_t> key = build_pal12_cache_key(cfg, ck, model_dir);
                const auto tc0 = std::chrono::steady_clock::now();
                auto rd = std::make_unique<NcPal12CacheReader>();
                std::string rerr;
                if (rd->open(pal12_cache_path, key, pal12_expected_layers, rerr) && rd->load_payload(rerr)) {
                    const uint64_t pbytes = rd->payload_bytes();
                    pal12_reader = std::move(rd);
                    pal12_cache_hit = true;
                    pal12_read_ms += ms_since(tc0);
                    std::fprintf(stderr,
                                 "nemochonk: PAL12 sidecar cache HIT: %s (%u layers, %.2f GiB payload verified in "
                                 "%.1f ms)\n",
                                 pal12_cache_path.c_str(), pal12_expected_layers,
                                 (double) pbytes / (1024.0 * 1024.0 * 1024.0), ms_since(tc0));
                } else {
                    pal12_read_ms += ms_since(tc0);
                    if (rerr.empty()) rerr = "not found";
                    std::fprintf(stderr,
                                 "nemochonk: PAL12 sidecar cache MISS (%s): packing %u layers from the checkpoint\n",
                                 rerr.c_str(), pal12_expected_layers);
                    auto wr = std::make_unique<NcPal12CacheWriter>();
                    std::string werr;
                    if (wr->open(pal12_cache_path, key, pal12_expected_layers, werr)) {
                        pal12_writer = std::move(wr);
                    } else {
                        std::fprintf(stderr, "nemochonk: PAL12 sidecar cache write disabled for this run: %s\n",
                                     werr.c_str());
                    }
                }
            }
        }
        const auto t_embed0 = std::chrono::steady_clock::now();
        std::vector<float> tmp;
        if (host_embed) {
            if (!read_host_bf16_bits(ck, "tok_embeddings.weight", {cfg.vocab_size, H}, embed_host, err)) return false;
            if (!alloc_u16((size_t) H, &embed_row, err)) return false;
        } else {
            if (!read_upload_bf16(ck, "tok_embeddings.weight", {cfg.vocab_size, H}, &embed, err)) return false;
        }
        const double t_embed_ms = ms_since(t_embed0);
        const auto t_out0 = std::chrono::steady_clock::now();
        if (!read_upload_bf16(ck, "output.weight", {cfg.vocab_size, H}, &output_w, err)) return false;
        const double t_out_ms = ms_since(t_out0);
        if (!read_upload_bf16(ck, "norm.weight", {H}, &final_norm, err)) return false;
        if (!read_host_f32(ck, "wide_residual_readout.read_logit", {3}, tmp, err)) return false;
        for (int s = 0; s < 3; ++s) readout_f[s] = host_sigmoid(tmp[(size_t) s]);

        blocks.resize(cfg.blocks.size());
        int moe_ordinal = 0;
        for (const BlockDesc& bd : cfg.blocks) {
            BlockW& bw = blocks[(size_t) bd.index];
            bw.mixer = bd.mixer;
            bw.ffn = bd.ffn;
            bw.has_indexer = bd.has_indexer;
            const std::string mpre = "layers." + std::to_string(bd.mixer_sublayer) + ".";
            if (!read_host_f32(ck, mpre + "attention_connection.reader.read_logit", {3}, tmp, err)) return false;
            for (int s = 0; s < 3; ++s) bw.read_f[s] = host_sigmoid(tmp[(size_t) s]);
            if (!read_host_f32(ck, mpre + "attention_connection.writer.write_logit", {3}, tmp, err)) return false;
            for (int s = 0; s < 3; ++s) bw.write_f[s] = 2.0f * host_sigmoid(tmp[(size_t) s]);
            if (!read_host_f32(ck, mpre + "attention_connection.writer.discount.retention_logit", {3}, tmp, err))
                return false;
            for (int s = 0; s < 3; ++s)
                bw.ret_f[s] = 1.0f - cfg.max_forget * host_sigmoid(-tmp[(size_t) s]);
            if (!read_upload_bf16(ck, mpre + "attention_norm.weight", {H}, &bw.attn_norm, err)) return false;

            if (bd.mixer == MixerKind::Gdp) {
                GdpW& g = bw.gdp;
                const int heads = cfg.gdp_heads;
                const int qk = cfg.gdp_qk_head_dim;
                const int vd = cfg.gdp_v_head_dim;
                const int Hh = cfg.gdp_householder;
                g.q_dim = heads * qk;
                g.k_dim = heads * Hh * qk;
                g.v_dim = heads * Hh * vd;
                g.out_dim = heads * vd;
                g.conv_dim = g.q_dim + g.k_dim + g.v_dim;
                // GDP projections are plain BF16 (no qscale_weight): store in lossless pal12_opt when enabled (default).
                // NC-4: all 7 matrices share one contiguous per-layer device arena (one WDDM rounding step/layer).
                if (!read_upload_gdp_layer(ck, mpre, H, heads, Hh, g, err)) return false;
                // depthwise conv weights [q|k|v, K] combined into one [conv_dim, K] BF16 tensor
                const int K = cfg.gdp_conv_kernel;
                std::vector<uint16_t> conv((size_t) g.conv_dim * (size_t) K);
                std::vector<uint16_t> part;
                if (!read_host_bf16_bits(ck, mpre + "attention.q_conv1d.weight", {g.q_dim, K}, part, err))
                    return false;
                std::memcpy(conv.data(), part.data(), part.size() * sizeof(uint16_t));
                if (!read_host_bf16_bits(ck, mpre + "attention.k_conv1d.weight", {g.k_dim, K}, part, err))
                    return false;
                std::memcpy(conv.data() + (size_t) g.q_dim * K, part.data(), part.size() * sizeof(uint16_t));
                if (!read_host_bf16_bits(ck, mpre + "attention.v_conv1d.weight", {g.v_dim, K}, part, err))
                    return false;
                std::memcpy(conv.data() + (size_t) (g.q_dim + g.k_dim) * K, part.data(),
                            part.size() * sizeof(uint16_t));
                if (!upload_u16(conv, &g.conv, err)) return false;
                if (!read_upload_bf16(ck, mpre + "attention.decay.A_log", {heads}, &g.A_log, err)) return false;
                if (!read_upload_bf16(ck, mpre + "attention.decay.dt_bias", {heads}, &g.dt_bias, err)) return false;
                if (!read_upload_bf16(ck, mpre + "attention.o_norm.weight", {g.out_dim}, &g.o_norm, err))
                    return false;
            } else {
                SparseW& sp = bw.sparse;
                const int n_q = cfg.num_q_heads * cfg.head_dim;
                if (!load_linear(ck, mpre + "attention.wq", n_q, H, bf16_trunk, sp.wq, err)) return false;
                if (!load_linear(ck, mpre + "attention.wk", cfg.head_dim, H, bf16_trunk, sp.wk, err)) return false;
                if (!load_linear(ck, mpre + "attention.wv", cfg.head_dim, H, bf16_trunk, sp.wv, err)) return false;
                if (!load_linear(ck, mpre + "attention.wo", H, n_q, bf16_trunk, sp.wo, err)) return false;
                sp.has_indexer = bd.has_indexer;
                if (sp.has_indexer) {
                    const std::string idx = mpre + "attention.indexer.";
                    if (!load_linear(ck, idx + "wq_b", cfg.dsa_indexer_heads * cfg.dsa_head_dim, H, bf16_trunk,
                                     sp.idx_wq_b, err))
                        return false;
                    if (!load_linear(ck, idx + "wk", cfg.dsa_head_dim, H, true, sp.idx_wk, err)) return false;
                    if (!load_linear(ck, idx + "weights_proj", cfg.dsa_indexer_heads, H, true, sp.idx_weights, err))
                        return false;
                    if (!read_upload_bf16(ck, idx + "q_input_norm.weight", {H}, &sp.qnorm_w, err)) return false;
                    if (!read_upload_bf16(ck, idx + "q_input_norm.bias", {H}, &sp.qnorm_b, err)) return false;
                    if (!read_upload_bf16(ck, idx + "k_norm.weight", {cfg.dsa_head_dim}, &sp.knorm_w, err))
                        return false;
                    if (!read_upload_bf16(ck, idx + "k_norm.bias", {cfg.dsa_head_dim}, &sp.knorm_b, err))
                        return false;
                }
            }

            if (bd.ffn != FfnKind::None) {
                // Real checkpoint naming: a MoE block's FFN tensors (gate, routed/shared experts, norms, connections)
                // live at the mixer sublayer and the trailing 'E' sublayer has zero tensors; a dense FFN lives at its
                // own '-' sublayer.
                const int ffn_sub = (bd.ffn == FfnKind::Moe) ? bd.mixer_sublayer : bd.ffn_sublayer;
                const std::string fpre = "layers." + std::to_string(ffn_sub) + ".";
                if (!read_host_f32(ck, fpre + "ffn_connection.reader.read_logit", {3}, tmp, err)) return false;
                for (int s = 0; s < 3; ++s) bw.ffn_read_f[s] = host_sigmoid(tmp[(size_t) s]);
                if (!read_host_f32(ck, fpre + "ffn_connection.writer.write_logit", {3}, tmp, err)) return false;
                for (int s = 0; s < 3; ++s) bw.ffn_write_f[s] = 2.0f * host_sigmoid(tmp[(size_t) s]);
                if (!read_host_f32(ck, fpre + "ffn_connection.writer.discount.retention_logit", {3}, tmp, err))
                    return false;
                for (int s = 0; s < 3; ++s)
                    bw.ffn_ret_f[s] = 1.0f - cfg.max_forget * host_sigmoid(-tmp[(size_t) s]);
                if (!read_upload_bf16(ck, fpre + "ffn_norm.weight", {H}, &bw.ffn_norm, err)) return false;
                if (bd.ffn == FfnKind::Dense) {
                    if (!load_linear(ck, fpre + "ffn.ffn.w1", cfg.dense_ffn_dim, H, bf16_trunk, bw.dense.w1, err))
                        return false;
                    if (!load_linear(ck, fpre + "ffn.ffn.w2", H, cfg.dense_ffn_dim, bf16_trunk, bw.dense.w2, err))
                        return false;
                } else {
                    MoeW& m = bw.moe;
                    m.ordinal = moe_ordinal++;
                    if (!read_upload_bf16(ck, fpre + "gate.weight", {cfg.num_experts, H}, &m.gate, err))
                        return false;
                    if (!read_host_f32(ck, fpre + "router_biases", {cfg.num_experts}, m.biases_host, err)) return false;
                    if (!alloc_f32((size_t) cfg.num_experts, &m.biases_dev, err)) return false;
                    if (cudaMemcpy(m.biases_dev, m.biases_host.data(),
                                   (size_t) cfg.num_experts * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "NEMOCHONK: router_biases upload failed";
                        return false;
                    }
                    if (!read_upload_bf16(ck, fpre + "routed_expert_down_proj.weight",
                                          {cfg.expert_latent_dim, H}, &m.down, err))
                        return false;
                    if (!read_upload_bf16(ck, fpre + "routed_expert_up_proj.weight", {H, cfg.expert_latent_dim},
                                          &m.up, err))
                        return false;
                    if (!read_upload_bf16(ck, fpre + "routed_expert_norm.weight", {cfg.expert_latent_dim},
                                          &m.routed_norm, err))
                        return false;
                    if (!read_upload_bf16(ck, fpre + "shortcut_moe_pre_norm.weight", {H}, &m.shortcut_norm, err))
                        return false;
                    if (!read_host_f32(ck, fpre + "shortcut_moe_reader.read_logit", {3}, tmp, err)) return false;
                    for (int s = 0; s < 3; ++s) m.shortcut_read_f[s] = host_sigmoid(tmp[(size_t) s]);
                    if (!load_linear(ck, fpre + "shared_experts.w1", cfg.expert_hidden_dim, H, bf16_trunk,
                                     m.shared_w1, err))
                        return false;
                    if (!load_linear(ck, fpre + "shared_experts.w2", H, cfg.expert_hidden_dim, bf16_trunk,
                                     m.shared_w2, err))
                        return false;
                }
            }
        }
        (void) moe_ordinal;
        // Phase 3B.5a: finish the sidecar cache write (atomic rename at the end) and print the startup breakdown.
        if (pal12_writer != nullptr) {
            const auto tw0 = std::chrono::steady_clock::now();
            const uint64_t pbytes = pal12_writer->payload_bytes();
            std::string werr;
            if (pal12_writer->finish(werr)) {
                pal12_write_ms += ms_since(tw0);
                std::fprintf(stderr, "nemochonk: PAL12 sidecar cache wrote %s (%d layers, %.2f GiB in %.1f ms)\n",
                             pal12_cache_path.c_str(), pal12_layers_loaded,
                             (double) pbytes / (1024.0 * 1024.0 * 1024.0), pal12_write_ms);
            } else {
                std::fprintf(stderr, "nemochonk: PAL12 sidecar cache write failed: %s\n", werr.c_str());
            }
            pal12_writer.reset();
        }
        {
            const double total_ms = ms_since(t_start);
            const double gdp_ms = pal12_read_ms + pal12_pack_ms + pal12_upload_ms;
            const double quant_ms = ld_quant_read_ms + ld_quant_conv_ms + ld_quant_up_ms;
            const double other_ms = total_ms - t_embed_ms - t_out_ms - gdp_ms;
            std::fprintf(stderr,
                         "nemochonk: load_weights %.1f ms (embed %.1f, output %.1f, PAL12-gdp %.1f [read %.1f, pack "
                         "%.1f, upload %.1f], quant %.1f [read %.1f, conv %.1f (prep %.1f), upload %.1f], plain %.1f, "
                         "rest %.1f)\n",
                         total_ms, t_embed_ms, t_out_ms, gdp_ms, pal12_read_ms, pal12_pack_ms, pal12_upload_ms,
                         quant_ms, ld_quant_read_ms, ld_quant_conv_ms, ld_q_prep_ms, ld_quant_up_ms, ld_plain_ms,
                         other_ms - quant_ms - ld_plain_ms);
        }
        return true;
    }

    bool linear_apply(const LinearW& L, const float* x, float* y, std::string& err) const {
        if (L.mxfp8) {
            if (!nc_mxfp8_quant_act(x, L.in, quant_qbytes, quant_scales, err, stream)) return false;
            return nc_linear_mxfp8(quant_qbytes, quant_scales, L.wq, L.ws, L.in, L.out, y, err, stream);
        }
        return nc_linear(x, L.w, L.in, L.out, y, err, stream);
    }

    // ---- Phase 3B.5c Task 3: pinned-RAM FP8 KV lifecycle helpers ------------------------------------------------

    /// True during decode: RAM KV is enabled and the prefill mirror has been finalized (freed); sparse attention
    /// reads pinned RAM KV via the gather -> staging -> H2D -> scratch path.
    bool ram_kv_decode() const { return ram_kv_enabled && !ram_kv_mirror_live; }

    /// Points the 8 sparse blocks' k/v/scale caches at the VRAM prefill mirror (reserved tail of the pager slot block).
    void repoint_ram_kv_caches_to_mirror() {
        if (!ram_kv_enabled || d_ram_kv_mirror == nullptr) return;
        for (int s = 0; s < ram_kv_n_sparse && s < (int) sparse_blocks.size(); ++s) {
            const int bi = sparse_blocks[(size_t) s];
            const size_t off = (size_t) s * (size_t) ram_kv_geom.layer_bytes;
            k_cache[(size_t) bi] = d_ram_kv_mirror + off + (size_t) ram_kv_geom.off_k;
            v_cache[(size_t) bi] = d_ram_kv_mirror + off + (size_t) ram_kv_geom.off_v;
            k_scales[(size_t) bi] = reinterpret_cast<float*>(d_ram_kv_mirror + off + (size_t) ram_kv_geom.off_ksc);
            v_scales[(size_t) bi] = reinterpret_cast<float*>(d_ram_kv_mirror + off + (size_t) ram_kv_geom.off_vsc);
        }
    }

    /// Clears the sparse blocks' k/v/scale cache pointers after the mirror reservation is released: decode reads the
    /// pinned host KV aliases / VRAM scratch, never a full VRAM cache; zero_state skips null sparse KV.
    void clear_ram_kv_caches() {
        if (!ram_kv_enabled) return;
        for (int s = 0; s < ram_kv_n_sparse && s < (int) sparse_blocks.size(); ++s) {
            const int bi = sparse_blocks[(size_t) s];
            k_cache[(size_t) bi] = nullptr;
            v_cache[(size_t) bi] = nullptr;
            k_scales[(size_t) bi] = nullptr;
            v_scales[(size_t) bi] = nullptr;
        }
    }

    /// Finalizes the prefill mirror before the first decode token: copies the mirror -> pinned host KV when a batched
    /// prefill wrote rows into it, releases the persistent tail reservation (the mirror region becomes ordinary VRAM
    /// expert slots again, so `vram_slots` returns to the full auto count), clears the sparse full-cache pointers,
    /// runs the prefill seed epilogue ONCE against the full slot block (per-chunk seeds were skipped while reserved),
    /// and sets the decode NVMe/RAM-hit baselines after seeding.  Called from forward() so the prefill
    /// logits/argmax are already computed.
    bool finalize_ram_kv_for_decode(std::string& err) {
        if (!ram_kv_enabled || !ram_kv_mirror_live || d_ram_kv_mirror == nullptr) return true;
        const bool copy = ram_kv_mirror_dirty;
        if (copy) {
            const auto t0 = std::chrono::steady_clock::now();
            const cudaError_t ce = cudaMemcpyAsync(h_ram_kv, d_ram_kv_mirror, (size_t) ram_kv_geom.pinned_kv_bytes,
                                                   cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) {
                err = std::string("NEMOCHONK: RAM KV mirror -> pinned D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "NEMOCHONK: RAM KV mirror -> pinned D2H sync failed";
                return false;
            }
            rk_mirror_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        // Release the reserved tail slots: the mirror region becomes ordinary expert slots again (SLRU cache reset
        // to the full auto slot count) and the mirror is no longer touched.
        pager.release_tail_reservation();
        d_ram_kv_mirror = nullptr;
        ram_kv_mirror_live = false;
        ram_kv_mirror_dirty = false;
        clear_ram_kv_caches();
        std::fprintf(stderr,
                     "nemochonk: NC-RAMKV: %s %.2f MiB in %.1f ms; reserved tail released (expert slots now %d, full); "
                     "decode uses pinned RAM KV (extra pinned %.2f MiB, VRAM mirror 0 B)\n",
                     copy ? "mirror -> pinned D2H" : "mirror dropped (no batched prefill rows)",
                     copy ? (double) ram_kv_geom.pinned_kv_bytes / (1024.0 * 1024.0) : 0.0, rk_mirror_d2h_ms,
                     pager.vram_slots(), (double) ram_kv_geom.pinned_total_bytes / (1024.0 * 1024.0));
        if (copy) {
            // Seed the full slot block from pinned RAM once (counts are cumulative across all prompt chunks;
            // prefill_borrowed_tail stays true from the prefill borrow).  Replaces the chunk-end seeds that were
            // skipped while the mirror was reserved, and sets decode_vram_hits_base.  Then start the decode NVMe /
            // RAM-hit baselines so decode counters exclude the seed.
            if (prefill_seed_enabled) {
                if (!finish_prefill_seed(err)) return false;
            } else {
                decode_vram_hits_base = pager.vram_hits();
            }
            decode_nvme_base = pager.nvme_reads();
            decode_ram_hits_base = pager.ram_hits();
        }
        return true;
    }

    /// Carves the prefill mirror from the pager's VRAM slot block tail at the first batched prefill (not extra VRAM):
    /// reserves ceil(mirror/record) tail slots, points the sparse blocks' k/v/scale caches into the reserved region
    /// and zeroes it (or restores the pinned prefix for a continuation chunk).  The reservation persists across all
    /// prompt chunks and is released in finalize_ram_kv_for_decode() (first decode forward) or reset().
    bool ensure_ram_kv_mirror(std::string& err) {
        if (!ram_kv_enabled || ram_kv_mirror_live) return true;
        if (!pager.is_open()) {
            err = "NEMOCHONK: RAM KV prefill mirror requested before the pager is open";
            return false;
        }
        const size_t kv_bytes = (size_t) ram_kv_geom.pinned_kv_bytes;
        uint8_t* ptr = nullptr;
        size_t slots = 0, bytes = 0;
        if (!pager.reserve_tail_vram(kv_bytes, &ptr, &slots, &bytes, err)) return false;
        if (ptr == nullptr || bytes < kv_bytes) {
            err = "NEMOCHONK: RAM KV prefill mirror reservation too small for " + std::to_string(kv_bytes) + " bytes";
            return false;
        }
        d_ram_kv_mirror = ptr;
        ram_kv_mirror_live = true;
        ram_kv_mirror_dirty = false;
        repoint_ram_kv_caches_to_mirror();
        cudaError_t ce = cudaSuccess;
        if (position_val > 0) {
            ce = cudaMemcpyAsync(d_ram_kv_mirror, h_ram_kv, kv_bytes, cudaMemcpyHostToDevice, stream);
        } else {
            ce = cudaMemsetAsync(d_ram_kv_mirror, 0, kv_bytes, stream);
        }
        if (ce != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "NEMOCHONK: RAM KV prefill mirror init failed";
            return false;
        }
        std::fprintf(stderr,
                     "nemochonk: NC-RAMKV: prefill mirror %.2f MiB carved from the pager VRAM slot tail: reserving %zu "
                     "slot(s) (%.2f MiB of the slot block); usable expert slots %d during prefill -> %d after the "
                     "first decode finalize\n",
                     (double) kv_bytes / (1024.0 * 1024.0), slots, (double) bytes / (1024.0 * 1024.0),
                     pager.vram_slots(), pager.vram_slots() + (int) slots);
        return true;
    }

    /// Allocates the pinned mapped host KV arena (+ staging + mapped selected + static VRAM iota + VRAM scratch) and
    /// the persistent E-core gather pool.  The sparse k/v/scale caches stay null until the first batched prefill
    /// reserves the in-slot VRAM mirror (or decode reads the pinned host aliases / scratch directly).  The pinned
    /// host device aliases are kept in ram_kv_layers for the decode gather.
    bool alloc_ram_kv_state(std::string& err) {
        if (!ram_kv_enabled) return true;
        if (ram_kv_n_sparse <= 0 || ram_kv_geom.layer_bytes <= 0 || ram_kv_geom.pinned_kv_bytes <= 0) {
            err = "NEMOCHONK: RAM KV enabled without sparse layers / usable geometry";
            return false;
        }
        const size_t kv_bytes = (size_t) ram_kv_geom.pinned_kv_bytes;
        const size_t stage_bytes = (size_t) ram_kv_geom.stage_bytes;
        const size_t sel_bytes = (size_t) ram_kv_geom.sel_bytes;
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_ram_kv), kv_bytes, cudaHostAllocMapped) != cudaSuccess) {
            err = "NEMOCHONK: RAM KV pinned host allocation failed (cudaHostAllocMapped)";
            return false;
        }
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ram_kv), h_ram_kv, 0) != cudaSuccess) {
            err = "NEMOCHONK: RAM KV mapped host device alias failed";
            return false;
        }
        std::memset(h_ram_kv, 0, kv_bytes);
        ram_kv_layers.assign((size_t) ram_kv_n_sparse, RamKvLayerPtrs{});
        for (int s = 0; s < ram_kv_n_sparse; ++s) {
            const size_t off = (size_t) s * (size_t) ram_kv_geom.layer_bytes;
            RamKvLayerPtrs& rl = ram_kv_layers[(size_t) s];
            rl.h_k = h_ram_kv + off + (size_t) ram_kv_geom.off_k;
            rl.h_v = h_ram_kv + off + (size_t) ram_kv_geom.off_v;
            rl.h_ksc = reinterpret_cast<float*>(h_ram_kv + off + (size_t) ram_kv_geom.off_ksc);
            rl.h_vsc = reinterpret_cast<float*>(h_ram_kv + off + (size_t) ram_kv_geom.off_vsc);
            rl.d_k = d_ram_kv + off + (size_t) ram_kv_geom.off_k;
            rl.d_v = d_ram_kv + off + (size_t) ram_kv_geom.off_v;
            rl.d_ksc = reinterpret_cast<float*>(d_ram_kv + off + (size_t) ram_kv_geom.off_ksc);
            rl.d_vsc = reinterpret_cast<float*>(d_ram_kv + off + (size_t) ram_kv_geom.off_vsc);
        }
        // The prefill mirror is NOT allocated here: it is carved from the pager VRAM slot block tail at the first
        // batched prefill (ensure_ram_kv_mirror), so it is never extra VRAM.  Only the 4-region scratch + static iota
        // live in dedicated VRAM here (~1.04 MiB).
        ram_kv_mirror_live = false;
        ram_kv_mirror_dirty = false;
        d_ram_kv_mirror = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_ram_kv_scratch), stage_bytes) != cudaSuccess ||
            cudaMemset(d_ram_kv_scratch, 0, stage_bytes) != cudaSuccess) {
            err = "NEMOCHONK: RAM KV VRAM scratch allocation failed";
            return false;
        }
        allocs.push_back(d_ram_kv_scratch);
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_ram_kv_stage), stage_bytes, cudaHostAllocDefault) !=
            cudaSuccess) {
            err = "NEMOCHONK: RAM KV pinned staging allocation failed";
            return false;
        }
        std::memset(h_ram_kv_stage, 0, stage_bytes);
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_ram_kv_sel), sel_bytes, cudaHostAllocMapped) != cudaSuccess) {
            err = "NEMOCHONK: RAM KV mapped selected allocation failed";
            return false;
        }
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ram_kv_sel), h_ram_kv_sel, 0) != cudaSuccess) {
            err = "NEMOCHONK: RAM KV mapped selected device alias failed";
            return false;
        }
        std::memset(h_ram_kv_sel, 0, sel_bytes);
        if (cudaMalloc(reinterpret_cast<void**>(&d_ram_kv_iota), sel_bytes) != cudaSuccess) {
            err = "NEMOCHONK: RAM KV static iota allocation failed";
            return false;
        }
        allocs.push_back(d_ram_kv_iota);
        if (!nc_iota_i32(d_ram_kv_iota, ram_kv_geom.dsa_topk, err, stream)) return false;
        ram_kv_iota_host.resize((size_t) ram_kv_geom.dsa_topk);
        for (int i = 0; i < ram_kv_geom.dsa_topk; ++i) ram_kv_iota_host[(size_t) i] = i;
        if (cudaEventCreateWithFlags(&ev_ram_pre, cudaEventDisableTiming) != cudaSuccess) {
            err = "NEMOCHONK: RAM KV prefill event creation failed";
            return false;
        }
        ram_kv_pool = std::make_unique<NcRamKvGatherPool>(NcRamKvGatherPool::Options{});
        const std::vector<int> cpus = ram_kv_pool->cpus();
        std::string cpu_list;
        for (size_t i = 0; i < cpus.size(); ++i) {
            if (i) cpu_list += ",";
            cpu_list += std::to_string(cpus[i]);
        }
        const double kv_mib = (double) kv_bytes / (1024.0 * 1024.0);
        const double stage_mib = (double) stage_bytes / (1024.0 * 1024.0);
        const double sel_kib = (double) sel_bytes / 1024.0;
        const double idx_mib = (double) ram_kv_geom.idx_total_bytes / (1024.0 * 1024.0);
        const double mirror_mib = (double) ram_kv_geom.mirror_bytes / (1024.0 * 1024.0);
        std::fprintf(stderr,
                     "nemochonk: NC-RAMKV: ON (%s; effective ctx %lld; auto threshold > %lld) | sparse layers %d, "
                     "cap %lld | pinned RAM KV %.2f MiB (%zu B; %.0f B/tok, %lld B/row/layer) + staging %.2f MiB "
                     "(%zu B) + selected %.2f KiB (%zu B) = extra pinned %.2f MiB (%zu B) | prefill mirror %.2f MiB "
                     "carved from the pager VRAM slot tail at first batched prefill (not extra VRAM; released to the "
                     "expert cache after the D2H) + VRAM scratch %.2f MiB + static iota %.2f KiB | indexer K stays "
                     "VRAM %.2f MiB (%.0f B/tok)\n",
                     ram_kv_forced ? "forced SLENDER_NC_RAM_KV=1" : "auto",
                     (long long) ram_kv_effective_ctx, (long long) kNcRamKvAutoMinContext, ram_kv_n_sparse,
                     (long long) ram_kv_geom.cap, kv_mib, kv_bytes, (double) ram_kv_geom.kv_per_tok,
                     (long long) ram_kv_geom.kv_per_tok_per_layer, stage_mib, stage_bytes, sel_kib, sel_bytes,
                     (double) ram_kv_geom.pinned_total_bytes / (1024.0 * 1024.0), (size_t) ram_kv_geom.pinned_total_bytes,
                     mirror_mib, stage_mib, sel_kib, idx_mib, (double) ram_kv_geom.idx_per_tok);
        std::fprintf(stderr,
                     "nemochonk: NC-RAMKV gather pool: threads=%d pinned=%d cpus=%s (e_cores=%zu; P-cores untouched)\n",
                     ram_kv_pool->num_threads(), ram_kv_pool->pinned() ? 1 : 0,
                     cpu_list.empty() ? "none(unpinned)" : cpu_list.c_str(), nc_cpu_detect_e_cores().size());
        return true;
    }

    bool alloc_state(int max_context_opt, std::string& err) {
        int64_t cap = max_context_opt > 0 ? (int64_t) max_context_opt
                                          : (int64_t) std::min(cfg.max_position_embeddings, 8192);
        if (cap > cfg.max_position_embeddings) cap = cfg.max_position_embeddings;
        if (cap <= 1) {
            err = "NEMOCHONK: invalid context capacity";
            return false;
        }
        capacity_val = cap;
        const size_t nb = blocks.size();
        conv_state.assign(nb, nullptr);
        gdp_state.assign(nb, nullptr);
        k_cache.assign(nb, nullptr);
        v_cache.assign(nb, nullptr);
        k_scales.assign(nb, nullptr);
        v_scales.assign(nb, nullptr);
        idx_k_cache.assign(nb, nullptr);
        idx_k_scales.assign(nb, nullptr);
        const int H = cfg.hidden_size;
        for (size_t b = 0; b < nb; ++b) {
            const BlockW& bw = blocks[b];
            if (bw.mixer == MixerKind::Gdp) {
                const GdpW& g = bw.gdp;
                if (!alloc_f32((size_t) g.conv_dim * (size_t) (cfg.gdp_conv_kernel - 1), &conv_state[b], err))
                    return false;
                if (!alloc_f32((size_t) cfg.gdp_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim, &gdp_state[b], err))
                    return false;
            } else {
                const size_t hd = (size_t) cfg.head_dim;
                if (!ram_kv_enabled) {
                    // Native VRAM FP8 KV (528 B/row/layer).  With RAM-KV ON the sparse-layer KV lives in the pinned
                    // host arena + VRAM prefill mirror allocated by alloc_ram_kv_state() below; the indexer K stays VRAM.
                    if (!alloc_u8((size_t) cap * hd, &k_cache[b], err)) return false;
                    if (!alloc_u8((size_t) cap * hd, &v_cache[b], err)) return false;
                    if (!alloc_f32((size_t) cap * cfg.kv_scale_blocks(), &k_scales[b], err)) return false;
                    if (!alloc_f32((size_t) cap * cfg.kv_scale_blocks(), &v_scales[b], err)) return false;
                }
                if (bw.has_indexer) {
                    if (!alloc_u8((size_t) cap * (size_t) cfg.dsa_head_dim, &idx_k_cache[b], err)) return false;
                    if (!alloc_f32((size_t) cap, &idx_k_scales[b], err)) return false;
                }
            }
        }
        if (ram_kv_enabled) {
            if (!alloc_ram_kv_state(err)) return false;
        }
        int max_inter = std::max(cfg.dense_ffn_dim, cfg.expert_hidden_dim);
        int max_quant_k = std::max(H, cfg.num_q_heads * cfg.head_dim);
        for (const BlockW& bw : blocks) {
            if (bw.mixer == MixerKind::SparseMqa) {
                max_quant_k = std::max(max_quant_k, bw.sparse.wq.in);
                max_quant_k = std::max(max_quant_k, bw.sparse.wk.in);
                max_quant_k = std::max(max_quant_k, bw.sparse.wv.in);
                max_quant_k = std::max(max_quant_k, bw.sparse.wo.in);
                if (bw.has_indexer) {
                    max_quant_k = std::max(max_quant_k, bw.sparse.idx_wq_b.in);
                    max_quant_k = std::max(max_quant_k, bw.sparse.idx_wk.in);
                    max_quant_k = std::max(max_quant_k, bw.sparse.idx_weights.in);
                }
            }
            if (bw.ffn == FfnKind::Dense) {
                max_quant_k = std::max(max_quant_k, bw.dense.w1.in);
                max_quant_k = std::max(max_quant_k, bw.dense.w2.in);
            }
            if (bw.ffn == FfnKind::Moe) {
                max_quant_k = std::max(max_quant_k, bw.moe.shared_w1.in);
                max_quant_k = std::max(max_quant_k, bw.moe.shared_w2.in);
            }
        }
        const int gdp_q = cfg.gdp_heads * cfg.gdp_qk_head_dim;
        const int gdp_k = cfg.gdp_heads * cfg.gdp_householder * cfg.gdp_qk_head_dim;
        const int gdp_v = cfg.gdp_heads * cfg.gdp_householder * cfg.gdp_v_head_dim;
        const int gdp_out = cfg.gdp_heads * cfg.gdp_v_head_dim;
        const int n_q = cfg.num_q_heads * cfg.head_dim;
        const size_t idx_qraw_n = (size_t) cfg.dsa_indexer_heads * cfg.dsa_head_dim;
        // Small per-token buffers.
        if (!alloc_f32((size_t) 3 * H, &streams, err)) return false;
        streams0 = streams;
        streams1 = streams + H;
        streams2 = streams + 2 * H;
        if (!alloc_f32(H, &h0, err) || !alloc_f32(H, &h_mix, err) || !alloc_f32(H, &h_sc, err) ||
            !alloc_f32(H, &h_ffn, err) || !alloc_f32(H, &mixer_out, err) || !alloc_f32(H, &update, err) ||
            !alloc_f32(H, &read_tmp, err) || !alloc_f32(max_inter, &ffn_mid, err) ||
            !alloc_f32(max_inter, &act_buf, err))
            return false;
        if (!alloc_f32(gdp_q, &gq, err) || !alloc_f32(gdp_k, &gk, err) || !alloc_f32(gdp_v, &gv, err) ||
            !alloc_f32(gdp_out, &ggate, err) || !alloc_f32(cfg.gdp_heads, &gdecay, err) ||
            !alloc_f32(cfg.gdp_heads * cfg.gdp_householder, &gbeta, err) ||
            !alloc_f32(gdp_q + gdp_k + gdp_v, &gmixed, err) || !alloc_f32(gdp_q + gdp_k + gdp_v, &gconv, err) ||
            !alloc_f32(gdp_q, &gqn, err) || !alloc_f32(gdp_k, &gkn, err) || !alloc_f32(cfg.gdp_heads, &gg, err) ||
            !alloc_f32(cfg.gdp_heads * cfg.gdp_householder, &gbeta_s, err) || !alloc_f32(gdp_out, &gdpo, err) ||
            !alloc_f32(gdp_out, &gdpnorm, err))
            return false;
        if (!alloc_f32(n_q, &sq, err) || !alloc_f32(cfg.head_dim, &sk, err) || !alloc_f32(cfg.head_dim, &sv, err) ||
            !alloc_f32(n_q, &s_attn, err) || !alloc_f32(H, &idx_qin, err) ||
            !alloc_f32(idx_qraw_n, &idx_qraw, err) || !alloc_f32(cfg.dsa_indexer_heads, &idx_weights, err) ||
            !alloc_f32(cfg.dsa_head_dim, &idx_kraw, err) || !alloc_f32(cfg.dsa_indexer_heads, &idx_wprime, err) ||
            !alloc_f32((size_t) cap, &scores, err))
            return false;
        {
            void* p = nullptr;
            if (cudaMalloc(&p, (size_t) cap * sizeof(int32_t)) != cudaSuccess) {
                err = "NEMOCHONK: cudaMalloc failed (selected ids)";
                return false;
            }
            allocs.push_back(p);
            selected = static_cast<int32_t*>(p);
        }
        if (cfg.top_k > 0) {
            void* p = nullptr;
            if (cudaMalloc(&p, (size_t) cfg.top_k * sizeof(int32_t)) != cudaSuccess) {
                err = "NEMOCHONK: cudaMalloc failed for router_ids_dev";
                return false;
            }
            allocs.push_back(p);
            router_ids_dev = static_cast<int32_t*>(p);
        }
        {
            // Phase 3A.7: fused-router gate-row ticket counter (4 B); zeroed once here, self-reset in-kernel.
            void* p = nullptr;
            if (cudaMalloc(&p, sizeof(uint32_t)) != cudaSuccess) {
                err = "NEMOCHONK: cudaMalloc failed for router_gate_done";
                return false;
            }
            allocs.push_back(p);
            router_gate_done = static_cast<uint32_t*>(p);
            if (cudaMemset(router_gate_done, 0, sizeof(uint32_t)) != cudaSuccess) {
                err = "NEMOCHONK: cudaMemset failed for router_gate_done";
                return false;
            }
        }
        if (!alloc_u8(idx_qraw_n, &idx_qbytes, err)) return false;
        if (!alloc_f32(cfg.num_experts, &router_logits, err) ||
            !alloc_f32(cfg.top_k, &router_weights_dev, err) || !alloc_f32(cfg.expert_latent_dim, &latent, err) ||
            !alloc_f32(cfg.expert_hidden_dim, &expert_mid, err) ||
            !alloc_f32(cfg.expert_hidden_dim, &expert_act, err) ||
            !alloc_f32(cfg.expert_latent_dim, &expert_out, err) ||
            !alloc_f32(cfg.expert_latent_dim, &routed_sum, err) ||
            !alloc_f32(cfg.expert_latent_dim, &routed_normed, err) || !alloc_f32(H, &routed_out, err) ||
            !alloc_f32(cfg.expert_hidden_dim, &shared_mid, err) || !alloc_f32(H, &shared_out, err))
            return false;
        if (!alloc_u8((size_t) max_quant_k, &quant_qbytes, err)) return false;
        if (!alloc_u8((size_t) max_quant_k / 32, &quant_scales, err)) return false;
        if (cfg.n_moe_blocks > 0) {
            cs_w1_desc = slender::kernels::make_mxfp4_desc();
            cs_w2_desc = cs_w1_desc;
            if (!slender::kernels::compute_strip_layout(cs_w1_desc, cfg.expert_hidden_dim, cfg.expert_latent_dim,
                                                        cs_w1_layout, err) ||
                !slender::kernels::compute_strip_layout(cs_w2_desc, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                                                        cs_w2_layout, err)) {
                return false;
            }
            cs_w1_bytes = (size_t) cs_w1_layout.total_bytes;
            cs_w2_bytes = (size_t) cs_w2_layout.total_bytes;
            if (use_codestrips_mxfp4 && !bank_is_col4) {
                if (!alloc_u8(cs_w1_bytes, &cs_w1_dev, err) || !alloc_u8(cs_w2_bytes, &cs_w2_dev, err)) return false;
            }
            if (cfg.top_k > 0 && cfg.top_k <= kNcMoeM1MaxK) {
                if (!alloc_f32((size_t) kNcMoeM1MaxK * cfg.expert_hidden_dim, &m1_expert_act, err) ||
                    !alloc_f32((size_t) kNcMoeM1MaxK * cfg.expert_latent_dim, &m1_expert_out, err)) {
                    return false;
                }
                void* p_done = nullptr;
                const size_t done_b = (size_t) cs_w2_layout.strips * sizeof(int32_t);
                if (cudaMalloc(&p_done, done_b) != cudaSuccess) {
                    err = "NEMOCHONK: cudaMalloc failed (m1_done_cnt)";
                    return false;
                }
                allocs.push_back(p_done);
                m1_done_cnt = static_cast<int32_t*>(p_done);
                if (cudaMemset(m1_done_cnt, 0, done_b) != cudaSuccess) {
                    err = "NEMOCHONK: cudaMemset failed (m1_done_cnt)";
                    return false;
                }
                const size_t nblk = blocks.size();
                if (nblk > 0 && use_mapped_router) {
                    void* pr = nullptr;
                    void* pw = nullptr;
                    void* ps = nullptr;
                    const size_t rb = nblk * (size_t) kNcMoeM1MaxK * sizeof(int32_t);
                    const size_t wb = nblk * (size_t) kNcMoeM1MaxK * sizeof(float);
                    const size_t sb = nblk * sizeof(uint32_t);
                    if (cudaHostAlloc(&pr, rb, cudaHostAllocMapped) == cudaSuccess &&
                        cudaHostAlloc(&pw, wb, cudaHostAllocMapped) == cudaSuccess &&
                        cudaHostAlloc(&ps, sb, cudaHostAllocMapped) == cudaSuccess) {
                        std::memset(pr, 0, rb);
                        std::memset(pw, 0, wb);
                        std::memset(ps, 0, sb);
                        h_mapped_rids = static_cast<int32_t*>(pr);
                        h_mapped_rwts = static_cast<float*>(pw);
                        h_mapped_rseq = static_cast<uint32_t*>(ps);
                        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_mapped_rids), pr, 0) != cudaSuccess ||
                            cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_mapped_rwts), pw, 0) != cudaSuccess ||
                            cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_mapped_rseq), ps, 0) != cudaSuccess ||
                            cudaEventCreateWithFlags(&ev_router, cudaEventDisableTiming) != cudaSuccess) {
                            cudaFreeHost(h_mapped_rids); h_mapped_rids = nullptr; d_mapped_rids = nullptr;
                            cudaFreeHost(h_mapped_rwts); h_mapped_rwts = nullptr; d_mapped_rwts = nullptr;
                            cudaFreeHost(h_mapped_rseq); h_mapped_rseq = nullptr; d_mapped_rseq = nullptr;
                            if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
                            use_mapped_router = false;
                        }
                    } else {
                        if (pr) cudaFreeHost(pr);
                        if (pw) cudaFreeHost(pw);
                        if (ps) cudaFreeHost(ps);
                        use_mapped_router = false;
                    }
                }
            }
        }
        if (cfg.num_q_heads == 16 && cfg.head_dim == 256) {
            // Phase 3A.7: the split count is chosen per token from the active key count by
            // nc_m1_sp_split_k(active_keys) = clamp(ceil(active/32), 1, 64), no SM-count term.
            // Scratch is sized for the override maximum (16 * 128 * 260 floats = 2.13 MB).
            const int max_split_k = 128;
            if (!alloc_f32((size_t) 16 * (size_t) max_split_k * 260, &m1_sp_split_scratch, err)) return false;
        }
        // Phase 3B.5c: pre-allocate the exact multi-CTA top-k scratch (1 row x 32 splits) so the long-context
        // dev-position top-k sequence can be captured into a local graph without a cudaMalloc inside the capture.
        if (!nc_dsa_topk_mcta_prepare(err)) return false;
        {
            void* ptp = nullptr;
            void* par = nullptr;
            void* pseq = nullptr;
            if (cudaMalloc(&ptp, 2 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&par, sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&pseq, sizeof(uint32_t)) != cudaSuccess) {
                if (ptp) cudaFree(ptp);
                if (par) cudaFree(par);
                if (pseq) cudaFree(pseq);
                err = "NEMOCHONK: cudaMalloc failed (full-graph tok/pos/argmax)";
                return false;
            }
            allocs.push_back(ptp);
            allocs.push_back(par);
            allocs.push_back(pseq);
            d_tok_pos = static_cast<int32_t*>(ptp);
            d_argmax = static_cast<int32_t*>(par);
            // 3B.5b: device-mapped-router sequence counter for graph-captured routers (zeroed once; the captured
            // kernel publishes ++counter, so a graph replay needs no host-written sequence argument).
            d_router_seq = static_cast<uint32_t*>(pseq);
            if (cudaMemset(pseq, 0, sizeof(uint32_t)) != cudaSuccess) {
                err = "NEMOCHONK: cudaMemset failed (router seq counter)";
                return false;
            }
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_tok_pos), 2 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                h_tok_pos = nullptr;
            }
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_argmax), sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                h_argmax = nullptr;
            }
            // Phase 3A.7: generic-geometry full graph (synth) also captures a logits D2H copy into pinned
            // memory so FULL_GRAPH=0/1 logits can be compared bitwise; 16x256 (real 95B) leaves it null.
            if (!(cfg.num_q_heads == 16 && cfg.head_dim == 256)) {
                if (cudaHostAlloc(reinterpret_cast<void**>(&h_logits_pinned),
                                  (size_t) cfg.vocab_size * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                    h_logits_pinned = nullptr;
                }
            }
        }
        if (!alloc_f32((size_t) cfg.vocab_size, &logits_dev, err)) return false;
        logits_host.assign((size_t) cfg.vocab_size, 0.0f);
        prev_argmax = 0;
        position_val = 0;
        return zero_state(err);
    }

    bool zero_state(std::string& err) {
        for (size_t b = 0; b < blocks.size(); ++b) {
            const BlockW& bw = blocks[b];
            if (bw.mixer == MixerKind::Gdp) {
                const size_t conv_n = (size_t) bw.gdp.conv_dim * (size_t) (cfg.gdp_conv_kernel - 1);
                const size_t st_n = (size_t) cfg.gdp_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
                if (cudaMemsetAsync(conv_state[b], 0, conv_n * sizeof(float), stream) != cudaSuccess ||
                    cudaMemsetAsync(gdp_state[b], 0, st_n * sizeof(float), stream) != cudaSuccess) {
                    err = "NEMOCHONK: state memset failed";
                    return false;
                }
            } else {
                if (ram_kv_enabled) {
                    // Pinned mapped host KV must be zeroed from the host (never cudaMemsetAsync); when the prefill
                    // mirror is live it is zeroed on the stream as well so a later mirror->pinned D2H stays zero.
                    const int si = sparse_layer_of_block[b];
                    const size_t off = (size_t) si * (size_t) ram_kv_geom.layer_bytes;
                    const size_t lb = (size_t) ram_kv_geom.layer_bytes;
                    if (h_ram_kv != nullptr) std::memset(h_ram_kv + off, 0, lb);
                    if (ram_kv_mirror_live && d_ram_kv_mirror != nullptr &&
                        cudaMemsetAsync(d_ram_kv_mirror + off, 0, lb, stream) != cudaSuccess) {
                        err = "NEMOCHONK: RAM KV mirror memset failed";
                        return false;
                    }
                } else {
                    if (cudaMemsetAsync(k_cache[b], 0, (size_t) capacity_val * cfg.head_dim, stream) != cudaSuccess ||
                        cudaMemsetAsync(v_cache[b], 0, (size_t) capacity_val * cfg.head_dim, stream) != cudaSuccess ||
                        cudaMemsetAsync(k_scales[b], 0, (size_t) capacity_val * cfg.kv_scale_blocks() * sizeof(float),
                                        stream) != cudaSuccess ||
                        cudaMemsetAsync(v_scales[b], 0, (size_t) capacity_val * cfg.kv_scale_blocks() * sizeof(float),
                                        stream) != cudaSuccess) {
                        err = "NEMOCHONK: KV cache memset failed";
                        return false;
                    }
                }
                if (bw.has_indexer) {
                    if (cudaMemsetAsync(idx_k_cache[b], 0, (size_t) capacity_val * cfg.dsa_head_dim, stream) !=
                            cudaSuccess ||
                        cudaMemsetAsync(idx_k_scales[b], 0, (size_t) capacity_val * sizeof(float), stream) !=
                            cudaSuccess) {
                        err = "NEMOCHONK: indexer cache memset failed";
                        return false;
                    }
                }
            }
        }
        if (ram_kv_enabled) {
            if (d_ram_kv_scratch != nullptr && ram_kv_geom.stage_bytes > 0 &&
                cudaMemsetAsync(d_ram_kv_scratch, 0, (size_t) ram_kv_geom.stage_bytes, stream) != cudaSuccess) {
                err = "NEMOCHONK: RAM KV scratch memset failed";
                return false;
            }
            if (h_ram_kv_sel != nullptr && ram_kv_geom.sel_bytes > 0)
                std::memset(h_ram_kv_sel, 0, (size_t) ram_kv_geom.sel_bytes);
            if (h_ram_kv_stage != nullptr && ram_kv_geom.stage_bytes > 0)
                std::memset(h_ram_kv_stage, 0, (size_t) ram_kv_geom.stage_bytes);
            ram_kv_mirror_dirty = false;
        }
        if (m1_done_cnt != nullptr && cs_w2_layout.strips > 0) {
            if (cudaMemsetAsync(m1_done_cnt, 0, (size_t) cs_w2_layout.strips * sizeof(int32_t), stream) != cudaSuccess) {
                err = "NEMOCHONK: m1_done_cnt memset failed";
                return false;
            }
        }
        if (stream != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(stream);
            if (se != cudaSuccess) {
                err = std::string("NEMOCHONK: state zero sync failed: ") + cudaGetErrorString(se);
                return false;
            }
        }
        return true;
    }

    bool forward_chunk_batched(const int32_t* toks, int C, std::string& err);
    bool forward_body(int32_t tok, bool use_dev_pos, int graph_max_n_pos, std::string& err);
    bool forward_local(int32_t tok, std::string& err);
    bool local_graphs_eligible() const;
    int local_sparse_split_k(int pos) const;
    int local_sparse_bucket(int pos) const;
    bool forward(int32_t tok, std::string& err);
};

// ----------------------------------------------------------------------------------------------------------------
// forward
// ----------------------------------------------------------------------------------------------------------------

bool NcEngine::Impl::forward(int32_t tok, std::string& err) {
    if (position_val >= capacity_val) {
        err = "NEMOCHONK: context capacity exceeded";
        return false;
    }
    if (tok < 0 || tok >= cfg.vocab_size) {
        err = "NEMOCHONK: token id out of vocabulary";
        return false;
    }
    const bool dumping = dump.enabled();
    // Phase 3B.5c Task 3: the first decode forward() after a batched prefill finalizes the RAM-KV mirror: copy the
    // mirror rows (prompt + any batched chunks) into pinned RAM KV, free the VRAM mirror and switch sparse caches to
    // the pinned host aliases.  Done here (not before the prefill logits/argmax, which forward_chunk_batched already
    // computed) so prefill argmax / logits are unaffected.  With no batched prefill (token-by-token prompt) the
    // mirror was never written: just free it and let the decode RAM-KV path handle the prompt rows.
    if (ram_kv_enabled && ram_kv_mirror_live) {
        if (!finalize_ram_kv_for_decode(err)) return false;
    }
    if (ram_kv_decode()) ++rk_tokens;
    // Phase 3B.5b: decode-token bookkeeping.  The lookahead/CPU-expert/promotion state is per request; only actual
    // decode tokens (cpu_experts_live is temporarily cleared around prompt chunks) count.
    if (lookahead_live && cpu_experts_live) ++la_stat_tokens;
    if (cpu_experts_live && vram_promote_enabled && pager.is_open()) {
        // Non-blocking: promotions whose copy event completed since the previous token become VRAM-visible now.
        if (!pager.poll_decode_promotions(/*wait_all=*/false, err)) return false;
        vram_promote_budget = vram_promote_max_per_tok;
    }
    // Phase 3B.5b Task 3: when eligible, decode runs through the local multi-segment CUDA graph path.
    if (local_graphs_eligible()) return forward_local(tok, err);
    // Phase 3A.7: full-token single-graph decode now also covers raw-bank all-VRAM models with non-16x256
    // sparse geometry (local synth): dev-pos sparse attention falls back to k_sparse_attn_dev_generic and
    // the MoE experts to raw indexed kernels keyed by device ids. 16x256 still uses the split kernel, so
    // its scratch and kv_block%4==0 are required only for that geometry. Real 95B (col4, all-VRAM) is
    // unchanged; raw all-VRAM itself is gated in open() (SLENDER_NC_RAW_ALLVRAM=0 opts out).
    const bool split_sparse_ok =
        !(cfg.num_q_heads == 16 && cfg.head_dim == 256) ||
        (m1_sp_split_scratch != nullptr && (cfg.kv_block_size() % 4) == 0);
    const bool can_full_graph =
        all_vram_preloaded && !host_embed && !dumping && use_cuda_graphs && use_full_graph &&
        cfg.top_k <= kNcMoeM1MaxK &&
        m1_expert_act != nullptr && m1_expert_out != nullptr && m1_done_cnt != nullptr &&
        split_sparse_ok &&
        d_tok_pos != nullptr && d_argmax != nullptr && h_tok_pos != nullptr && h_argmax != nullptr;
    if (can_full_graph) {
        const int POS = (int) position_val;
        int graph_key = 0;
        int graph_max_n_pos = std::min((int) capacity_val, cfg.dsa_topk);
        if ((POS + 1) > cfg.dsa_topk) {
            int bucket = std::max(1, cfg.dsa_topk * 2);
            while (bucket < (POS + 1) && bucket < (int) capacity_val) bucket <<= 1;
            if (bucket > (int) capacity_val) bucket = (int) capacity_val;
            graph_key = bucket;
            graph_max_n_pos = bucket;
        }
        cudaGraphExec_t exec = nullptr;
        for (const FullTokGraphEntry& fe : full_tok_graphs) {
            if (fe.key == graph_key) { exec = fe.exec; break; }
        }
        const bool dp_on = decode_profile;
        std::chrono::steady_clock::time_point dp_t0;
        if (dp_on) {
            dp_t0 = std::chrono::steady_clock::now();
            if (!dp_tok_ev0) cudaEventCreate(&dp_tok_ev0);
            if (!dp_tok_ev1) cudaEventCreate(&dp_tok_ev1);
            cudaEventRecord(dp_tok_ev0, stream);
        }
        h_tok_pos[0] = tok;
        h_tok_pos[1] = POS;
        if (cudaMemcpyAsync(d_tok_pos, h_tok_pos, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "NEMOCHONK: full-graph tok/pos H2D failed";
            return false;
        }
        if (exec == nullptr) {
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                err = "NEMOCHONK: full-graph BeginCapture failed";
                return false;
            }
            const bool ok = forward_body(tok, /*use_dev_pos=*/true, graph_max_n_pos, err);
            if (ok) {
                if (cudaMemcpyAsync(h_argmax, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    cudaGraph_t tmp = nullptr;
                    cudaStreamEndCapture(stream, &tmp);
                    if (tmp) cudaGraphDestroy(tmp);
                    err = "NEMOCHONK: full-graph argmax D2H failed";
                    return false;
                }
                // Phase 3A.7: generic-geometry full graph also captures a pinned logits D2H copy (synth A/B
                // can compare logits bitwise); 16x256 keeps the argmax-only graph unchanged.
                if (h_logits_pinned != nullptr &&
                    cudaMemcpyAsync(h_logits_pinned, logits_dev, (size_t) cfg.vocab_size * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    cudaGraph_t tmp = nullptr;
                    cudaStreamEndCapture(stream, &tmp);
                    if (tmp) cudaGraphDestroy(tmp);
                    err = "NEMOCHONK: full-graph logits D2H failed";
                    return false;
                }
            }
            cudaGraph_t graph = nullptr;
            const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
            if (!ok || ec != cudaSuccess || graph == nullptr) {
                if (graph) cudaGraphDestroy(graph);
                if (ok) err = std::string("NEMOCHONK: full-graph EndCapture failed: ") + cudaGetErrorString(ec);
                return false;
            }
            const cudaError_t ei = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            cudaGraphDestroy(graph);
            if (ei != cudaSuccess || exec == nullptr) {
                err = std::string("NEMOCHONK: full-graph Instantiate failed: ") + cudaGetErrorString(ei);
                return false;
            }
            full_tok_graphs.push_back(FullTokGraphEntry{graph_key, exec});
        }
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
            err = "NEMOCHONK: full-graph Launch failed";
            return false;
        }
        if (dp_on) {
            cudaEventRecord(dp_tok_ev1, stream);
            ++dp_launches;
            ++dp_graph_launches;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "NEMOCHONK: full-graph sync failed";
            return false;
        }
        if (dp_on) {
            ++dp_syncs;
            float tok_ms = 0.0f;
            if (cudaEventElapsedTime(&tok_ms, dp_tok_ev0, dp_tok_ev1) == cudaSuccess) {
                dp_span_ms += (double) tok_ms;
            }
            dp_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dp_t0).count();
            ++dp_tokens;
        }
        prev_argmax = h_argmax[0];
        // Phase 3A.7: publish the pinned full-graph logits copy (generic geometry only; null for 16x256).
        if (h_logits_pinned != nullptr) {
            std::memcpy(logits_host.data(), h_logits_pinned, (size_t) cfg.vocab_size * sizeof(float));
        }
        ++position_val;
        return true;
    }
    return forward_body(tok, /*use_dev_pos=*/false, 0, err);
}

bool NcEngine::Impl::forward_body(int32_t tok, bool use_dev_pos, int graph_max_n_pos, std::string& err) {
    if (position_val >= capacity_val) {
        err = "NEMOCHONK: context capacity exceeded";
        return false;
    }
    if (tok < 0 || tok >= cfg.vocab_size) {
        err = "NEMOCHONK: token id out of vocabulary";
        return false;
    }
    const int POS = (int) position_val;
    const int32_t* d_tok_ptr = d_tok_pos;
    const int32_t* d_pos_ptr = d_tok_pos ? (d_tok_pos + 1) : nullptr;
    const int H = cfg.hidden_size;
    const int heads = cfg.gdp_heads;
    const int qk = cfg.gdp_qk_head_dim;
    const int vd = cfg.gdp_v_head_dim;
    const int Hh = cfg.gdp_householder;
    const float eps = cfg.norm_eps;
    const float dsa_eps = cfg.dsa_norm_eps;

    auto dname = [POS](int b, const char* suffix) {
        char buf[160];
        if (b < 0)
            std::snprintf(buf, sizeof(buf), "t%04d_%s", POS, suffix);
        else
            std::snprintf(buf, sizeof(buf), "t%04d_blk%02d_%s", POS, b, suffix);
        return std::string(buf);
    };
    const bool dumping = dump.enabled();
    const bool dp_on = decode_profile && !dumping && !use_dev_pos;
    // Phase 3B.5c P9: one token per decode forward with the CPU-expert path live.
    if (cpu_prof && cpu_experts_live && !use_dev_pos && !dumping) ++p9_tokens;
    std::chrono::steady_clock::time_point dp_t0;
    if (dp_on) {
        dp_t0 = std::chrono::steady_clock::now();
        dp_span_cursor = 0;
        if (!dp_tok_ev0) cudaEventCreate(&dp_tok_ev0);
        if (!dp_tok_ev1) cudaEventCreate(&dp_tok_ev1);
        cudaEventRecord(dp_tok_ev0, stream);
    }
    auto dp_begin = [&](int bucket) -> int {
        if (!dp_on) return -1;
        if (dp_span_cursor >= dp_spans.size()) {
            DecodeProfSpan sp;
            sp.bucket = bucket;
            cudaEventCreate(&sp.ev0);
            cudaEventCreate(&sp.ev1);
            dp_spans.push_back(sp);
        }
        const int idx = (int) dp_span_cursor++;
        dp_spans[(size_t) idx].bucket = bucket;
        cudaEventRecord(dp_spans[(size_t) idx].ev0, stream);
        return idx;
    };
    auto dp_end = [&](int idx) {
        if (!dp_on || idx < 0) return;
        cudaEventRecord(dp_spans[(size_t) idx].ev1, stream);
    };
    auto dp_k = [&](int n = 1) { if (dp_on) dp_launches += (uint64_t) n; };
    auto dp_g = [&](int inner_k) { if (dp_on) { ++dp_launches; ++dp_graph_launches; dp_graph_kernels += (uint64_t) inner_k; } };
    auto dp_s = [&]() { if (dp_on) ++dp_syncs; };

    float* S0 = streams0;
    float* S1 = streams1;
    float* S2 = streams2;

#define TRY_K(expr)          \
    do {                     \
        if (!(expr)) return false; \
    } while (0)

    {
        const int sp_m = dp_begin(DP_MISC);
        if (host_embed) {
            const uint16_t* row = embed_host.data() + (size_t) tok * (size_t) H;
            const cudaError_t ce =
                cudaMemcpyAsync(embed_row, row, (size_t) H * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("NEMOCHONK: embedding row upload failed: ") + cudaGetErrorString(ce);
                return false;
            }
            // Phase 3A.7: fused embed + S0/S1/S2 copy (was nc_embed + 3x nc_copy = 4 launches).
            if (use_fused_misc) TRY_K(nc_embed_wide(embed_row, H, 0, h0, S0, S1, S2, err, stream));
            else TRY_K(nc_embed(embed_row, H, 0, h0, err, stream));
        } else if (use_dev_pos) {
            if (use_fused_misc) TRY_K(nc_embed_wide_dev(embed, H, d_tok_ptr, h0, S0, S1, S2, err, stream));
            else TRY_K(nc_embed_dev(embed, H, d_tok_ptr, h0, err, stream));
        } else {
            if (use_fused_misc) TRY_K(nc_embed_wide(embed, H, tok, h0, S0, S1, S2, err, stream));
            else TRY_K(nc_embed(embed, H, tok, h0, err, stream));
        }
        if (use_fused_misc) {
            dp_k(1);
        } else {
            TRY_K(nc_copy(h0, H, S0, err, stream));
            TRY_K(nc_copy(h0, H, S1, err, stream));
            TRY_K(nc_copy(h0, H, S2, err, stream));
            dp_k(4);
        }
        dp_end(sp_m);
    }
    if (dumping) dump.add_device(dname(-1, "embed"), h0, (size_t) H);

    // Phase 3A.7: set when the previous block's post-FFN fused write+RMSNorm already produced h_mix
    // for this block (only for non-MoE blocks, which have no shortcut read before their mixer input).
    bool h_mix_precomputed = false;
    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const int b = (int) bi;
        const BlockW& bw = blocks[bi];
        // Pre-attention shortcut read + hoisted router/down/prefetch for MoE blocks (NC-3).
        bool moe_hoisted = false;
        bool router_poll_pending = false;
        // NC-4: set when this MoE block's router latent was queued D2H for the CPU-expert pool.
        bool latent_copy_pending = false;
        uint32_t router_cur_seq = 0;
        int32_t ids_hoist_i32[64];
        float w_hoist[64];
        int ids_hoist[64];
        if (bw.ffn == FfnKind::Moe) {
            const MoeW& m = bw.moe;
            // Phase 3B.5b: GPU d=+1 lookahead for the next MoE ordinal, launched BEFORE the router kernel so it is
            // stream-ordered ahead of the router's mapped-sequence publish (the host poll then also guarantees the
            // lookahead outputs are ready).  It reads the pre-mixer S0/S1/S2 and the target layer's resident router
            // tables; no h_sc D2H and no CPU BF16 GEMV remain in the decode path.
            TRY_K(launch_gpu_lookahead(m, S0, S1, S2, err));
            if (lookahead_live && m.ordinal >= 0 && m.ordinal + 1 < cfg.n_moe_blocks) dp_k(1);
            const int sp_r = dp_begin(DP_MOE_ROUTER);
            // Phase 3A.7: all-VRAM router path also for raw banks (col4 unchanged; raw-bank all-VRAM is
            // gated in open()). mapped_router stays false here, so no event query / host poll in capture.
            const bool av_router = all_vram_preloaded && cfg.top_k <= kNcMoeM1MaxK;
            const bool mapped_router = !av_router && use_mapped_router && cfg.top_k <= kNcMoeM1MaxK &&
                                       h_mapped_rseq != nullptr && ev_router != nullptr;
            // Phase 3A.7: ONE fused launch (wide-read RMSNorm + gate GEMV + down GEMV + parallel top-k)
            // replaces the four-kernel sequence below.  h_sc is consumed only by gate/down inside this
            // stage and router_logits only by top-k, so the fused kernel keeps both in shared/global scratch
            // and writes router_ids_dev/router_weights_dev (+ mapped pinned outputs on the mapped path) and
            // latent directly.  The old path is kept verbatim for dumping, top_k > 64, ineligible shapes and
            // SLENDER_NC_FUSED_ROUTER=0 A/B runs.
            const bool fused_router = use_fused_router && !dumping && cfg.top_k <= 64 &&
                                      router_gate_done != nullptr &&
                                      nc_moe_router_fused_ok(H, cfg.num_experts, cfg.expert_latent_dim, cfg.top_k);
            if (fused_router) {
                int32_t* f_mapped_ids = nullptr;
                float* f_mapped_wts = nullptr;
                uint32_t* f_mapped_seq = nullptr;
                uint32_t f_seq = 0;
                if (mapped_router) {
                    router_cur_seq = ++router_seq_counter;
                    if (router_cur_seq == 0) router_cur_seq = ++router_seq_counter;
                    f_mapped_ids = d_mapped_rids + (size_t) b * kNcMoeM1MaxK;
                    f_mapped_wts = d_mapped_rwts + (size_t) b * kNcMoeM1MaxK;
                    f_mapped_seq = d_mapped_rseq + b;
                    f_seq = router_cur_seq;
                }
                TRY_K(nc_moe_router_fused(S0, S1, S2, m.shortcut_read_f[0], m.shortcut_read_f[1],
                                          m.shortcut_read_f[2], m.shortcut_norm, H, eps, m.gate, m.down,
                                          cfg.num_experts, cfg.expert_latent_dim, m.biases_dev, cfg.top_k,
                                          cfg.routed_scale, router_logits, latent, router_ids_dev,
                                          router_weights_dev, f_mapped_ids, f_mapped_wts, f_mapped_seq, f_seq,
                                          router_gate_done, err, stream));
                dp_k(1);
                if (av_router) {
                    // 100%-VRAM-resident zero-sync/zero-poll path (A100 80GB / G4 96GB): mapped pointers are
                    // nullptr, so the kernel does no mapped writes, no __threadfence_system and no seq store.
                    dp_end(sp_r);
                    moe_hoisted = true;
                } else if (mapped_router) {
                    // NC-3 zero-sync path: the last gate warp wrote the mapped pinned ids/weights + seq stamp
                    // inside the fused kernel; nudge the WDDM flush without stalling and poll on CPU later.
                    cudaEventRecord(ev_router, stream);
                    cudaEventQuery(ev_router);  // nudge WDDM flush without stalling
                    dp_end(sp_r);
                    router_poll_pending = true;
                    moe_hoisted = true;
                } else {
                    // Fallback hoist: copy the top-k to host, sync, and prefetch expert pages before the mixer.
                    const cudaError_t ce_id = cudaMemcpyAsync(ids_hoist_i32, router_ids_dev,
                                                              (size_t) cfg.top_k * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                                              stream);
                    const cudaError_t ce_w = cudaMemcpyAsync(w_hoist, router_weights_dev,
                                                             (size_t) cfg.top_k * sizeof(float), cudaMemcpyDeviceToHost,
                                                             stream);
                    if (ce_id != cudaSuccess || ce_w != cudaSuccess) {
                        err = "NEMOCHONK: hoisted router top-k copy failed";
                        return false;
                    }
                    std::chrono::steady_clock::time_point t_rs;
                    if (dp_on) t_rs = std::chrono::steady_clock::now();
                    if (cudaStreamSynchronize(stream) != cudaSuccess) {
                        err = "NEMOCHONK: hoisted router sync failed";
                        return false;
                    }
                    dp_s();
                    if (dp_on) dp_router_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rs).count();
                    for (int k = 0; k < cfg.top_k; ++k) ids_hoist[k] = (int) ids_hoist_i32[k];
                    dp_end(sp_r);
                    const int sp_p = dp_begin(DP_MOE_PAGER_H2D);
                    std::chrono::steady_clock::time_point t_pg;
                    if (dp_on) t_pg = std::chrono::steady_clock::now();
                    pager.begin_layer();
                    // NC-4: with the CPU-expert path the exact reads are deferred until after the hot-VRAM split, so
                    // hot GPU experts can run first (and no H2D is queued for non-VRAM experts).
                    if (!cpu_experts_live && !pager.prefetch(m.ordinal, ids_hoist, cfg.top_k, err, stream)) return false;
                    if (dp_on) dp_pager_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                    dp_end(sp_p);
                    moe_hoisted = true;
                }
            } else {
            // Old four-kernel path, kept verbatim (dumping / top_k > 64 / ineligible shapes / A/B runs).
            TRY_K(nc_wide_read_rmsnorm(S0, S1, S2, m.shortcut_read_f[0], m.shortcut_read_f[1],
                                       m.shortcut_read_f[2], m.shortcut_norm, H, eps, h_sc, err, stream));
            dp_k(1);
            if (dumping) dump.add_device(dname(b, "h_sc"), h_sc, (size_t) H);
            if (!dumping && cfg.top_k <= 64) {
                TRY_K(nc_linear(h_sc, m.gate, H, cfg.num_experts, router_logits, err, stream));
                if (all_vram_preloaded && cfg.top_k <= kNcMoeM1MaxK) {
                    // Phase 3A.5: 100%-VRAM-resident zero-sync/zero-poll path (A100 80GB / G4 96GB);
                    // Phase 3A.7: also raw-bank all-VRAM (raw indexed experts keyed by router_ids_dev).
                    TRY_K(nc_moe_router_topk(router_logits, m.biases_dev, cfg.num_experts, cfg.top_k, cfg.routed_scale,
                                             router_ids_dev, router_weights_dev, err, stream));
                    dp_k(2);
                    TRY_K(linear_apply(LinearW{false, H, cfg.expert_latent_dim, m.down, nullptr, nullptr}, h_sc, latent,
                                        err));
                    dp_k(1);
                    dp_end(sp_r);
                    moe_hoisted = true;
                } else if (use_mapped_router && cfg.top_k <= kNcMoeM1MaxK && h_mapped_rseq != nullptr && ev_router != nullptr) {
                    // NC-3 zero-sync path: write router results to non-WC mapped pinned RAM, flush WDDM with
                    // cudaEventQuery, and launch m.down + mixer + shared_expert BEFORE polling on CPU.
                    router_cur_seq = ++router_seq_counter;
                    if (router_cur_seq == 0) router_cur_seq = ++router_seq_counter;
                    TRY_K(nc_moe_router_topk_mapped(router_logits, m.biases_dev, cfg.num_experts, cfg.top_k,
                                                    cfg.routed_scale, router_ids_dev, router_weights_dev,
                                                    d_mapped_rids + (size_t) b * kNcMoeM1MaxK,
                                                    d_mapped_rwts + (size_t) b * kNcMoeM1MaxK,
                                                    d_mapped_rseq + b, router_cur_seq, err, stream));
                    cudaEventRecord(ev_router, stream);
                    cudaEventQuery(ev_router);  // nudge WDDM flush without stalling
                    dp_k(2);
                    TRY_K(linear_apply(LinearW{false, H, cfg.expert_latent_dim, m.down, nullptr, nullptr}, h_sc, latent,
                                        err));
                    dp_k(1);
                    dp_end(sp_r);
                    router_poll_pending = true;
                    moe_hoisted = true;
                } else {
                    TRY_K(nc_moe_router_topk(router_logits, m.biases_dev, cfg.num_experts, cfg.top_k, cfg.routed_scale,
                                             router_ids_dev, router_weights_dev, err, stream));
                    dp_k(2);
                    const cudaError_t ce_id = cudaMemcpyAsync(ids_hoist_i32, router_ids_dev,
                                                              (size_t) cfg.top_k * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                                              stream);
                    const cudaError_t ce_w = cudaMemcpyAsync(w_hoist, router_weights_dev,
                                                             (size_t) cfg.top_k * sizeof(float), cudaMemcpyDeviceToHost,
                                                             stream);
                    if (ce_id != cudaSuccess || ce_w != cudaSuccess) {
                        err = "NEMOCHONK: hoisted router top-k copy failed";
                        return false;
                    }
                    std::chrono::steady_clock::time_point t_rs;
                    if (dp_on) t_rs = std::chrono::steady_clock::now();
                    if (cudaStreamSynchronize(stream) != cudaSuccess) {
                        err = "NEMOCHONK: hoisted router sync failed";
                        return false;
                    }
                    dp_s();
                    if (dp_on) dp_router_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rs).count();
                    for (int k = 0; k < cfg.top_k; ++k) ids_hoist[k] = (int) ids_hoist_i32[k];
                    TRY_K(linear_apply(LinearW{false, H, cfg.expert_latent_dim, m.down, nullptr, nullptr}, h_sc, latent,
                                        err));
                    dp_k(1);
                    dp_end(sp_r);
                    const int sp_p = dp_begin(DP_MOE_PAGER_H2D);
                    std::chrono::steady_clock::time_point t_pg;
                    if (dp_on) t_pg = std::chrono::steady_clock::now();
                    pager.begin_layer();
                    if (!cpu_experts_live && !pager.prefetch(m.ordinal, ids_hoist, cfg.top_k, err, stream)) return false;
                    if (dp_on) dp_pager_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                    dp_end(sp_p);
                    moe_hoisted = true;
                }
            } else {
                dp_end(sp_r);
            }
            }
        }
        // NC-4: publish the router latent to pinned host memory AFTER the router/down stage and BEFORE the mixer
        // launch (stream order guarantees the copy sees the router output).  The CPU-expert pool consumes the 3 KB
        // latent.  Phase 3B.5b: the d=+1 lookahead no longer copies S0/S1/S2 (it runs on the GPU from the resident
        // router tables), so only this latent D2H remains here.
        if (bw.ffn == FfnKind::Moe && !all_vram_preloaded && !dumping) {
            if (cpu_experts_live && h_latent_pinned != nullptr && ev_latent != nullptr) {
                const cudaError_t ce = cudaMemcpyAsync(h_latent_pinned, latent,
                                                       (size_t) cfg.expert_latent_dim * sizeof(float),
                                                       cudaMemcpyDeviceToHost, stream);
                if (ce != cudaSuccess) {
                    err = std::string("NEMOCHONK: CPU-expert latent D2H failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                if (cudaEventRecord(ev_latent, stream) != cudaSuccess) {
                    err = "NEMOCHONK: CPU-expert latent event record failed";
                    return false;
                }
                latent_copy_pending = true;
            }
        }
        // Mixer input: fused wide read + RMSNorm (NC-3). Phase 3A.7: for a non-MoE block following a
        // block with an FFN, this was already produced by the previous block's fused post-FFN write.
        {
            if (h_mix_precomputed) {
                h_mix_precomputed = false;
            } else {
                const int sp_m = dp_begin(DP_MISC);
                TRY_K(nc_wide_read_rmsnorm(S0, S1, S2, bw.read_f[0], bw.read_f[1], bw.read_f[2],
                                           bw.attn_norm, H, eps, h_mix, err, stream));
                dp_k(1);
                dp_end(sp_m);
            }
        }
        if (dumping) dump.add_device(dname(b, "h_mix"), h_mix, (size_t) H);

        if (bw.mixer == MixerKind::Gdp) {
            const GdpW& g = bw.gdp;
            const bool can_fused6 = g.wq_pal.valid() && g.wk_pal.valid() && g.wv_pal.valid() &&
                                    g.wo_gate_pal.valid() && g.w_decay_pal.valid() && g.w_beta_pal.valid();
            auto run_gdp = [&]() -> bool {
                const int sp_gp = dp_on ? dp_begin(DP_GDP_PROJ) : -1;
                if (can_fused6) {
                    NcPal12Proj6 p6;
                    p6.w[0] = g.wq_pal;       p6.y[0] = gmixed;
                    p6.w[1] = g.wk_pal;       p6.y[1] = gmixed + g.q_dim;
                    p6.w[2] = g.wv_pal;       p6.y[2] = gmixed + g.q_dim + g.k_dim;
                    p6.w[3] = g.wo_gate_pal;  p6.y[3] = ggate;
                    p6.w[4] = g.w_decay_pal;  p6.y[4] = gdecay;
                    p6.w[5] = g.w_beta_pal;   p6.y[5] = gbeta;
                    p6.in_dim = H;
                    TRY_K(nc_linear_pal12_fused6(h_mix, p6, err, stream));
                    if (dp_on) { dp_end(sp_gp); dp_k(1); }
                } else {
                    TRY_K(gdp_linear_m1(h_mix, g.wq, g.wq_pal, H, g.q_dim, gmixed, err));
                    TRY_K(gdp_linear_m1(h_mix, g.wk, g.wk_pal, H, g.k_dim, gmixed + g.q_dim, err));
                    TRY_K(gdp_linear_m1(h_mix, g.wv, g.wv_pal, H, g.v_dim, gmixed + g.q_dim + g.k_dim, err));
                    TRY_K(gdp_linear_m1(h_mix, g.wo_gate, g.wo_gate_pal, H, g.out_dim, ggate, err));
                    TRY_K(gdp_linear_m1(h_mix, g.w_decay, g.w_decay_pal, H, heads, gdecay, err));
                    TRY_K(gdp_linear_m1(h_mix, g.w_beta, g.w_beta_pal, H, heads * Hh, gbeta, err));
                    if (dp_on) { dp_end(sp_gp); dp_k(6); }
                }
                const int sp_gr = dp_on ? dp_begin(DP_GDP_REC) : -1;
                TRY_K(nc_causal_conv_silu(gmixed, g.conv, conv_state[bi], g.conv_dim, cfg.gdp_conv_kernel, gconv,
                                          err, stream));
                const float* qc = gconv;
                const float* kc = gconv + g.q_dim;
                const float* vc = gconv + g.q_dim + g.k_dim;
                const float qscale = 1.0f / std::sqrt((float) qk);
                TRY_K(nc_gdp_l2norm_gates(qc, kc, gdecay, gbeta, g.dt_bias, g.A_log, heads, Hh, qk, qscale, 1e-6f,
                                          gqn, gkn, gg, gbeta_s, err, stream));
                TRY_K(nc_gdp_recurrence(gqn, gkn, vc, gg, gbeta_s, gdp_state[bi], heads, Hh, qk, vd, gdpo, err, stream));
                TRY_K(nc_rmsnorm_gated(gdpo, ggate, g.o_norm, heads, vd, eps, gdpnorm, err, stream));
                if (dp_on) { dp_end(sp_gr); dp_k(4); }
                const int sp_go = dp_on ? dp_begin(DP_GDP_PROJ) : -1;
                TRY_K(gdp_linear_m1(gdpnorm, g.wo, g.wo_pal, g.out_dim, H, mixer_out, err));
                if (dp_on) { dp_end(sp_go); dp_k(1); }
                return true;
            };
            if (use_cuda_graphs && !dumping && !dp_on && !use_dev_pos && bi < gdp_graphs.size()) {
                if (gdp_graphs[bi] == nullptr) {
                    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        const bool ok = run_gdp();
                        cudaGraph_t graph = nullptr;
                        const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
                        if (ec == cudaSuccess && ok && graph != nullptr) {
                            const cudaError_t ei = cudaGraphInstantiate(&gdp_graphs[bi], graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                            if (ei != cudaSuccess) {
                                std::fprintf(stderr, "nemochonk: gdp graph[%zu] instantiate failed: %s\n", bi, cudaGetErrorString(ei));
                                gdp_graphs[bi] = nullptr;
                                if (!run_gdp()) return false;
                            }
                        } else {
                            if (ec != cudaSuccess) {
                                std::fprintf(stderr, "nemochonk: gdp graph[%zu] end capture failed: %s\n", bi, cudaGetErrorString(ec));
                            }
                            if (graph != nullptr) cudaGraphDestroy(graph);
                            if (!ok) return false;
                            if (!run_gdp()) return false;
                        }
                    } else {
                        if (!run_gdp()) return false;
                    }
                }
                if (gdp_graphs[bi] != nullptr) {
                    if (cudaGraphLaunch(gdp_graphs[bi], stream) != cudaSuccess) {
                        err = "NEMOCHONK: GDP cudaGraphLaunch failed";
                        return false;
                    }
                }
            } else {
                if (!run_gdp()) return false;
            }
        } else {
            const SparseW& sp = bw.sparse;
            const bool rk = ram_kv_decode();
            const bool idx_bypass = use_idx_bypass && !dumping && (POS + 1) <= cfg.dsa_topk;
            auto lin_k = [&](const LinearW& L) -> int { return L.mxfp8 ? 2 : 1; };
            {
                const int sp_ap = dp_begin(DP_ATTN_PROJ);
                TRY_K(linear_apply(sp.wq, h_mix, sq, err));
                TRY_K(linear_apply(sp.wk, h_mix, sk, err));
                TRY_K(linear_apply(sp.wv, h_mix, sv, err));
                dp_k(lin_k(sp.wq) + lin_k(sp.wk) + lin_k(sp.wv));
                dp_end(sp_ap);
            }
            int sel_count = 0;
            if (sp.has_indexer) {
                const int sp_ai = dp_begin(DP_ATTN_IDX_TOPK);
                if (idx_bypass) {
                    // Phase 3A.7 short-context bypass (seq_len <= dsa_topk): the indexer would select every
                    // prior position, so the identity ids are filled directly and q-norm / idx_wq_b /
                    // idx_weights / q-quant / scores / top-k are skipped. The indexer-K cache row for this
                    // position is still computed and stored: once seq_len crosses dsa_topk the full path
                    // scores against k_cache[0..POS], so token-by-token runs that cross 2048 stay exact
                    // (batched prefill already fills the cache for prompt positions).
                    TRY_K(linear_apply(sp.idx_wk, h_mix, idx_kraw, err));
                    if (use_dev_pos) {
                        TRY_K(nc_indexer_k_store_dev(idx_kraw, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps,
                                                     d_pos_ptr, idx_k_cache[bi], idx_k_scales[bi], err, stream));
                        TRY_K(nc_iota_i32_dev(selected, d_pos_ptr, graph_max_n_pos, err, stream));
                        sel_count = cfg.dsa_topk;
                    } else {
                        TRY_K(nc_indexer_k_store(idx_kraw, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps, POS,
                                                 idx_k_cache[bi], idx_k_scales[bi], err, stream));
                        TRY_K(nc_iota_i32(selected, POS + 1, err, stream));
                        sel_count = POS + 1;
                    }
                    dp_k(lin_k(sp.idx_wk) + 2);  // idx_wk GEMV + indexer-K store + identity fill
                } else {
                    // Full indexer path: seq_len > dsa_topk (or a tensor-dump reference run).
                    TRY_K(nc_layernorm(h_mix, sp.qnorm_w, sp.qnorm_b, H, dsa_eps, idx_qin, err, stream));
                    TRY_K(linear_apply(sp.idx_wq_b, idx_qin, idx_qraw, err));
                    TRY_K(linear_apply(sp.idx_wk, h_mix, idx_kraw, err));
                    TRY_K(linear_apply(sp.idx_weights, h_mix, idx_weights, err));
                    dp_k(1 + lin_k(sp.idx_wq_b) + lin_k(sp.idx_wk) + lin_k(sp.idx_weights));
                    const float wscale = (1.0f / std::sqrt((float) cfg.dsa_head_dim)) *
                                         (1.0f / std::sqrt((float) cfg.dsa_indexer_heads));
                    TRY_K(nc_indexer_q_quant(idx_qraw, idx_weights, wscale, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                             idx_qbytes, idx_wprime, err, stream));
                    if (use_dev_pos) {
                        TRY_K(nc_indexer_k_store_dev(idx_kraw, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps,
                                                     d_pos_ptr, idx_k_cache[bi], idx_k_scales[bi], err, stream));
                    } else {
                        TRY_K(nc_indexer_k_store(idx_kraw, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps, POS,
                                                 idx_k_cache[bi], idx_k_scales[bi], err, stream));
                    }
                    dp_k(2);
                    if (use_dev_pos) {
                        // idx_bypass is false with use_dev_pos (dev-pos implies !dumping), so seq_len > dsa_topk.
                        TRY_K(nc_indexer_scores_dev(idx_qbytes, idx_wprime, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                                    idx_k_cache[bi], idx_k_scales[bi], d_pos_ptr, graph_max_n_pos,
                                                    scores, err, stream));
                        TRY_K(nc_dsa_topk_gpu_dev(scores, d_pos_ptr, cfg.dsa_topk, graph_max_n_pos, selected, err,
                                                  stream));
                        if (rk) {
                            TRY_K(nc_ram_kv_publish_selected(selected, cfg.dsa_topk, d_ram_kv_sel, err, stream));
                            dp_k(1);
                        }
                        sel_count = cfg.dsa_topk;
                    } else if (!dumping) {
                        TRY_K(nc_indexer_scores(idx_qbytes, idx_wprime, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                                idx_k_cache[bi], idx_k_scales[bi], POS + 1, scores, err, stream));
                        const int kk = std::min(cfg.dsa_topk, POS + 1);
                        TRY_K(nc_dsa_topk_gpu(scores, POS + 1, kk, selected, err, stream));
                        if (rk) {
                            // Phase 3B.5c Task 3: publish the ascending top-k ids to mapped pinned memory for the
                            // E-core gather (fenced); the stream event after the KV store covers both.
                            TRY_K(nc_ram_kv_publish_selected(selected, kk, d_ram_kv_sel, err, stream));
                            dp_k(1);
                        }
                        dp_k(2);
                        sel_count = kk;
                    } else {
                        TRY_K(nc_indexer_scores(idx_qbytes, idx_wprime, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                                idx_k_cache[bi], idx_k_scales[bi], POS + 1, scores, err, stream));
                        std::vector<float> host_scores((size_t) (POS + 1));
                        const cudaError_t ce = cudaMemcpyAsync(host_scores.data(), scores,
                                                               host_scores.size() * sizeof(float),
                                                               cudaMemcpyDeviceToHost, stream);
                        if (ce != cudaSuccess) {
                            err = std::string("NEMOCHONK: score copy failed: ") + cudaGetErrorString(ce);
                            return false;
                        }
                        if (cudaStreamSynchronize(stream) != cudaSuccess) {
                            err = "NEMOCHONK: score sync failed";
                            return false;
                        }
                        const int kk = std::min(cfg.dsa_topk, POS + 1);
                        std::vector<int> rank = select_topk(host_scores.data(), POS + 1, kk);
                        std::vector<int32_t> sel(rank.begin(), rank.end());
                        std::sort(sel.begin(), sel.end());
                        if (dumping) {
                            std::vector<float> ids_f((size_t) cfg.dsa_topk, -1.0f);
                            for (int i = 0; i < kk; ++i) ids_f[(size_t) i] = (float) rank[(size_t) i];
                            dump.add_host(dname(b, "indexer_ids"), ids_f.data(), ids_f.size());
                        }
                        const cudaError_t ce2 = cudaMemcpyAsync(selected, sel.data(),
                                                                sel.size() * sizeof(int32_t),
                                                                cudaMemcpyHostToDevice, stream);
                        if (ce2 != cudaSuccess) {
                            err = std::string("NEMOCHONK: selected ids upload failed: ") +
                                  cudaGetErrorString(ce2);
                            return false;
                        }
                        if (cudaStreamSynchronize(stream) != cudaSuccess) {
                            err = "NEMOCHONK: selected ids sync failed";
                            return false;
                        }
                        sel_count = kk;
                    }
                }
                dp_end(sp_ai);
            } else {
                const int sp_ai = dp_begin(DP_ATTN_IDX_TOPK);
                if (use_dev_pos) {
                    TRY_K(nc_iota_i32_dev(selected, d_pos_ptr, graph_max_n_pos, err, stream));
                    sel_count = graph_max_n_pos;
                } else {
                    TRY_K(nc_iota_i32(selected, POS + 1, err, stream));
                    sel_count = POS + 1;
                }
                dp_k(1);
                dp_end(sp_ai);
            }
            const int kv_block = cfg.kv_block_size();
            const float attn_scale = 1.0f / std::sqrt((float) cfg.head_dim);
            // Phase 3A.7: adaptive Split-K from the active key count only: clamp(ceil(sel_count/32),1,64).
            // Dev-pos: sel_count is dsa_topk (the graph-wide active-key upper bound, 2048 -> 64 splits), so
            // each captured graph keeps a fixed split count; the kernel still clamps to *d_pos+1.
            const int sp_split_k = nc_m1_sp_split_k(sel_count);
            if (rk) {
                // Phase 3B.5c Task 3: pinned-RAM KV decode path (host-pos eager forward_body; graph-off PROFILE=1 /
                // LOCAL_GRAPHS=0).  Order: KV store current row -> mapped pinned RAM (fenced) -> event -> host wait ->
                // E-core gather selected rows into the 4-region staging -> one bulk H2D into the VRAM scratch ->
                // existing full-cache sparse attention on the scratch with the static iota `selected` (bitwise same
                // rows/order as the full-cache kernel).
                const int si = sparse_layer_of_block[(size_t) b];
                const RamKvLayerPtrs& rl = ram_kv_layers[(size_t) si];
                const int sp_rk = dp_begin(DP_RAM_KV);
                TRY_K(nc_kv_quant_store_ram(sk, sv, cfg.head_dim, kv_block, POS, rl.d_k, rl.d_ksc, rl.d_v, rl.d_vsc,
                                            err, stream));
                dp_k(1);
                if (cudaEventRecord(ev_ram_pre, stream) != cudaSuccess) {
                    err = "NEMOCHONK: RAM-KV pre event record failed";
                    return false;
                }
                auto rk_t0 = std::chrono::steady_clock::now();
                if (cudaEventSynchronize(ev_ram_pre) != cudaSuccess) {
                    err = "NEMOCHONK: RAM-KV pre event sync failed";
                    return false;
                }
                rk_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rk_t0).count();
                dp_s();
                const bool pub = sp.has_indexer && !idx_bypass;
                const int32_t* ids_src = pub ? h_ram_kv_sel : ram_kv_iota_host.data();
                rk_t0 = std::chrono::steady_clock::now();
                ram_kv_pool->gather(rl.h_k, rl.h_v, rl.h_ksc, rl.h_vsc, ids_src, sel_count, ram_kv_geom,
                                    h_ram_kv_stage);
                rk_gather_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rk_t0).count();
                ++rk_gathers;
                ++rk_layers;
                rk_t0 = std::chrono::steady_clock::now();
                if (cudaMemcpyAsync(d_ram_kv_scratch, h_ram_kv_stage, (size_t) ram_kv_geom.stage_bytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    err = "NEMOCHONK: RAM-KV staging H2D failed";
                    return false;
                }
                rk_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rk_t0).count();
                rk_h2d_bytes += (uint64_t) ram_kv_geom.stage_bytes;
                dp_k(1);
                dp_end(sp_rk);
                const uint8_t* sc = d_ram_kv_scratch;
                const uint8_t* skc = sc + (size_t) ram_kv_geom.st_off_k;
                const uint8_t* svc = sc + (size_t) ram_kv_geom.st_off_v;
                const float* sksc = reinterpret_cast<const float*>(sc + (size_t) ram_kv_geom.st_off_ksc);
                const float* svsc = reinterpret_cast<const float*>(sc + (size_t) ram_kv_geom.st_off_vsc);
                const int sp_as = dp_begin(DP_ATTN_SP);
                if (use_dev_pos) {
                    TRY_K(nc_sparse_attn_dev(sq, skc, sksc, svc, svsc, d_ram_kv_iota, d_pos_ptr, sel_count,
                                             cfg.num_q_heads, cfg.head_dim, kv_block, attn_scale, s_attn, err, stream,
                                             m1_sp_split_scratch, sp_split_k));
                    dp_k(1);
                } else {
                    const bool use_sp_split = (m1_sp_split_scratch != nullptr && sel_count >= 128 &&
                                               cfg.num_q_heads == 16 && cfg.head_dim == 256);
                    TRY_K(nc_sparse_attn(sq, skc, sksc, svc, svsc, d_ram_kv_iota, sel_count, cfg.num_q_heads,
                                         cfg.head_dim, kv_block, attn_scale, s_attn, err, stream,
                                         use_sp_split ? m1_sp_split_scratch : nullptr,
                                         use_sp_split ? sp_split_k : 1));
                    dp_k(use_sp_split ? 2 : 1);
                }
                dp_end(sp_as);
            } else {
            const int sp_as = dp_begin(DP_ATTN_SP);
            if (use_dev_pos) {
                TRY_K(nc_kv_quant_store_dev(sk, sv, cfg.head_dim, kv_block, d_pos_ptr, k_cache[bi], k_scales[bi],
                                            v_cache[bi], v_scales[bi], err, stream));
                TRY_K(nc_sparse_attn_dev(sq, k_cache[bi], k_scales[bi], v_cache[bi], v_scales[bi], selected,
                                         d_pos_ptr, sel_count, cfg.num_q_heads, cfg.head_dim, kv_block, attn_scale,
                                         s_attn, err, stream, m1_sp_split_scratch, sp_split_k));
            } else {
                TRY_K(nc_kv_quant_store(sk, sv, cfg.head_dim, kv_block, POS, k_cache[bi], k_scales[bi], v_cache[bi],
                                        v_scales[bi], err, stream));
                const bool use_sp_split = (m1_sp_split_scratch != nullptr && sel_count >= 128 &&
                                           cfg.num_q_heads == 16 && cfg.head_dim == 256);
                TRY_K(nc_sparse_attn(sq, k_cache[bi], k_scales[bi], v_cache[bi], v_scales[bi], selected, sel_count,
                                     cfg.num_q_heads, cfg.head_dim, kv_block, attn_scale, s_attn, err, stream,
                                     use_sp_split ? m1_sp_split_scratch : nullptr,
                                     use_sp_split ? sp_split_k : 1));
                dp_k(use_sp_split ? 3 : 2);
            }
            dp_end(sp_as);
            }
            const int sp_ao = dp_begin(DP_ATTN_PROJ);
            TRY_K(linear_apply(sp.wo, s_attn, mixer_out, err));
            dp_k(lin_k(sp.wo));
            dp_end(sp_ao);
        }
        // Phase 3A.7: post-mixer wide residual write + FFN input wide-read RMSNorm fused into one 1-CTA
        // kernel (was nc_wide_write + nc_wide_read_rmsnorm): same FP32 contraction order, saves one launch
        // and the S0..S2 read-back. Tensor-dump runs keep the two-kernel sequence so dumps are unchanged.
        bool ffn_read_done = false;
        {
            const int sp_m = dp_begin(DP_MISC);
            if (use_fused_misc && !dumping && bw.ffn != FfnKind::None) {
                TRY_K(nc_wide_write_rmsnorm(S0, S1, S2, mixer_out, H, bw.ret_f[0], bw.ret_f[1], bw.ret_f[2],
                                            bw.write_f[0], bw.write_f[1], bw.write_f[2],
                                            bw.ffn_read_f[0], bw.ffn_read_f[1], bw.ffn_read_f[2], bw.ffn_norm, eps,
                                            h_ffn, err, stream));
                ffn_read_done = true;
            } else {
                TRY_K(nc_wide_write(S0, S1, S2, mixer_out, H, bw.ret_f[0], bw.ret_f[1], bw.ret_f[2], bw.write_f[0],
                                    bw.write_f[1], bw.write_f[2], err, stream));
            }
            dp_k(1);
            dp_end(sp_m);
        }
        if (dumping) {
            dump.add_device(dname(b, "mixer_out"), mixer_out, (size_t) H);
            dump.add_device(dname(b, "streams_post_mixer"), S0, (size_t) 3 * H);
        }

        if (bw.ffn != FfnKind::None) {
            if (!ffn_read_done) {
                const int sp_m = dp_begin(DP_MISC);
                TRY_K(nc_wide_read_rmsnorm(S0, S1, S2, bw.ffn_read_f[0], bw.ffn_read_f[1], bw.ffn_read_f[2],
                                           bw.ffn_norm, H, eps, h_ffn, err, stream));
                dp_k(1);
                dp_end(sp_m);
            }
            if (dumping) dump.add_device(dname(b, "h_ffn"), h_ffn, (size_t) H);
            if (bw.ffn == FfnKind::Dense) {
                const DenseW& d = bw.dense;
                const int sp_d = dp_begin(DP_DENSE);
                TRY_K(linear_apply(d.w1, h_ffn, ffn_mid, err));
                if (d.w2.mxfp8 && (cfg.dense_ffn_dim & 31) == 0) {
                    TRY_K(nc_clamped_relu2_mxfp8_quant(ffn_mid, cfg.dense_ffn_dim, false, quant_qbytes, quant_scales,
                                                       err, stream));
                    TRY_K(nc_linear_mxfp8(quant_qbytes, quant_scales, d.w2.wq, d.w2.ws, d.w2.in, d.w2.out, update,
                                          err, stream));
                    dp_k((d.w1.mxfp8 ? 2 : 1) + 2);
                } else {
                    TRY_K(nc_clamped_relu2(ffn_mid, cfg.dense_ffn_dim, false, act_buf, err, stream));
                    TRY_K(linear_apply(d.w2, act_buf, update, err));
                    dp_k((d.w1.mxfp8 ? 2 : 1) + 1 + (d.w2.mxfp8 ? 2 : 1));
                }
                dp_end(sp_d);
            } else {
                const MoeW& m = bw.moe;
                // NC-3: stack-local buffers (zero heap allocation across 28 MoE layers/tok).
                int32_t ids_stack[64];
                float w_stack[64];
                int ids_int_stack[64];
                std::vector<int32_t> ids_heap;
                std::vector<float> w_heap;
                std::vector<int> ids_int_heap;
                int32_t* ids_i32_ptr = ids_stack;
                float* w_ptr = w_stack;
                int* ids_ptr = ids_int_stack;
                if (moe_hoisted) {
                    w_ptr = w_hoist;
                    ids_ptr = ids_hoist;
                } else {
                    const int sp_r = dp_begin(DP_MOE_ROUTER);
                    TRY_K(nc_linear(h_sc, m.gate, H, cfg.num_experts, router_logits, err, stream));
                    TRY_K(nc_moe_router_topk(router_logits, m.biases_dev, cfg.num_experts, cfg.top_k, cfg.routed_scale,
                                             router_ids_dev, router_weights_dev, err, stream));
                    dp_k(2);
                    if (cfg.top_k > 64) {
                        ids_heap.resize((size_t) cfg.top_k);
                        w_heap.resize((size_t) cfg.top_k);
                        ids_int_heap.resize((size_t) cfg.top_k);
                        ids_i32_ptr = ids_heap.data();
                        w_ptr = w_heap.data();
                        ids_ptr = ids_int_heap.data();
                    }
                    const cudaError_t ce_id = cudaMemcpyAsync(ids_i32_ptr, router_ids_dev,
                                                              (size_t) cfg.top_k * sizeof(int32_t),
                                                              cudaMemcpyDeviceToHost, stream);
                    const cudaError_t ce_w = cudaMemcpyAsync(w_ptr, router_weights_dev,
                                                             (size_t) cfg.top_k * sizeof(float),
                                                             cudaMemcpyDeviceToHost, stream);
                    if (ce_id != cudaSuccess || ce_w != cudaSuccess) {
                        err = "NEMOCHONK: router top-k copy failed";
                        return false;
                    }
                    if (cudaStreamSynchronize(stream) != cudaSuccess) {
                        err = "NEMOCHONK: router sync failed";
                        return false;
                    }
                    dp_s();
                    for (int k = 0; k < cfg.top_k; ++k) ids_ptr[k] = (int) ids_i32_ptr[k];
                    if (dumping) {
                        std::vector<float> ids_f((size_t) cfg.top_k);
                        for (int k = 0; k < cfg.top_k; ++k) ids_f[(size_t) k] = (float) ids_ptr[k];
                        dump.add_host(dname(b, "router_ids"), ids_f.data(), ids_f.size());
                        dump.add_host(dname(b, "router_weights"), w_ptr, (size_t) cfg.top_k);
                    }
                    TRY_K(linear_apply(LinearW{false, H, cfg.expert_latent_dim, m.down, nullptr, nullptr}, h_sc, latent,
                                        err));
                    dp_k(1);
                    dp_end(sp_r);
                    pager.begin_layer();
                    if (!cpu_experts_live && !pager.prefetch(m.ordinal, ids_ptr, cfg.top_k, err, stream)) return false;
                }
                // NC-3: shared expert runs BEFORE polling the hoisted router (overlaps GPU mixer + shared with D2H).
                {
                    const int sp_sh = dp_begin(DP_MOE_SHARED);
                    TRY_K(linear_apply(m.shared_w1, h_ffn, shared_mid, err));
                    if (m.shared_w2.mxfp8 && (cfg.expert_hidden_dim & 31) == 0) {
                        TRY_K(nc_clamped_relu2_mxfp8_quant(shared_mid, cfg.expert_hidden_dim, false, quant_qbytes,
                                                           quant_scales, err, stream));
                        TRY_K(nc_linear_mxfp8(quant_qbytes, quant_scales, m.shared_w2.wq, m.shared_w2.ws,
                                              m.shared_w2.in, m.shared_w2.out, shared_out, err, stream));
                        dp_k((m.shared_w1.mxfp8 ? 2 : 1) + 2);
                    } else {
                        TRY_K(nc_clamped_relu2(shared_mid, cfg.expert_hidden_dim, false, act_buf, err, stream));
                        TRY_K(linear_apply(m.shared_w2, act_buf, shared_out, err));
                        dp_k((m.shared_w1.mxfp8 ? 2 : 1) + 1 + (m.shared_w2.mxfp8 ? 2 : 1));
                    }
                    dp_end(sp_sh);
                }
                if (router_poll_pending) {
                    // Non-WC mapped pinned polling: zero cudaStreamSynchronize!
                    std::chrono::steady_clock::time_point t_rs;
                    if (dp_on) t_rs = std::chrono::steady_clock::now();
                    const volatile uint32_t* seq_p = h_mapped_rseq + b;
                    int spins = 0;
                    bool done = false;
                    while (*seq_p != router_cur_seq) {
#if defined(_MSC_VER)
                        _mm_pause();
#endif
                        ++spins;
                        if ((spins & 0xFFFF) == 0) {
                            const cudaError_t qe = cudaEventQuery(ev_router);
                            if (qe == cudaSuccess) { done = true; break; }
                            if (qe != cudaErrorNotReady) {
                                err = std::string("NEMOCHONK: router event query failed: ") + cudaGetErrorString(qe);
                                return false;
                            }
                            if (spins >= 4000000) {
                                if (cudaEventSynchronize(ev_router) != cudaSuccess) {
                                    err = "NEMOCHONK: router event sync failed";
                                    return false;
                                }
                                dp_s();
                                done = true;
                                break;
                            }
                        }
                    }
                    (void) done;
                    if (dp_on) dp_router_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rs).count();
                    const int32_t* mrids = h_mapped_rids + (size_t) b * kNcMoeM1MaxK;
                    const float* mrwts = h_mapped_rwts + (size_t) b * kNcMoeM1MaxK;
                    for (int k = 0; k < cfg.top_k; ++k) {
                        ids_hoist[k] = (int) mrids[k];
                        w_hoist[k] = mrwts[k];
                    }
                    const int sp_p = dp_begin(DP_MOE_PAGER_H2D);
                    std::chrono::steady_clock::time_point t_pg;
                    if (dp_on) t_pg = std::chrono::steady_clock::now();
                    pager.begin_layer();
                    if (!cpu_experts_live && !pager.prefetch(m.ordinal, ids_hoist, cfg.top_k, err, stream)) return false;
                    if (dp_on) dp_pager_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                    dp_end(sp_p);
                    router_poll_pending = false;
                }
                auto run_lookahead = [&](bool) -> bool {
                    // Phase 3B.5b: account this layer's actual routing and submit the GPU-predicted, confidence-gated
                    // cold-only prefetch for the next MoE ordinal.  The lookahead kernel was launched before this
                    // layer's router, so the router's mapped-sequence publish already guarantees its outputs.
                    return lookahead_step(m.ordinal, ids_ptr, cfg.top_k, err);
                };
                const bool can_grouped_m1 = (bank_is_col4 && !dumping && cfg.top_k <= kNcMoeM1MaxK &&
                                             m1_expert_act != nullptr && m1_expert_out != nullptr &&
                                             m1_done_cnt != nullptr && pager.vram_slots() >= cfg.top_k);
                if (all_vram_preloaded && bank_is_col4 && !dumping && cfg.top_k <= kNcMoeM1MaxK &&
                    m1_expert_act != nullptr && m1_expert_out != nullptr && m1_done_cnt != nullptr) {
                    const int sp_ex = dp_begin(DP_MOE_EXPERT_GPU);
                    TRY_K(nc_moe_grouped_m1_indexed(
                        pager.vram_base_ptr(), (int64_t) expert_layout.record_bytes,
                        m.ordinal, cfg.num_experts,
                        router_ids_dev, router_weights_dev, cfg.top_k,
                        cfg.expert_latent_dim, cfg.expert_hidden_dim,
                        cs_w1_layout.low_codes_off, cs_w1_layout.scales_off, cs_w1_layout.chunks,
                        cs_w1_layout.groups, cs_w1_layout.strips,
                        (int64_t) cs_w1_bytes, cs_w2_layout.low_codes_off, cs_w2_layout.scales_off,
                        cs_w2_layout.chunks, cs_w2_layout.groups, cs_w2_layout.strips,
                        latent, m1_expert_act, m1_expert_out, m1_done_cnt, routed_sum, err, stream));
                    dp_k(2);
                    dp_end(sp_ex);
                } else if (all_vram_preloaded && !bank_is_col4 && !dumping && cfg.top_k <= kNcMoeM1MaxK) {
                    // Phase 3A.7: raw-bank all-VRAM indexed MoE (local synth full-graph; raw all-VRAM is gated
                    // in open()). Same arithmetic as the host-id scalar raw path below, in the same per-expert
                    // order: zero routed_sum; for k: w1 [1.0f] -> clamped_relu2(bf16) -> w2 [w_k] -> +expert_out.
                    // Expert records are resolved from device router_ids_dev/weights_dev, so the loop is
                    // graph-capture safe (fixed top_k iterations, no host id read, no pager).
                    const int sp_z = dp_begin(DP_MOE_EXPERT_GPU);
                    TRY_K(nc_zero(routed_sum, cfg.expert_latent_dim, err, stream));
                    dp_k(1);
                    dp_end(sp_z);
                    const int64_t rec_b = (int64_t) expert_layout.record_bytes;
                    const uint8_t* blk_base = pager.vram_base_ptr() +
                                              (int64_t) m.ordinal * (int64_t) cfg.num_experts * rec_b;
                    const int64_t w1s_off = (int64_t) expert_layout.w1_codes_bytes;
                    const int64_t w2c_off = w1s_off + (int64_t) expert_layout.w1_scales_bytes;
                    const int64_t w2s_off = w2c_off + (int64_t) expert_layout.w2_codes_bytes;
                    for (int k = 0; k < cfg.top_k; ++k) {
                        const int sp_ex = dp_begin(DP_MOE_EXPERT_GPU);
                        TRY_K(nc_mxfp4_linear_raw_idx(latent, blk_base, rec_b, 0, w1s_off, router_ids_dev,
                                                      router_weights_dev, k, cfg.expert_latent_dim,
                                                      cfg.expert_hidden_dim, 1.0f, false, expert_mid, err, stream));
                        TRY_K(nc_clamped_relu2(expert_mid, cfg.expert_hidden_dim, true, expert_act, err, stream));
                        TRY_K(nc_mxfp4_linear_raw_idx(expert_act, blk_base, rec_b, w2c_off, w2s_off, router_ids_dev,
                                                      router_weights_dev, k, cfg.expert_hidden_dim,
                                                      cfg.expert_latent_dim, 0.0f, true, expert_out, err, stream));
                        TRY_K(nc_scale_add(routed_sum, expert_out, 1.0f, cfg.expert_latent_dim, err, stream));
                        dp_k(4);
                        dp_end(sp_ex);
                    }
                } else if (cpu_experts_live && !dumping && bw.ffn == FfnKind::Moe) {
                    // NC-4 Case 2 (P1b + P5 + P6.2): hot VRAM experts stay on the GPU (zero H2D, zero SSD); every
                    // non-VRAM expert runs directly on the P-core vpdpwssd pool against its RAM record.  No weight is
                    // copied over PCIe for the non-VRAM experts; their 3 KB weighted partial sum is published to
                    // NON-WC mapped pinned memory (Mode A1) and read by the GPU join kernel right before moe_tail.
                    const bool p9 = cpu_prof;
                    P9Clock::time_point p9_t0;
                    NcCpuPoolProf p9_pool0{};
                    uint64_t p9_nvme0 = 0;
                    double p9_wait_h_us = 0.0, p9_fetch_us = 0.0, p9_promo_us = 0.0, p9_la_us = 0.0;
                    double p9_join_us = 0.0;
                    if (p9) {
                        p9_t0 = P9Clock::now();
                        p9_pool0 = cpu_pool->prof();
                        p9_nvme0 = pager.io_wait_ns();
                    }
                    const int sp_hot = dp_begin(DP_MOE_EXPERT_GPU);
                    NcMoeM1Batch batch;
                    batch.top_k = 0;
                    batch.latent_dim = cfg.expert_latent_dim;
                    batch.hidden_dim = cfg.expert_hidden_dim;
                    batch.w1_low_off = cs_w1_layout.low_codes_off;
                    batch.w1_sc_off = cs_w1_layout.scales_off;
                    batch.w1_chunks = cs_w1_layout.chunks;
                    batch.w1_groups = cs_w1_layout.groups;
                    batch.w1_strips = cs_w1_layout.strips;
                    batch.w2_base_off = (int64_t) cs_w1_bytes;
                    batch.w2_low_off = cs_w2_layout.low_codes_off;
                    batch.w2_sc_off = cs_w2_layout.scales_off;
                    batch.w2_chunks = cs_w2_layout.chunks;
                    batch.w2_groups = cs_w2_layout.groups;
                    batch.w2_strips = cs_w2_layout.strips;
                    int cpu_ids[64];
                    float cpu_wts[64];
                    int n_cpu = 0;
                    for (int k = 0; k < cfg.top_k; ++k) {
                        const uint8_t* rec = nullptr;
                        if (pager.fetch_vram_hit(m.ordinal, ids_ptr[k], &rec, err)) {
                            batch.rec[batch.top_k] = rec;
                            batch.wt[batch.top_k] = w_ptr[k];
                            ++batch.top_k;
                        } else {
                            cpu_ids[n_cpu] = ids_ptr[k];
                            cpu_wts[n_cpu] = w_ptr[k];
                            ++n_cpu;
                        }
                    }
                    // Reporting only: decode-side routing histogram, so the prefill seed's actual hit rate and the
                    // oracle coverage of the same VRAM slot budget can be reported at exit.
                    if (prefill_seed_enabled &&
                        (int) decode_expert_counts.size() == cfg.n_moe_blocks * cfg.num_experts) {
                        for (int k = 0; k < cfg.top_k; ++k) {
                            ++decode_expert_counts[(size_t) m.ordinal * (size_t) cfg.num_experts + (size_t) ids_ptr[k]];
                        }
                        decode_requests += (uint64_t) cfg.top_k;
                    }
                    const bool had_hot = batch.top_k > 0;
                    if (const char* ncdbg = std::getenv("SLENDER_NC_NC4_DEBUG"); ncdbg != nullptr && ncdbg[0] == '1') {
                        std::fprintf(stderr, "[NC4] tok_pos=%d blk=%d ord=%d hot=%d cpu=%d pager_vram_hits=%llu ram_hits=%llu nvme=%llu\n",
                                     POS, b, m.ordinal, batch.top_k, n_cpu, (unsigned long long) pager.vram_hits(),
                                     (unsigned long long) pager.ram_hits(), (unsigned long long) pager.nvme_reads());
                    }
                    if (had_hot) {
                        TRY_K(nc_moe_grouped_m1(batch, latent, m1_expert_act, m1_expert_out, m1_done_cnt,
                                                routed_sum, err, stream));
                        dp_k(2);
                    }
                    dp_end(sp_hot);
                    if (!use_wave_split) {
                    // ---- legacy single-wave order (SLENDER_NC_CPU_WAVE_SPLIT=0) ----
                    // Exact cold misses for this layer (this also drains the previous layer's lookahead reads) run on
                    // the host while the GPU hot subset / mixer / shared expert execute.
                    if (n_cpu > 0) {
                        const int sp_pf = dp_begin(DP_MOE_PAGER_H2D);
                        std::chrono::steady_clock::time_point t_pg;
                        if (dp_on) t_pg = std::chrono::steady_clock::now();
                        // Host-only RAM records have no in-flight GPU H2D consumer on the CPU-expert path: pass a null
                        // stream so a RAM-slot reuse never calls cudaStreamSynchronize and stalls queued GPU work.
                        if (!pager.prefetch(m.ordinal, cpu_ids, n_cpu, err, nullptr)) return false;
                        if (dp_on) dp_pager_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                        dp_end(sp_pf);
                    } else {
                        if (!pager.wait_prefetch_async(err)) return false;
                    }
                    // Host pointers to this layer's CPU records (all RAM-resident after the exact prefetch).
                    const P9Clock::time_point p9_fetch0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                    NcCpuExpertJob jobs[64];
                    for (int k = 0; k < n_cpu; ++k) {
                        const uint8_t* hrec = nullptr;
                        if (!pager.fetch_host(m.ordinal, cpu_ids[k], &hrec, err, nullptr)) return false;
                        jobs[k].rec = hrec;
                        jobs[k].route_weight = cpu_wts[k];
                    }
                    if (p9) p9_fetch_us = p9_us_since(p9_fetch0);
                    // 3B.5b Task 2: rate-limited async VRAM promotion of hot RAM-resident experts.  Enqueued on the
                    // dedicated copy stream; it overlaps the CPU-expert layer and never blocks or syncs.  The
                    // expert becomes VRAM-visible on a later token once its copy event is observed complete.
                    // 3B.5c: only in early/mid MoE layers (never the last 4, where the H2D would overlap lm_head).
                    if (vram_promote_enabled && nc_vram_promote_layer_allowed(m.ordinal, cfg.n_moe_blocks)) {
                        const P9Clock::time_point p9_pr0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                        int promoted = 0;
                        if (!pager.note_decode_layer(m.ordinal, ids_ptr, cfg.top_k, vram_promote_min_hits,
                                                     &vram_promote_budget, &promoted, err))
                            return false;
                        la_stat_promoted += (uint64_t) promoted;
                        la_stat_promoted_bytes += (uint64_t) promoted * (uint64_t) expert_layout.record_bytes;
                        if (p9) p9_promo_us = p9_us_since(p9_pr0);
                    }
                    // Wait for the router's latent D2H (stream-ordered right after the router; usually already done).
                    if (latent_copy_pending) {
                        const P9Clock::time_point p9_w0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                        if (cudaEventSynchronize(ev_latent) != cudaSuccess) {
                            err = "NEMOCHONK: CPU-expert latent sync failed";
                            return false;
                        }
                        if (p9) p9_wait_h_us = p9_us_since(p9_w0);
                    }
                    // d=+1 cold-only lookahead for the next MoE ordinal: after this layer's exact reads, before the
                    // CPU layer, so its NVMe reads overlap the CPU layer + moe_tail + next router/mixer.
                    {
                        const P9Clock::time_point p9_l0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                        if (!run_lookahead(false)) return false;
                        if (p9) p9_la_us = p9_us_since(p9_l0);
                    }
                    const int sp_cpu = dp_begin(DP_CPU_EXPERT_WAIT);
                    std::chrono::steady_clock::time_point t_cpu;
                    if (dp_on) t_cpu = std::chrono::steady_clock::now();
                    const P9Clock::time_point p9_old0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                    if (n_cpu > 0) {
                        cpu_pool->run_layer_col4_vpdpwssd(jobs, n_cpu, cs_w1_layout, cs_w2_layout, h_latent_pinned,
                                                          /*bf16_clamp=*/true, h_cpu_partial);
                    }
                    const P9Clock::time_point p9_j0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                    std::atomic_thread_fence(std::memory_order_seq_cst);  // flush host stores before the join launch
                    // Mode A1 join: the GPU reads the non-WC mapped pinned partial sum directly (3 KB; no weight H2D).
                    if (n_cpu > 0) {
                        TRY_K(nc_cpu_partial_join(d_cpu_partial, routed_sum, cfg.expert_latent_dim, had_hot, err,
                                                  stream));
                        dp_k(1);
                    } else if (!had_hot) {
                        TRY_K(nc_zero(routed_sum, cfg.expert_latent_dim, err, stream));
                        dp_k(1);
                    }
                    const P9Clock::time_point p9_end = p9 ? P9Clock::now() : P9Clock::time_point{};
                    if (p9) p9_join_us = p9_us_since(p9_j0);
                    if (dp_on) dp_cpu_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu).count();
                    dp_end(sp_cpu);
                    if (p9) {
                        P9Layer L;
                        const NcCpuPoolProf p1 = cpu_pool->prof();
                        L.phase_us = std::chrono::duration<double, std::micro>(p9_end - p9_t0).count();
                        L.old_wall_us = std::chrono::duration<double, std::micro>(p9_end - p9_old0).count();
                        L.wait_h_us = p9_wait_h_us;
                        L.wake_us = (double) (p1.wake_ns - p9_pool0.wake_ns) / 1000.0;
                        L.pure_us = (double) (p1.pure_ns - p9_pool0.pure_ns) / 1000.0;
                        L.nvme_us = (double) (pager.io_wait_ns() - p9_nvme0) / 1000.0;
                        L.misc_us = L.phase_us - L.wait_h_us - L.wake_us - L.pure_us - L.nvme_us;
                        L.pin_us = (double) (p1.pin_ns - p9_pool0.pin_ns) / 1000.0;
                        L.quant_us = (double) (p1.quant_ns - p9_pool0.quant_ns) / 1000.0;
                        L.barrier_us = (double) (p1.barrier_ns - p9_pool0.barrier_ns) / 1000.0;
                        L.sum_us = (double) (p1.sum_ns - p9_pool0.sum_ns) / 1000.0;
                        L.join_us = (double) (p1.join_ns - p9_pool0.join_ns) / 1000.0 + p9_join_us;
                        L.fetch_us = p9_fetch_us;
                        L.promo_us = p9_promo_us;
                        L.la_us = p9_la_us;
                        L.n_cpu = n_cpu;
                        L.n_ready = n_cpu;
                        L.n_cold = 0;
                        L.waves = n_cpu > 0 ? 1 : 0;
                        p9_add_layer(L, m.ordinal);
                    }
                    } else {
                    // ---- wave-split order (default): RAM-ready CPU experts run while this layer's exact cold reads
                    //      are in flight; cold experts run after the reads complete.  Same hot split / had_hot / join,
                    //      same CPU job k order, per-job arithmetic and ascending-j sum.
                    int ready_idx[64], cold_idx[64], cold_ids[64];
                    int n_ready = 0, n_cold = 0;
                    for (int c = 0; c < n_cpu; ++c) {
                        if (pager.is_ram_resident(m.ordinal, cpu_ids[c])) {
                            ready_idx[n_ready++] = c;
                        } else {
                            cold_ids[n_cold] = cpu_ids[c];
                            cold_idx[n_cold] = c;
                            ++n_cold;
                        }
                    }
                    NcCpuExpertJob jobs[64];
                    // (1) Ready records: fetch_host drains any prior-layer lookahead batch on its first call (counted
                    //     as NVMe wait) and pins each RAM-hit record at the current layer epoch.
                    const int sp_pf = dp_begin(DP_MOE_PAGER_H2D);
                    std::chrono::steady_clock::time_point t_pg;
                    if (dp_on) t_pg = std::chrono::steady_clock::now();
                    if (n_ready > 0) {
                        const P9Clock::time_point p9_f0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                        for (int g = 0; g < n_ready; ++g) {
                            const int c = ready_idx[g];
                            const uint8_t* hrec = nullptr;
                            if (!pager.fetch_host(m.ordinal, cpu_ids[c], &hrec, err, nullptr)) return false;
                            jobs[c].rec = hrec;
                            jobs[c].route_weight = cpu_wts[c];
                        }
                        if (p9) p9_fetch_us += p9_us_since(p9_f0);
                    } else {
                        if (!pager.wait_prefetch_async(err)) return false;
                    }
                    // (2) Submit this layer's exact cold reads non-blocking; they run while the ready wave computes.
                    if (n_cold > 0) {
                        if (!pager.submit_cold_async(m.ordinal, cold_ids, n_cold, err)) return false;
                    }
                    if (dp_on) dp_pager_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                    dp_end(sp_pf);
                    // (3) Promotion early when nothing is cold; otherwise after the cold records are fetched.
                    //     3B.5c: gated to early/mid MoE layers only (never the last 4, which overlap lm_head).
                    if (vram_promote_enabled && n_cold == 0 &&
                        nc_vram_promote_layer_allowed(m.ordinal, cfg.n_moe_blocks)) {
                        const P9Clock::time_point p9_pr0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                        int promoted = 0;
                        if (!pager.note_decode_layer(m.ordinal, ids_ptr, cfg.top_k, vram_promote_min_hits,
                                                     &vram_promote_budget, &promoted, err))
                            return false;
                        la_stat_promoted += (uint64_t) promoted;
                        la_stat_promoted_bytes += (uint64_t) promoted * (uint64_t) expert_layout.record_bytes;
                        if (p9) p9_promo_us = p9_us_since(p9_pr0);
                    }
                    // (4) Latent D2H sync only when the CPU pool has work.
                    if (n_cpu > 0 && latent_copy_pending) {
                        const P9Clock::time_point p9_w0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                        if (cudaEventSynchronize(ev_latent) != cudaSuccess) {
                            err = "NEMOCHONK: CPU-expert latent sync failed";
                            return false;
                        }
                        if (p9) p9_wait_h_us = p9_us_since(p9_w0);
                    }
                    // (5) Next-layer lookahead early when no cold batch occupies the async slot; otherwise after the
                    //     cold batch drains, just before the cold wave.
                    if (lookahead_live && n_cold == 0) {
                        const P9Clock::time_point p9_l0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                        if (!run_lookahead(false)) return false;
                        if (p9) p9_la_us = p9_us_since(p9_l0);
                    }
                    const int sp_cpu = dp_begin(DP_CPU_EXPERT_WAIT);
                    std::chrono::steady_clock::time_point t_cpu;
                    if (dp_on) t_cpu = std::chrono::steady_clock::now();
                    const P9Clock::time_point p9_old0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                    int waves = 0;
                    if (n_ready > 0) {
                        cpu_pool->run_jobs_col4_vpdpwssd(jobs, n_cpu, ready_idx, n_ready, cs_w1_layout, cs_w2_layout,
                                                         h_latent_pinned, /*bf16_clamp=*/true,
                                                         /*quantize_latent=*/true);
                        ++waves;
                    }
                    if (n_cold > 0) {
                        if (dp_on) t_pg = std::chrono::steady_clock::now();
                        if (!pager.wait_prefetch_async(err)) return false;
                        if (dp_on) dp_pager_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                        const P9Clock::time_point p9_fc0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                        for (int g = 0; g < n_cold; ++g) {
                            const int c = cold_idx[g];
                            const uint8_t* hrec = nullptr;
                            if (!pager.fetch_host(m.ordinal, cpu_ids[c], &hrec, err, nullptr)) return false;
                            jobs[c].rec = hrec;
                            jobs[c].route_weight = cpu_wts[c];
                        }
                        if (p9) p9_fetch_us += p9_us_since(p9_fc0);
                        if (vram_promote_enabled && nc_vram_promote_layer_allowed(m.ordinal, cfg.n_moe_blocks)) {
                            const P9Clock::time_point p9_pr0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                            int promoted = 0;
                            if (!pager.note_decode_layer(m.ordinal, ids_ptr, cfg.top_k, vram_promote_min_hits,
                                                         &vram_promote_budget, &promoted, err))
                                return false;
                            la_stat_promoted += (uint64_t) promoted;
                            la_stat_promoted_bytes += (uint64_t) promoted * (uint64_t) expert_layout.record_bytes;
                            if (p9) p9_promo_us = p9_us_since(p9_pr0);
                        }
                        if (lookahead_live) {
                            const P9Clock::time_point p9_l0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                            if (!run_lookahead(false)) return false;
                            if (p9) p9_la_us = p9_us_since(p9_l0);
                        }
                        cpu_pool->run_jobs_col4_vpdpwssd(jobs, n_cpu, cold_idx, n_cold, cs_w1_layout, cs_w2_layout,
                                                         h_latent_pinned, /*bf16_clamp=*/true,
                                                         /*quantize_latent=*/(n_ready == 0));
                        ++waves;
                    }
                    if (n_cpu > 0) cpu_pool->sum_jobs_col4(n_cpu, cfg.expert_latent_dim, h_cpu_partial);
                    const P9Clock::time_point p9_j0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                    std::atomic_thread_fence(std::memory_order_seq_cst);  // flush host stores before the join launch
                    // Mode A1 join: the GPU reads the non-WC mapped pinned partial sum directly (3 KB; no weight H2D).
                    if (n_cpu > 0) {
                        TRY_K(nc_cpu_partial_join(d_cpu_partial, routed_sum, cfg.expert_latent_dim, had_hot, err,
                                                  stream));
                        dp_k(1);
                    } else if (!had_hot) {
                        TRY_K(nc_zero(routed_sum, cfg.expert_latent_dim, err, stream));
                        dp_k(1);
                    }
                    const P9Clock::time_point p9_end = p9 ? P9Clock::now() : P9Clock::time_point{};
                    if (p9) p9_join_us = p9_us_since(p9_j0);
                    if (dp_on) dp_cpu_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu).count();
                    dp_end(sp_cpu);
                    if (p9) {
                        P9Layer L;
                        const NcCpuPoolProf p1 = cpu_pool->prof();
                        L.phase_us = std::chrono::duration<double, std::micro>(p9_end - p9_t0).count();
                        L.old_wall_us = std::chrono::duration<double, std::micro>(p9_end - p9_old0).count();
                        L.wait_h_us = p9_wait_h_us;
                        L.wake_us = (double) (p1.wake_ns - p9_pool0.wake_ns) / 1000.0;
                        L.pure_us = (double) (p1.pure_ns - p9_pool0.pure_ns) / 1000.0;
                        L.nvme_us = (double) (pager.io_wait_ns() - p9_nvme0) / 1000.0;
                        L.misc_us = L.phase_us - L.wait_h_us - L.wake_us - L.pure_us - L.nvme_us;
                        L.pin_us = (double) (p1.pin_ns - p9_pool0.pin_ns) / 1000.0;
                        L.quant_us = (double) (p1.quant_ns - p9_pool0.quant_ns) / 1000.0;
                        L.barrier_us = (double) (p1.barrier_ns - p9_pool0.barrier_ns) / 1000.0;
                        L.sum_us = (double) (p1.sum_ns - p9_pool0.sum_ns) / 1000.0;
                        L.join_us = (double) (p1.join_ns - p9_pool0.join_ns) / 1000.0 + p9_join_us;
                        L.fetch_us = p9_fetch_us;
                        L.promo_us = p9_promo_us;
                        L.la_us = p9_la_us;
                        L.n_cpu = n_cpu;
                        L.n_ready = n_ready;
                        L.n_cold = n_cold;
                        L.waves = waves;
                        p9_add_layer(L, m.ordinal);
                    }
                    }
                } else if (can_grouped_m1) {
                    NcMoeM1Batch batch;
                    batch.top_k = cfg.top_k;
                    batch.latent_dim = cfg.expert_latent_dim;
                    batch.hidden_dim = cfg.expert_hidden_dim;
                    batch.w1_low_off = cs_w1_layout.low_codes_off;
                    batch.w1_sc_off = cs_w1_layout.scales_off;
                    batch.w1_chunks = cs_w1_layout.chunks;
                    batch.w1_groups = cs_w1_layout.groups;
                    batch.w1_strips = cs_w1_layout.strips;
                    batch.w2_base_off = (int64_t) cs_w1_bytes;
                    batch.w2_low_off = cs_w2_layout.low_codes_off;
                    batch.w2_sc_off = cs_w2_layout.scales_off;
                    batch.w2_chunks = cs_w2_layout.chunks;
                    batch.w2_groups = cs_w2_layout.groups;
                    batch.w2_strips = cs_w2_layout.strips;
                    const int sp_pf = dp_begin(DP_MOE_PAGER_H2D);
                    std::chrono::steady_clock::time_point t_pg;
                    if (dp_on) t_pg = std::chrono::steady_clock::now();
                    for (int k = 0; k < cfg.top_k; ++k) {
                        const uint8_t* rec = nullptr;
                        if (!pager.fetch(m.ordinal, ids_ptr[k], &rec, err, stream)) return false;
                        batch.rec[k] = rec;
                        batch.wt[k] = w_ptr[k];
                    }
                    if (dp_on) dp_pager_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                    dp_end(sp_pf);
                    const int sp_ex = dp_begin(DP_MOE_EXPERT_GPU);
                    TRY_K(nc_moe_grouped_m1(batch, latent, m1_expert_act, m1_expert_out, m1_done_cnt,
                                            routed_sum, err, stream));
                    dp_k(2);
                    dp_end(sp_ex);
                } else {
                    {
                        const int sp_z = dp_begin(DP_MOE_EXPERT_GPU);
                        TRY_K(nc_zero(routed_sum, cfg.expert_latent_dim, err, stream));
                        dp_k(1);
                        dp_end(sp_z);
                    }
                    for (int k = 0; k < cfg.top_k; ++k) {
                        const uint8_t* rec = nullptr;
                        const int sp_pf = dp_begin(DP_MOE_PAGER_H2D);
                        std::chrono::steady_clock::time_point t_pg;
                        if (dp_on) t_pg = std::chrono::steady_clock::now();
                        if (!pager.fetch(m.ordinal, ids_ptr[k], &rec, err, stream)) return false;
                        if (dp_on) dp_pager_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                        dp_end(sp_pf);
                        const int sp_ex = dp_begin(DP_MOE_EXPERT_GPU);
                        const uint8_t* w1c = rec;
                        const uint8_t* w1s = rec + expert_layout.w1_codes_bytes;
                        const uint8_t* w2c = rec + expert_layout.w1_codes_bytes + expert_layout.w1_scales_bytes;
                        const uint8_t* w2s = w2c + expert_layout.w2_codes_bytes;
                        if (bank_is_col4) {
                            const uint8_t* cs_w1 = rec;
                            const uint8_t* cs_w2 = rec + cs_w1_bytes;
                            TRY_K(nc_mxfp4_linear_codestrips(cs_w1_desc, cs_w1_layout, cs_w1, latent, cfg.expert_hidden_dim,
                                                             1.0f, expert_mid, err, stream));
                            TRY_K(nc_clamped_relu2(expert_mid, cfg.expert_hidden_dim, true, expert_act, err, stream));
                            TRY_K(nc_mxfp4_linear_codestrips(cs_w2_desc, cs_w2_layout, cs_w2, expert_act,
                                                             cfg.expert_latent_dim, w_ptr[k], expert_out, err, stream));
                            dp_k(w_ptr[k] != 1.0f ? 4 : 3);
                        } else if (use_codestrips_mxfp4) {
                            const uint8_t* hrec = pager.last_host_record();
                            if (hrec == nullptr) {
                                err = "NEMOCHONK: CodeStrips path missing host expert record";
                                return false;
                            }
                            const uint8_t* hw1c = hrec;
                            const uint8_t* hw1s = hrec + expert_layout.w1_codes_bytes;
                            const uint8_t* hw2c = hrec + expert_layout.w1_codes_bytes + expert_layout.w1_scales_bytes;
                            const uint8_t* hw2s = hw2c + expert_layout.w2_codes_bytes;
                            slender::kernels::IntGroups d1, d2;
                            slender::kernels::StripLayout l1, l2;
                            TRY_K(nc_mxfp4_pack_codestrips(hw1c, hw1s, cfg.expert_hidden_dim, cfg.expert_latent_dim, d1,
                                                           l1, cs_w1_host, err));
                            TRY_K(nc_mxfp4_pack_codestrips(hw2c, hw2s, cfg.expert_latent_dim, cfg.expert_hidden_dim, d2,
                                                           l2, cs_w2_host, err));
                            if (cudaMemcpyAsync(cs_w1_dev, cs_w1_host.data(), cs_w1_host.size(), cudaMemcpyHostToDevice,
                                                stream) != cudaSuccess ||
                                cudaMemcpyAsync(cs_w2_dev, cs_w2_host.data(), cs_w2_host.size(), cudaMemcpyHostToDevice,
                                                stream) != cudaSuccess) {
                                err = "NEMOCHONK: CodeStrips expert upload failed";
                                return false;
                            }
                            TRY_K(nc_mxfp4_linear_codestrips(d1, l1, cs_w1_dev, latent, cfg.expert_hidden_dim, 1.0f,
                                                             expert_mid, err, stream));
                            TRY_K(nc_clamped_relu2(expert_mid, cfg.expert_hidden_dim, true, expert_act, err, stream));
                            TRY_K(nc_mxfp4_linear_codestrips(d2, l2, cs_w2_dev, expert_act, cfg.expert_latent_dim,
                                                             w_ptr[k], expert_out, err, stream));
                            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                                err = "NEMOCHONK: CodeStrips expert sync failed";
                                return false;
                            }
                        } else {
                            TRY_K(nc_mxfp4_linear(latent, w1c, w1s, cfg.expert_latent_dim, cfg.expert_hidden_dim, 1.0f,
                                                  expert_mid, err, stream));
                            TRY_K(nc_clamped_relu2(expert_mid, cfg.expert_hidden_dim, true, expert_act, err, stream));
                            TRY_K(nc_mxfp4_linear(expert_act, w2c, w2s, cfg.expert_hidden_dim, cfg.expert_latent_dim,
                                                  w_ptr[k], expert_out, err, stream));
                        }
                        TRY_K(nc_scale_add(routed_sum, expert_out, 1.0f, cfg.expert_latent_dim, err, stream));
                        dp_k(1);
                        dp_end(sp_ex);
                    }
                }
                // 3B.5b: lookahead rides the CPU-expert path only (submitted inside its branch before the CPU layer).
                auto run_moe_tail = [&]() -> bool {
                    TRY_K(nc_rmsnorm(routed_sum, m.routed_norm, cfg.expert_latent_dim, eps, routed_normed, err, stream));
                    TRY_K(linear_apply(LinearW{false, cfg.expert_latent_dim, H, m.up, nullptr, nullptr}, routed_normed,
                                        routed_out, err));
                    // Phase 3A.7: fused copy + scale_add (was nc_copy + nc_scale_add): update =
                    // fma(1.0f, shared_out, routed_out), the exact FFMA k_scale_add emits on the copy.
                    if (use_fused_misc) {
                        TRY_K(nc_copy_scale_add(update, routed_out, shared_out, 1.0f, H, err, stream));
                    } else {
                        TRY_K(nc_copy(routed_out, H, update, err, stream));
                        TRY_K(nc_scale_add(update, shared_out, 1.0f, H, err, stream));
                    }
                    return true;
                };
                const int sp_mt = dp_begin(DP_MOE_TAIL);
                if (use_cuda_graphs && !dumping && !use_dev_pos && bi < ffn_graphs.size()) {
                    if (ffn_graphs[bi] == nullptr) {
                        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            const bool ok = run_moe_tail();
                            cudaGraph_t graph = nullptr;
                            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && ok && graph != nullptr) {
                                cudaGraphInstantiate(&ffn_graphs[bi], graph, nullptr, nullptr, 0);
                                cudaGraphDestroy(graph);
                            } else {
                                if (graph != nullptr) cudaGraphDestroy(graph);
                                if (!ok) return false;
                            }
                        } else {
                            if (!run_moe_tail()) return false;
                        }
                    }
                    if (ffn_graphs[bi] != nullptr) {
                        if (cudaGraphLaunch(ffn_graphs[bi], stream) != cudaSuccess) {
                            err = "NEMOCHONK: MoE tail cudaGraphLaunch failed";
                            return false;
                        }
                        dp_g(use_fused_misc ? 3 : 4);
                    }
                } else {
                    if (!run_moe_tail()) return false;
                    dp_k(use_fused_misc ? 3 : 4);
                }
                dp_end(sp_mt);
            }
            if (dumping) dump.add_device(dname(b, "ffn_out"), update, (size_t) H);
            // Phase 3A.7: when the next block is not MoE it has no shortcut-read between this write and
            // its mixer input, so the post-FFN wide write and the next block's mixer-input wide-read
            // RMSNorm are fused into one 1-CTA kernel (h_mix is then ready at the top of the next block).
            const bool fuse_next_mix = use_fused_misc && !dumping && (bi + 1) < blocks.size() &&
                                       blocks[bi + 1].ffn != FfnKind::Moe;
            {
                const int sp_m = dp_begin(DP_MISC);
                if (fuse_next_mix) {
                    const BlockW& nb = blocks[bi + 1];
                    TRY_K(nc_wide_write_rmsnorm(S0, S1, S2, update, H, bw.ffn_ret_f[0], bw.ffn_ret_f[1],
                                                bw.ffn_ret_f[2], bw.ffn_write_f[0], bw.ffn_write_f[1],
                                                bw.ffn_write_f[2], nb.read_f[0], nb.read_f[1], nb.read_f[2],
                                                nb.attn_norm, eps, h_mix, err, stream));
                    h_mix_precomputed = true;
                } else {
                    TRY_K(nc_wide_write(S0, S1, S2, update, H, bw.ffn_ret_f[0], bw.ffn_ret_f[1], bw.ffn_ret_f[2],
                                        bw.ffn_write_f[0], bw.ffn_write_f[1], bw.ffn_write_f[2], err, stream));
                }
                dp_k(1);
                dp_end(sp_m);
            }
            if (dumping) dump.add_device(dname(b, "streams_post_ffn"), S0, (size_t) 3 * H);
        }
    }
    {
        const int sp_lh = dp_begin(DP_LMHEAD);
        TRY_K(nc_wide_read(S0, S1, S2, H, readout_f[0], readout_f[1], readout_f[2], read_tmp, err, stream));
        TRY_K(nc_rmsnorm(read_tmp, final_norm, H, eps, h0, err, stream));
        if (dumping) dump.add_device(dname(-1, "final_norm"), h0, (size_t) H);
        TRY_K(nc_linear(h0, output_w, H, cfg.vocab_size, logits_dev, err, stream));
        if (use_dev_pos) {
            TRY_K(nc_argmax_f32(logits_dev, cfg.vocab_size, d_argmax, err, stream));
            return true;
        }
        dp_k(3);
        const cudaError_t ce = cudaMemcpyAsync(logits_host.data(), logits_dev,
                                               (size_t) cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost,
                                               stream);
        if (ce != cudaSuccess) {
            err = std::string("NEMOCHONK: logits copy failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "NEMOCHONK: logits sync failed";
            return false;
        }
        dp_s();
        dp_end(sp_lh);
    }
    int32_t arg = 0;
    float best = logits_host[0];
    for (int i = 1; i < cfg.vocab_size; ++i) {
        if (logits_host[(size_t) i] > best) {
            best = logits_host[(size_t) i];
            arg = i;
        }
    }
    prev_argmax = arg;
    if (dumping) dump.add_host(dname(-1, "logits"), logits_host.data(), logits_host.size());
    TRY_K(cuda_ok("forward", err));
    if (dump.fail_if(err)) return false;
    if (dp_on) {
        cudaEventRecord(dp_tok_ev1, stream);
        cudaEventSynchronize(dp_tok_ev1);
        float tok_ms = 0.0f;
        cudaEventElapsedTime(&tok_ms, dp_tok_ev0, dp_tok_ev1);
        dp_span_ms += (double) tok_ms;
        for (size_t si = 0; si < dp_span_cursor; ++si) {
            float sms = 0.0f;
            if (cudaEventElapsedTime(&sms, dp_spans[si].ev0, dp_spans[si].ev1) == cudaSuccess) {
                dp_ms[dp_spans[si].bucket] += (double) sms;
            }
        }
        dp_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dp_t0).count();
        ++dp_tokens;
    }
    ++position_val;
    return true;
#undef TRY_K
}

// ================================================================================================================
// Phase 3B.5b Task 3: local multi-segment CUDA graphs for the streamed (!all_vram_resident) decode path.
//
// Static per-layer GPU segments are captured and replayed as graphs; host-interacting operations (mapped router
// poll, pager dispatch, variable-count hot nc_moe_grouped_m1, Mode A1 nc_cpu_partial_join, lookahead prefetch
// submit) stay outside capture.  Segment layout per token:
//   - MoE block b:   front[b] = [tail+post-FFN write of b-1 if b-1 was MoE] + h_mix read + GPU lookahead + fused
//                    router (mapped outputs + device sequence counter) + latent D2H (CPU-expert path);
//                    mix[b] = mixer (GDP or dev-pos sparse attention) + post-mixer write+RMSNorm + shared expert.
//                    After mix[b] the host polls the router, runs the pager/CPU work, launches the dynamic hot M1 and
//                    the join; the next block's graph starts with this block's MoE tail + post-FFN write.
//   - non-MoE block: whole[b] = [tail+write of b-1 if b-1 was MoE] + [h_mix read if needed] + GDP mixer + post-mixer
//                    write + [dense FFN] + post-FFN write (fused with the next block's h_mix read when eligible).
//   - lm_head:       [wide read + RMSNorm + output GEMV] (the logits D2H + host argmax stay outside).
// Sparse attention uses the device-position kernels keyed by a POS bucket / split-count; nc_sparse_attn_dev mirrors
// the ungraphed split/non-split dispatch exactly, so results are bitwise identical to LOCAL_GRAPHS=0.
// ================================================================================================================

bool NcEngine::Impl::local_graphs_eligible() const {
    if (!use_local_graphs || !use_cuda_graphs || all_vram_preloaded || dump.enabled()) return false;
    // PROFILE=1 measures the ungraphed kernel-level stage table; SLENDER_NC_PROFILE_GRAPHS=1 keeps graphs on.
    if (decode_profile && !profile_graphs) return false;
    if (!bank_is_col4 || cfg.n_moe_blocks <= 0 || cfg.top_k < 1 || cfg.top_k > kNcMoeM1MaxK) return false;
    if (!use_fused_misc || !use_idx_bypass || !use_fused_router) return false;
    if (cfg.num_q_heads != 16 || cfg.head_dim != 256) return false;
    if (cfg.num_experts < 1 || cfg.num_experts > 1024) return false;
    if (!nc_moe_router_fused_ok(cfg.hidden_size, cfg.num_experts, cfg.expert_latent_dim, cfg.top_k)) return false;
    if (cfg.kv_block_size() % 4 != 0) return false;
    if (stream == nullptr || d_tok_pos == nullptr || h_tok_pos == nullptr || d_router_seq == nullptr) return false;
    if (h_mapped_rids == nullptr || h_mapped_rwts == nullptr || h_mapped_rseq == nullptr || ev_router == nullptr)
        return false;
    if (m1_sp_split_scratch == nullptr || m1_expert_act == nullptr || m1_expert_out == nullptr ||
        m1_done_cnt == nullptr)
        return false;
    if (pager.vram_slots() < cfg.top_k) return false;
    if (cpu_experts_live) {
        if (cpu_pool == nullptr || h_latent_pinned == nullptr || ev_latent == nullptr) return false;
        if (lookahead_live && (h_la_ids == nullptr || h_la_scores == nullptr || la_score_scratch == nullptr ||
                               la_ticket == nullptr))
            return false;
    }
    return true;
}

int NcEngine::Impl::local_sparse_bucket(int pos) const {
    if (pos + 1 <= cfg.dsa_topk) return 0;  // indexer bypass bucket
    int bucket = std::max(1, cfg.dsa_topk * 2);
    const int cap = (int) capacity_val;
    while (bucket < pos + 1 && bucket < cap) bucket <<= 1;
    if (bucket > cap) bucket = cap;
    return bucket;
}

int NcEngine::Impl::local_sparse_split_k(int pos) const {
    return nc_m1_sp_split_k(std::min(cfg.dsa_topk, pos + 1));
}

bool NcEngine::Impl::forward_local(int32_t tok, std::string& err) {
    if (position_val >= capacity_val) {
        err = "NEMOCHONK: context capacity exceeded";
        return false;
    }
    if (tok < 0 || tok >= cfg.vocab_size) {
        err = "NEMOCHONK: token id out of vocabulary";
        return false;
    }
    const int POS = (int) position_val;
    const int H = cfg.hidden_size;
    const int E = cfg.num_experts;
    const int LD = cfg.expert_latent_dim;
    const int top_k = cfg.top_k;
    const float eps = cfg.norm_eps;
    const float dsa_eps = cfg.dsa_norm_eps;
    const int heads = cfg.gdp_heads;
    const int qk = cfg.gdp_qk_head_dim;
    const int vd = cfg.gdp_v_head_dim;
    const int Hh = cfg.gdp_householder;
    const bool cpu_live = cpu_experts_live;
    const bool la = lookahead_live && cpu_live;
    float* S0 = streams0;
    float* S1 = streams1;
    float* S2 = streams2;
    // Sparse-attention device-position bucketing: POS is the same for every sparse block of this token.
    const int sp_bucket = local_sparse_bucket(POS);
    const int sel_hint = std::min(cfg.dsa_topk, POS + 1);
    const int sp_split = nc_m1_sp_split_k(sel_hint);
    const int sp_use_split = sel_hint >= 128 ? 1 : 0;
    const int sp_gmax = sp_bucket > 0 ? sp_bucket : std::min((int) capacity_val, cfg.dsa_topk);
    const int32_t* d_pos_ptr = d_tok_pos + 1;
    // Phase 3B.5c P9: one token per decode forward with the CPU-expert path live (prefill clears cpu_experts_live).
    if (cpu_prof && cpu_live) ++p9_tokens;

    auto find_exec = [](const std::vector<LocalGraphEntry>& vec, uint64_t key) -> cudaGraphExec_t {
        for (const LocalGraphEntry& e : vec) {
            if (e.key == key) return e.exec;
        }
        return nullptr;
    };
    auto front_key = [&](int bi) -> uint64_t {
        return ((uint64_t) bi << 8) | (cpu_live ? 2u : 0u) | (la ? 1u : 0u);
    };
    auto mix_key = [&](int bi) -> uint64_t {
        if (blocks[(size_t) bi].mixer == MixerKind::SparseMqa) {
            return ((uint64_t) bi << 48) | ((uint64_t) (uint32_t) sp_bucket << 24) |
                   ((uint64_t) (uint32_t) sp_split << 4) | (uint64_t) sp_use_split;
        }
        return (uint64_t) bi;
    };

    // ---- decode-profile bookkeeping: only measure tokens whose graphs already exist (events must not be captured) --
    const bool dp_on_local = decode_profile && profile_graphs;
    bool dp_this = dp_on_local;
    if (dp_this) {
        for (size_t bi = 0; bi < blocks.size() && dp_this; ++bi) {
            if (blocks[bi].ffn == FfnKind::Moe) {
                const bool rk_sparse = ram_kv_decode() && blocks[bi].mixer == MixerKind::SparseMqa;
                if (find_exec(lg_front, front_key((int) bi)) == nullptr) {
                    dp_this = false;
                } else if (rk_sparse) {
                    if (find_exec(lg_ram_pre, mix_key((int) bi)) == nullptr ||
                        find_exec(lg_ram_post, mix_key((int) bi)) == nullptr)
                        dp_this = false;
                } else if (find_exec(lg_mix, mix_key((int) bi)) == nullptr) {
                    dp_this = false;
                }
            } else if (find_exec(lg_whole, (uint64_t) bi) == nullptr) {
                dp_this = false;
            }
        }
        if (dp_this && find_exec(lg_lmhead, 0u) == nullptr) dp_this = false;
    }
    std::chrono::steady_clock::time_point dp_t0;
    if (dp_this) {
        dp_t0 = std::chrono::steady_clock::now();
        dp_span_cursor = 0;
        if (!dp_tok_ev0) cudaEventCreate(&dp_tok_ev0);
        if (!dp_tok_ev1) cudaEventCreate(&dp_tok_ev1);
        cudaEventRecord(dp_tok_ev0, stream);
    }
    auto dpb = [&](int bucket) -> int {
        if (!dp_this) return -1;
        if (dp_span_cursor >= dp_spans.size()) {
            DecodeProfSpan sp;
            sp.bucket = bucket;
            cudaEventCreate(&sp.ev0);
            cudaEventCreate(&sp.ev1);
            dp_spans.push_back(sp);
        }
        const int idx = (int) dp_span_cursor++;
        dp_spans[(size_t) idx].bucket = bucket;
        cudaEventRecord(dp_spans[(size_t) idx].ev0, stream);
        return idx;
    };
    auto dpe = [&](int idx) {
        if (!dp_this || idx < 0) return;
        cudaEventRecord(dp_spans[(size_t) idx].ev1, stream);
    };
    auto dpk = [&](int n = 1) {
        if (dp_this) dp_launches += (uint64_t) n;
    };
    auto dps = [&]() {
        if (dp_this) ++dp_syncs;
    };

#define TRY_L(expr)          \
    do {                     \
        if (!(expr)) return false; \
    } while (0)

    // Capture or replay a graph.  On capture failure after a successful body the stream state was mutated only if
    // EndCapture failed; like the existing GDP/FFN graph code the body is only re-run directly when capture never
    // started (BeginCapture failed) or instantiation failed (the captured graph never executed).
    auto run_or_capture = [&](std::vector<LocalGraphEntry>& vec, uint64_t key, auto&& body) -> bool {
        cudaGraphExec_t ex = find_exec(vec, key);
        if (ex != nullptr) {
            if (cudaGraphLaunch(ex, stream) != cudaSuccess) {
                err = "NEMOCHONK: local cudaGraphLaunch failed";
                return false;
            }
            if (dp_this) ++dp_graph_launches;
            return true;
        }
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            return body();  // capture unavailable: run directly
        }
        dp_this = false;  // events recorded inside a capture would become non-timing event nodes
        const bool ok = body();
        cudaGraph_t graph = nullptr;
        const cudaError_t ec = cudaStreamEndCapture(stream, &graph);
        if (!ok) {
            if (graph != nullptr) cudaGraphDestroy(graph);
            return false;
        }
        if (ec != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) cudaGraphDestroy(graph);
            err = std::string("NEMOCHONK: local graph EndCapture failed: ") + cudaGetErrorString(ec);
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ei = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (ei != cudaSuccess || exec == nullptr) {
            err = std::string("NEMOCHONK: local graph Instantiate failed: ") + cudaGetErrorString(ei);
            return false;
        }
        vec.push_back(LocalGraphEntry{key, exec});
        if (cudaGraphLaunch(exec, stream) != cudaSuccess) {
            err = "NEMOCHONK: local cudaGraphLaunch failed";
            return false;
        }
        if (dp_this) ++dp_graph_launches;
        return true;
    };

    // ---- static segment bodies (only device-side operations; safe to capture) ----
    auto run_gdp_body = [&](const BlockW& bw, int bi) -> bool {
        const GdpW& g = bw.gdp;
        const bool can_fused6 = g.wq_pal.valid() && g.wk_pal.valid() && g.wv_pal.valid() && g.wo_gate_pal.valid() &&
                                g.w_decay_pal.valid() && g.w_beta_pal.valid();
        if (can_fused6) {
            NcPal12Proj6 p6;
            p6.w[0] = g.wq_pal;       p6.y[0] = gmixed;
            p6.w[1] = g.wk_pal;       p6.y[1] = gmixed + g.q_dim;
            p6.w[2] = g.wv_pal;       p6.y[2] = gmixed + g.q_dim + g.k_dim;
            p6.w[3] = g.wo_gate_pal;  p6.y[3] = ggate;
            p6.w[4] = g.w_decay_pal;  p6.y[4] = gdecay;
            p6.w[5] = g.w_beta_pal;   p6.y[5] = gbeta;
            p6.in_dim = H;
            TRY_L(nc_linear_pal12_fused6(h_mix, p6, err, stream));
        } else {
            TRY_L(gdp_linear_m1(h_mix, g.wq, g.wq_pal, H, g.q_dim, gmixed, err));
            TRY_L(gdp_linear_m1(h_mix, g.wk, g.wk_pal, H, g.k_dim, gmixed + g.q_dim, err));
            TRY_L(gdp_linear_m1(h_mix, g.wv, g.wv_pal, H, g.v_dim, gmixed + g.q_dim + g.k_dim, err));
            TRY_L(gdp_linear_m1(h_mix, g.wo_gate, g.wo_gate_pal, H, g.out_dim, ggate, err));
            TRY_L(gdp_linear_m1(h_mix, g.w_decay, g.w_decay_pal, H, heads, gdecay, err));
            TRY_L(gdp_linear_m1(h_mix, g.w_beta, g.w_beta_pal, H, heads * Hh, gbeta, err));
        }
        TRY_L(nc_causal_conv_silu(gmixed, g.conv, conv_state[(size_t) bi], g.conv_dim, cfg.gdp_conv_kernel, gconv, err,
                                  stream));
        const float* qc = gconv;
        const float* kc = gconv + g.q_dim;
        const float* vc = gconv + g.q_dim + g.k_dim;
        const float qscale = 1.0f / std::sqrt((float) qk);
        TRY_L(nc_gdp_l2norm_gates(qc, kc, gdecay, gbeta, g.dt_bias, g.A_log, heads, Hh, qk, qscale, 1e-6f, gqn, gkn, gg,
                                  gbeta_s, err, stream));
        TRY_L(nc_gdp_recurrence(gqn, gkn, vc, gg, gbeta_s, gdp_state[(size_t) bi], heads, Hh, qk, vd, gdpo, err,
                                stream));
        TRY_L(nc_rmsnorm_gated(gdpo, ggate, g.o_norm, heads, vd, eps, gdpnorm, err, stream));
        TRY_L(gdp_linear_m1(gdpnorm, g.wo, g.wo_pal, g.out_dim, H, mixer_out, err));
        return true;
    };

    // ---- Phase 3B.5c Task 3: RAM-KV sparse mixer split into pre (proj + indexer + top-k + publish + current-row KV
    //      store to pinned RAM) and post (compact sparse attention on the H2D scratch + wo + post-mixer write/RMSNorm
    //      + shared expert).  Both are device-only and graph-capturable; the pre event is recorded outside capture and
    //      the host gather/H2D happens between the pre and post launches.
    auto run_sparse_pre_body = [&](const BlockW& bw, int bi) -> bool {
        const SparseW& sp = bw.sparse;
        TRY_L(linear_apply(sp.wq, h_mix, sq, err));
        TRY_L(linear_apply(sp.wk, h_mix, sk, err));
        TRY_L(linear_apply(sp.wv, h_mix, sv, err));
        const bool idx_bypass = (POS + 1) <= cfg.dsa_topk;
        if (sp.has_indexer) {
            if (idx_bypass) {
                TRY_L(linear_apply(sp.idx_wk, h_mix, idx_kraw, err));
                TRY_L(nc_indexer_k_store_dev(idx_kraw, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps, d_pos_ptr,
                                             idx_k_cache[(size_t) bi], idx_k_scales[(size_t) bi], err, stream));
                TRY_L(nc_iota_i32_dev(selected, d_pos_ptr, std::min((int) capacity_val, cfg.dsa_topk), err, stream));
            } else {
                TRY_L(nc_layernorm(h_mix, sp.qnorm_w, sp.qnorm_b, H, dsa_eps, idx_qin, err, stream));
                TRY_L(linear_apply(sp.idx_wq_b, idx_qin, idx_qraw, err));
                TRY_L(linear_apply(sp.idx_wk, h_mix, idx_kraw, err));
                TRY_L(linear_apply(sp.idx_weights, h_mix, idx_weights, err));
                const float wscale = (1.0f / std::sqrt((float) cfg.dsa_head_dim)) *
                                     (1.0f / std::sqrt((float) cfg.dsa_indexer_heads));
                TRY_L(nc_indexer_q_quant(idx_qraw, idx_weights, wscale, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                         idx_qbytes, idx_wprime, err, stream));
                TRY_L(nc_indexer_k_store_dev(idx_kraw, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps, d_pos_ptr,
                                             idx_k_cache[(size_t) bi], idx_k_scales[(size_t) bi], err, stream));
                TRY_L(nc_indexer_scores_dev(idx_qbytes, idx_wprime, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                            idx_k_cache[(size_t) bi], idx_k_scales[(size_t) bi], d_pos_ptr, sp_gmax,
                                            scores, err, stream));
                TRY_L(nc_dsa_topk_gpu_dev(scores, d_pos_ptr, cfg.dsa_topk, sp_gmax, selected, err, stream));
                // Publish the ascending top-k ids to mapped pinned memory for the E-core gather (fenced).
                TRY_L(nc_ram_kv_publish_selected(selected, cfg.dsa_topk, d_ram_kv_sel, err, stream));
            }
        } else {
            TRY_L(nc_iota_i32_dev(selected, d_pos_ptr, std::min((int) capacity_val, cfg.dsa_topk), err, stream));
        }
        const int kv_block = cfg.kv_block_size();
        const int si = sparse_layer_of_block[(size_t) bi];
        const RamKvLayerPtrs& rl = ram_kv_layers[(size_t) si];
        TRY_L(nc_kv_quant_store_dev_ram(sk, sv, cfg.head_dim, kv_block, d_pos_ptr, rl.d_k, rl.d_ksc, rl.d_v, rl.d_vsc,
                                        err, stream));
        return true;
    };

    auto run_sparse_post_body = [&](const BlockW& bw, int bi) -> bool {
        const SparseW& sp = bw.sparse;
        const int kv_block = cfg.kv_block_size();
        const float attn_scale = 1.0f / std::sqrt((float) cfg.head_dim);
        const uint8_t* sc = d_ram_kv_scratch;
        const uint8_t* skc = sc + (size_t) ram_kv_geom.st_off_k;
        const uint8_t* svc = sc + (size_t) ram_kv_geom.st_off_v;
        const float* sksc = reinterpret_cast<const float*>(sc + (size_t) ram_kv_geom.st_off_ksc);
        const float* svsc = reinterpret_cast<const float*>(sc + (size_t) ram_kv_geom.st_off_vsc);
        // Existing full-cache kernels read the staged 4-region scratch through the static iota `selected`
        // (s = i -> row i = the i-th ascending selected key); same rows/order as the full-cache path -> bitwise equal.
        TRY_L(nc_sparse_attn_dev(sq, skc, sksc, svc, svsc, d_ram_kv_iota, d_pos_ptr, cfg.dsa_topk, cfg.num_q_heads,
                                 cfg.head_dim, kv_block, attn_scale, s_attn, err, stream, m1_sp_split_scratch, sp_split,
                                 sel_hint));
        TRY_L(linear_apply(sp.wo, s_attn, mixer_out, err));
        return true;
    };

    auto run_sparse_body = [&](const BlockW& bw, int bi) -> bool {
        const SparseW& sp = bw.sparse;
        TRY_L(linear_apply(sp.wq, h_mix, sq, err));
        TRY_L(linear_apply(sp.wk, h_mix, sk, err));
        TRY_L(linear_apply(sp.wv, h_mix, sv, err));
        const bool idx_bypass = (POS + 1) <= cfg.dsa_topk;
        if (sp.has_indexer) {
            if (idx_bypass) {
                TRY_L(linear_apply(sp.idx_wk, h_mix, idx_kraw, err));
                TRY_L(nc_indexer_k_store_dev(idx_kraw, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps, d_pos_ptr,
                                             idx_k_cache[(size_t) bi], idx_k_scales[(size_t) bi], err, stream));
                TRY_L(nc_iota_i32_dev(selected, d_pos_ptr, std::min((int) capacity_val, cfg.dsa_topk), err, stream));
            } else {
                TRY_L(nc_layernorm(h_mix, sp.qnorm_w, sp.qnorm_b, H, dsa_eps, idx_qin, err, stream));
                TRY_L(linear_apply(sp.idx_wq_b, idx_qin, idx_qraw, err));
                TRY_L(linear_apply(sp.idx_wk, h_mix, idx_kraw, err));
                TRY_L(linear_apply(sp.idx_weights, h_mix, idx_weights, err));
                const float wscale = (1.0f / std::sqrt((float) cfg.dsa_head_dim)) *
                                     (1.0f / std::sqrt((float) cfg.dsa_indexer_heads));
                TRY_L(nc_indexer_q_quant(idx_qraw, idx_weights, wscale, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                         idx_qbytes, idx_wprime, err, stream));
                TRY_L(nc_indexer_k_store_dev(idx_kraw, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps, d_pos_ptr,
                                             idx_k_cache[(size_t) bi], idx_k_scales[(size_t) bi], err, stream));
                TRY_L(nc_indexer_scores_dev(idx_qbytes, idx_wprime, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                            idx_k_cache[(size_t) bi], idx_k_scales[(size_t) bi], d_pos_ptr, sp_gmax,
                                            scores, err, stream));
                TRY_L(nc_dsa_topk_gpu_dev(scores, d_pos_ptr, cfg.dsa_topk, sp_gmax, selected, err, stream));
            }
        } else {
            TRY_L(nc_iota_i32_dev(selected, d_pos_ptr, std::min((int) capacity_val, cfg.dsa_topk), err, stream));
        }
        const int kv_block = cfg.kv_block_size();
        const float attn_scale = 1.0f / std::sqrt((float) cfg.head_dim);
        TRY_L(nc_kv_quant_store_dev(sk, sv, cfg.head_dim, kv_block, d_pos_ptr, k_cache[(size_t) bi],
                                     k_scales[(size_t) bi], v_cache[(size_t) bi], v_scales[(size_t) bi], err, stream));
        TRY_L(nc_sparse_attn_dev(sq, k_cache[(size_t) bi], k_scales[(size_t) bi], v_cache[(size_t) bi],
                                 v_scales[(size_t) bi], selected, d_pos_ptr, cfg.dsa_topk, cfg.num_q_heads, cfg.head_dim,
                                 kv_block, attn_scale, s_attn, err, stream, m1_sp_split_scratch, sp_split, sel_hint));
        TRY_L(linear_apply(sp.wo, s_attn, mixer_out, err));
        return true;
    };

    auto run_moe_tail_body = [&](int bprev) -> bool {
        const BlockW& bw = blocks[(size_t) bprev];
        const MoeW& m = bw.moe;
        TRY_L(nc_rmsnorm(routed_sum, m.routed_norm, LD, eps, routed_normed, err, stream));
        TRY_L(linear_apply(LinearW{false, LD, H, m.up, nullptr, nullptr}, routed_normed, routed_out, err));
        TRY_L(nc_copy_scale_add(update, routed_out, shared_out, 1.0f, H, err, stream));
        const bool fuse_next = (bprev + 1) < (int) blocks.size() && blocks[(size_t) bprev + 1].ffn != FfnKind::Moe;
        if (fuse_next) {
            const BlockW& nb = blocks[(size_t) bprev + 1];
            TRY_L(nc_wide_write_rmsnorm(S0, S1, S2, update, H, bw.ffn_ret_f[0], bw.ffn_ret_f[1], bw.ffn_ret_f[2],
                                        bw.ffn_write_f[0], bw.ffn_write_f[1], bw.ffn_write_f[2], nb.read_f[0], nb.read_f[1],
                                        nb.read_f[2], nb.attn_norm, eps, h_mix, err, stream));
        } else {
            TRY_L(nc_wide_write(S0, S1, S2, update, H, bw.ffn_ret_f[0], bw.ffn_ret_f[1], bw.ffn_ret_f[2],
                                bw.ffn_write_f[0], bw.ffn_write_f[1], bw.ffn_write_f[2], err, stream));
        }
        return true;
    };

    auto run_front_body = [&](int bi) -> bool {
        const BlockW& bw = blocks[(size_t) bi];
        const MoeW& m = bw.moe;
        if (bi > 0 && blocks[(size_t) bi - 1].ffn == FfnKind::Moe) TRY_L(run_moe_tail_body(bi - 1));
        TRY_L(nc_wide_read_rmsnorm(S0, S1, S2, bw.read_f[0], bw.read_f[1], bw.read_f[2], bw.attn_norm, H, eps, h_mix,
                                   err, stream));
        if (la) TRY_L(launch_gpu_lookahead(m, S0, S1, S2, err));
        int32_t* fm_ids = d_mapped_rids + (size_t) bi * kNcMoeM1MaxK;
        float* fm_wts = d_mapped_rwts + (size_t) bi * kNcMoeM1MaxK;
        uint32_t* fm_seq = d_mapped_rseq + bi;
        TRY_L(nc_moe_router_fused(S0, S1, S2, m.shortcut_read_f[0], m.shortcut_read_f[1], m.shortcut_read_f[2],
                                  m.shortcut_norm, H, eps, m.gate, m.down, E, LD, m.biases_dev, top_k, cfg.routed_scale,
                                  router_logits, latent, router_ids_dev, router_weights_dev, fm_ids, fm_wts, fm_seq,
                                  0u, router_gate_done, err, stream, d_router_seq));
        if (cpu_live) {
            const cudaError_t ce = cudaMemcpyAsync(h_latent_pinned, latent, (size_t) LD * sizeof(float),
                                                   cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) {
                err = std::string("NEMOCHONK: CPU-expert latent D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    };

    auto run_mix_tail_body = [&](const BlockW& bw) -> bool {
        TRY_L(nc_wide_write_rmsnorm(S0, S1, S2, mixer_out, H, bw.ret_f[0], bw.ret_f[1], bw.ret_f[2], bw.write_f[0],
                                    bw.write_f[1], bw.write_f[2], bw.ffn_read_f[0], bw.ffn_read_f[1], bw.ffn_read_f[2],
                                    bw.ffn_norm, eps, h_ffn, err, stream));
        const MoeW& m = bw.moe;
        TRY_L(linear_apply(m.shared_w1, h_ffn, shared_mid, err));
        if (m.shared_w2.mxfp8 && (cfg.expert_hidden_dim & 31) == 0) {
            TRY_L(nc_clamped_relu2_mxfp8_quant(shared_mid, cfg.expert_hidden_dim, false, quant_qbytes, quant_scales,
                                               err, stream));
            TRY_L(nc_linear_mxfp8(quant_qbytes, quant_scales, m.shared_w2.wq, m.shared_w2.ws, m.shared_w2.in,
                                  m.shared_w2.out, shared_out, err, stream));
        } else {
            TRY_L(nc_clamped_relu2(shared_mid, cfg.expert_hidden_dim, false, act_buf, err, stream));
            TRY_L(linear_apply(m.shared_w2, act_buf, shared_out, err));
        }
        return true;
    };

    auto run_mix_body = [&](int bi) -> bool {
        const BlockW& bw = blocks[(size_t) bi];
        if (bw.mixer == MixerKind::Gdp) TRY_L(run_gdp_body(bw, bi));
        else TRY_L(run_sparse_body(bw, bi));
        return run_mix_tail_body(bw);
    };

    auto run_whole_body = [&](int bi) -> bool {
        const BlockW& bw = blocks[(size_t) bi];
        if (bi > 0 && blocks[(size_t) bi - 1].ffn == FfnKind::Moe) TRY_L(run_moe_tail_body(bi - 1));
        const bool need_read = (bi == 0) || (blocks[(size_t) bi - 1].ffn == FfnKind::None);
        if (need_read)
            TRY_L(nc_wide_read_rmsnorm(S0, S1, S2, bw.read_f[0], bw.read_f[1], bw.read_f[2], bw.attn_norm, H, eps,
                                       h_mix, err, stream));
        TRY_L(run_gdp_body(bw, bi));
        if (bw.ffn != FfnKind::None) {
            TRY_L(nc_wide_write_rmsnorm(S0, S1, S2, mixer_out, H, bw.ret_f[0], bw.ret_f[1], bw.ret_f[2], bw.write_f[0],
                                        bw.write_f[1], bw.write_f[2], bw.ffn_read_f[0], bw.ffn_read_f[1],
                                        bw.ffn_read_f[2], bw.ffn_norm, eps, h_ffn, err, stream));
        } else {
            TRY_L(nc_wide_write(S0, S1, S2, mixer_out, H, bw.ret_f[0], bw.ret_f[1], bw.ret_f[2], bw.write_f[0],
                                bw.write_f[1], bw.write_f[2], err, stream));
        }
        if (bw.ffn == FfnKind::Dense) {
            const DenseW& d = bw.dense;
            TRY_L(linear_apply(d.w1, h_ffn, ffn_mid, err));
            if (d.w2.mxfp8 && (cfg.dense_ffn_dim & 31) == 0) {
                TRY_L(nc_clamped_relu2_mxfp8_quant(ffn_mid, cfg.dense_ffn_dim, false, quant_qbytes, quant_scales, err,
                                                   stream));
                TRY_L(nc_linear_mxfp8(quant_qbytes, quant_scales, d.w2.wq, d.w2.ws, d.w2.in, d.w2.out, update, err,
                                      stream));
            } else {
                TRY_L(nc_clamped_relu2(ffn_mid, cfg.dense_ffn_dim, false, act_buf, err, stream));
                TRY_L(linear_apply(d.w2, act_buf, update, err));
            }
        }
        if (bw.ffn != FfnKind::None) {
            const bool fuse_next = (bi + 1) < (int) blocks.size() && blocks[(size_t) bi + 1].ffn != FfnKind::Moe;
            if (fuse_next) {
                const BlockW& nb = blocks[(size_t) bi + 1];
                TRY_L(nc_wide_write_rmsnorm(S0, S1, S2, update, H, bw.ffn_ret_f[0], bw.ffn_ret_f[1], bw.ffn_ret_f[2],
                                            bw.ffn_write_f[0], bw.ffn_write_f[1], bw.ffn_write_f[2], nb.read_f[0],
                                            nb.read_f[1], nb.read_f[2], nb.attn_norm, eps, h_mix, err, stream));
            } else {
                TRY_L(nc_wide_write(S0, S1, S2, update, H, bw.ffn_ret_f[0], bw.ffn_ret_f[1], bw.ffn_ret_f[2],
                                    bw.ffn_write_f[0], bw.ffn_write_f[1], bw.ffn_write_f[2], err, stream));
            }
        }
        return true;
    };

    // ---- embedding (host-embed row H2D + fused embed; per-token so outside the graphs) ----
    {
        const int sp_m = dpb(DP_MISC);
        if (host_embed) {
            const uint16_t* row = embed_host.data() + (size_t) tok * (size_t) H;
            const cudaError_t ce =
                cudaMemcpyAsync(embed_row, row, (size_t) H * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("NEMOCHONK: embedding row upload failed: ") + cudaGetErrorString(ce);
                return false;
            }
            TRY_L(nc_embed_wide(embed_row, H, 0, h0, S0, S1, S2, err, stream));
        } else {
            TRY_L(nc_embed_wide(embed, H, tok, h0, S0, S1, S2, err, stream));
        }
        dpk(1);
        dpe(sp_m);
    }

    // ---- token position H2D for the device-position sparse-attention kernels ----
    h_tok_pos[0] = tok;
    h_tok_pos[1] = POS;
    if (cudaMemcpyAsync(d_tok_pos, h_tok_pos, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "NEMOCHONK: local-graph tok/pos H2D failed";
        return false;
    }

    for (size_t bi = 0; bi < blocks.size(); ++bi) {
        const BlockW& bw = blocks[bi];
        if (bw.ffn != FfnKind::Moe) {
            const int sp = dpb(DP_GRAPH_SEG);
            if (!run_or_capture(lg_whole, (uint64_t) bi, [&]() { return run_whole_body((int) bi); })) return false;
            dpk(1);
            dpe(sp);
            continue;
        }
        const MoeW& m = bw.moe;
        const bool rk_sparse = ram_kv_decode() && bw.mixer == MixerKind::SparseMqa;
        const uint32_t seq_before = h_mapped_rseq[bi];
        {
            const int sp = dpb(DP_GRAPH_SEG);
            if (!run_or_capture(lg_front, front_key((int) bi), [&]() { return run_front_body((int) bi); }))
                return false;
            dpk(1);
            // Events are recorded after the front graph and before the mix graph is enqueued: ev_latent completes
            // when the front graph (through the latent D2H) is done, while the mix graph (mixer + shared) still
            // overlaps the host-side CPU-expert layer.  They double as the WDDM flush nudge for the mapped poll.
            cudaEventRecord(ev_router, stream);
            if (cpu_live) cudaEventRecord(ev_latent, stream);
            cudaEventQuery(ev_router);
            dpe(sp);
        }
        if (rk_sparse) {
            // Phase 3B.5c Task 3: sparse mixer pre graph (proj + indexer + top-k + publish + KV store to pinned RAM).
            // Launched before the poll/CPU branch so the GPU pre work overlaps the CPU-expert layer; the pre event is
            // recorded outside capture and waited after the CPU/join branch.
            const int sp = dpb(DP_GRAPH_SEG);
            if (!run_or_capture(lg_ram_pre, mix_key((int) bi), [&]() { return run_sparse_pre_body(bw, (int) bi); }))
                return false;
            dpk(1);
            if (cudaEventRecord(ev_ram_pre, stream) != cudaSuccess) {
                err = "NEMOCHONK: RAM-KV pre event record failed";
                return false;
            }
            dpe(sp);
        } else {
            const int sp = dpb(DP_GRAPH_SEG);
            if (!run_or_capture(lg_mix, mix_key((int) bi), [&]() { return run_mix_body((int) bi); })) return false;
            dpk(1);
            dpe(sp);
        }
        // ---- mapped router poll (zero cudaStreamSynchronize; the graphed router publishes a fresh device-issued
        // sequence number, so the host waits for the mapped value to change from the pre-launch snapshot) ----
        const int sp_poll = dpb(DP_MOE_ROUTER);
        std::chrono::steady_clock::time_point t_poll;
        if (dp_this) t_poll = std::chrono::steady_clock::now();
        const volatile uint32_t* seq_p = h_mapped_rseq + bi;
        int spins = 0;
        while (*seq_p == seq_before) {
#if defined(_MSC_VER)
            _mm_pause();
#endif
            ++spins;
            if ((spins & 0xFFFF) == 0) {
                const cudaError_t qe = cudaEventQuery(ev_router);
                if (qe == cudaSuccess) {
                    if (*seq_p != seq_before) break;
                } else if (qe != cudaErrorNotReady) {
                    err = std::string("NEMOCHONK: router event query failed: ") + cudaGetErrorString(qe);
                    return false;
                }
                if (spins >= 4000000) {
                    if (cudaEventSynchronize(ev_router) != cudaSuccess) {
                        err = "NEMOCHONK: router event sync failed";
                        return false;
                    }
                    dps();
                    break;
                }
            }
        }
        if (dp_this)
            dp_router_cpu_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_poll).count();
        dpe(sp_poll);
        int ids_hoist[64];
        float w_hoist[64];
        {
            const int32_t* mrids = h_mapped_rids + (size_t) bi * kNcMoeM1MaxK;
            const float* mrwts = h_mapped_rwts + (size_t) bi * kNcMoeM1MaxK;
            for (int k = 0; k < top_k; ++k) {
                ids_hoist[k] = (int) mrids[k];
                w_hoist[k] = mrwts[k];
            }
        }
        // Phase 3B.5c P9: phase window starts just after the router ids/weights host copy (before begin_layer).
        const bool p9 = cpu_prof && cpu_live;
        P9Clock::time_point p9_t0;
        NcCpuPoolProf p9_pool0{};
        uint64_t p9_nvme0 = 0;
        double p9_wait_h_us = 0.0, p9_fetch_us = 0.0, p9_promo_us = 0.0, p9_la_us = 0.0, p9_join_us = 0.0;
        if (p9) {
            p9_t0 = P9Clock::now();
            p9_pool0 = cpu_pool->prof();
            p9_nvme0 = pager.io_wait_ns();
        }
        pager.begin_layer();
        if (!cpu_live) {
            // CPU_EXPERTS=0 parity path: exact prefetch on the compute stream, per-expert weight H2D on the stream,
            // then the dynamic grouped M1 (fixed args -> static; launched outside the graphs because the pager
            // selects the record addresses).
            const int sp_pf = dpb(DP_MOE_PAGER_H2D);
            std::chrono::steady_clock::time_point t_pg;
            if (dp_this) t_pg = std::chrono::steady_clock::now();
            if (!pager.prefetch(m.ordinal, ids_hoist, top_k, err, stream)) return false;
            if (dp_this)
                dp_pager_cpu_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
            dpe(sp_pf);
            NcMoeM1Batch batch;
            batch.top_k = top_k;
            batch.latent_dim = LD;
            batch.hidden_dim = cfg.expert_hidden_dim;
            batch.w1_low_off = cs_w1_layout.low_codes_off;
            batch.w1_sc_off = cs_w1_layout.scales_off;
            batch.w1_chunks = cs_w1_layout.chunks;
            batch.w1_groups = cs_w1_layout.groups;
            batch.w1_strips = cs_w1_layout.strips;
            batch.w2_base_off = (int64_t) cs_w1_bytes;
            batch.w2_low_off = cs_w2_layout.low_codes_off;
            batch.w2_sc_off = cs_w2_layout.scales_off;
            batch.w2_chunks = cs_w2_layout.chunks;
            batch.w2_groups = cs_w2_layout.groups;
            batch.w2_strips = cs_w2_layout.strips;
            const int sp_pf2 = dpb(DP_MOE_PAGER_H2D);
            if (dp_this) t_pg = std::chrono::steady_clock::now();
            for (int k = 0; k < top_k; ++k) {
                const uint8_t* rec = nullptr;
                if (!pager.fetch(m.ordinal, ids_hoist[k], &rec, err, stream)) return false;
                batch.rec[k] = rec;
                batch.wt[k] = w_hoist[k];
            }
            if (dp_this)
                dp_pager_cpu_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
            dpe(sp_pf2);
            const int sp_ex = dpb(DP_MOE_EXPERT_GPU);
            if (!nc_moe_grouped_m1(batch, latent, m1_expert_act, m1_expert_out, m1_done_cnt, routed_sum, err, stream))
                return false;
            dpk(2);
            dpe(sp_ex);
        } else {
            // NC-4 CPU-expert path: hot VRAM experts on GPU (dynamic grouped M1), the rest on the P-core pool.
            const int sp_hot = dpb(DP_MOE_EXPERT_GPU);
            NcMoeM1Batch batch;
            batch.top_k = 0;
            batch.latent_dim = LD;
            batch.hidden_dim = cfg.expert_hidden_dim;
            batch.w1_low_off = cs_w1_layout.low_codes_off;
            batch.w1_sc_off = cs_w1_layout.scales_off;
            batch.w1_chunks = cs_w1_layout.chunks;
            batch.w1_groups = cs_w1_layout.groups;
            batch.w1_strips = cs_w1_layout.strips;
            batch.w2_base_off = (int64_t) cs_w1_bytes;
            batch.w2_low_off = cs_w2_layout.low_codes_off;
            batch.w2_sc_off = cs_w2_layout.scales_off;
            batch.w2_chunks = cs_w2_layout.chunks;
            batch.w2_groups = cs_w2_layout.groups;
            batch.w2_strips = cs_w2_layout.strips;
            int cpu_ids[64];
            float cpu_wts[64];
            int n_cpu = 0;
            for (int k = 0; k < top_k; ++k) {
                const uint8_t* rec = nullptr;
                if (pager.fetch_vram_hit(m.ordinal, ids_hoist[k], &rec, err)) {
                    batch.rec[batch.top_k] = rec;
                    batch.wt[batch.top_k] = w_hoist[k];
                    ++batch.top_k;
                } else {
                    cpu_ids[n_cpu] = ids_hoist[k];
                    cpu_wts[n_cpu] = w_hoist[k];
                    ++n_cpu;
                }
            }
            if (prefill_seed_enabled &&
                (int) decode_expert_counts.size() == cfg.n_moe_blocks * cfg.num_experts) {
                for (int k = 0; k < top_k; ++k)
                    ++decode_expert_counts[(size_t) m.ordinal * (size_t) E + (size_t) ids_hoist[k]];
                decode_requests += (uint64_t) top_k;
            }
            const bool had_hot = batch.top_k > 0;
            if (had_hot) {
                if (!nc_moe_grouped_m1(batch, latent, m1_expert_act, m1_expert_out, m1_done_cnt, routed_sum, err,
                                       stream))
                    return false;
                dpk(2);
            }
            dpe(sp_hot);
            if (!use_wave_split) {
            // ---- legacy single-wave order (SLENDER_NC_CPU_WAVE_SPLIT=0): prefetch all -> fetch -> promo ->
            //      latent sync -> lookahead -> one CPU layer -> join.
            if (n_cpu > 0) {
                const int sp_pf = dpb(DP_MOE_PAGER_H2D);
                std::chrono::steady_clock::time_point t_pg;
                if (dp_this) t_pg = std::chrono::steady_clock::now();
                // Host-only RAM records: pass a null stream so a RAM-slot reuse never calls cudaStreamSynchronize.
                if (!pager.prefetch(m.ordinal, cpu_ids, n_cpu, err, nullptr)) return false;
                if (dp_this)
                    dp_pager_cpu_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                dpe(sp_pf);
            } else {
                if (!pager.wait_prefetch_async(err)) return false;
            }
            const P9Clock::time_point p9_fetch0 = p9 ? P9Clock::now() : P9Clock::time_point{};
            NcCpuExpertJob jobs[64];
            for (int k = 0; k < n_cpu; ++k) {
                const uint8_t* hrec = nullptr;
                if (!pager.fetch_host(m.ordinal, cpu_ids[k], &hrec, err, nullptr)) return false;
                jobs[k].rec = hrec;
                jobs[k].route_weight = cpu_wts[k];
            }
            if (p9) p9_fetch_us = p9_us_since(p9_fetch0);
            if (vram_promote_enabled && nc_vram_promote_layer_allowed(m.ordinal, cfg.n_moe_blocks)) {
                const P9Clock::time_point p9_pr0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                int promoted = 0;
                if (!pager.note_decode_layer(m.ordinal, ids_hoist, top_k, vram_promote_min_hits, &vram_promote_budget,
                                             &promoted, err))
                    return false;
                la_stat_promoted += (uint64_t) promoted;
                la_stat_promoted_bytes += (uint64_t) promoted * (uint64_t) expert_layout.record_bytes;
                if (p9) p9_promo_us = p9_us_since(p9_pr0);
            }
            // Wait for the router's latent D2H (inside the front graph; usually already done by now).
            {
                const P9Clock::time_point p9_w0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                if (cudaEventSynchronize(ev_latent) != cudaSuccess) {
                    err = "NEMOCHONK: CPU-expert latent sync failed";
                    return false;
                }
                if (p9) p9_wait_h_us = p9_us_since(p9_w0);
            }
            if (la) {
                const P9Clock::time_point p9_l0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                if (!lookahead_step(m.ordinal, ids_hoist, top_k, err)) return false;
                if (p9) p9_la_us = p9_us_since(p9_l0);
            }
            const int sp_cpu = dpb(DP_CPU_EXPERT_WAIT);
            std::chrono::steady_clock::time_point t_cpu;
            if (dp_this) t_cpu = std::chrono::steady_clock::now();
            const P9Clock::time_point p9_old0 = p9 ? P9Clock::now() : P9Clock::time_point{};
            if (n_cpu > 0) {
                cpu_pool->run_layer_col4_vpdpwssd(jobs, n_cpu, cs_w1_layout, cs_w2_layout, h_latent_pinned,
                                                  /*bf16_clamp=*/true, h_cpu_partial);
            }
            const P9Clock::time_point p9_j0 = p9 ? P9Clock::now() : P9Clock::time_point{};
            std::atomic_thread_fence(std::memory_order_seq_cst);  // flush host stores before the join launch
            if (n_cpu > 0) {
                TRY_L(nc_cpu_partial_join(d_cpu_partial, routed_sum, LD, had_hot, err, stream));
                dpk(1);
            } else if (!had_hot) {
                TRY_L(nc_zero(routed_sum, LD, err, stream));
                dpk(1);
            }
            const P9Clock::time_point p9_end = p9 ? P9Clock::now() : P9Clock::time_point{};
            if (p9) p9_join_us = p9_us_since(p9_j0);
            if (dp_this)
                dp_cpu_wall_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu).count();
            dpe(sp_cpu);
            if (p9) {
                P9Layer L;
                const NcCpuPoolProf p1 = cpu_pool->prof();
                L.phase_us = std::chrono::duration<double, std::micro>(p9_end - p9_t0).count();
                L.old_wall_us = std::chrono::duration<double, std::micro>(p9_end - p9_old0).count();
                L.wait_h_us = p9_wait_h_us;
                L.wake_us = (double) (p1.wake_ns - p9_pool0.wake_ns) / 1000.0;
                L.pure_us = (double) (p1.pure_ns - p9_pool0.pure_ns) / 1000.0;
                L.nvme_us = (double) (pager.io_wait_ns() - p9_nvme0) / 1000.0;
                L.misc_us = L.phase_us - L.wait_h_us - L.wake_us - L.pure_us - L.nvme_us;
                L.pin_us = (double) (p1.pin_ns - p9_pool0.pin_ns) / 1000.0;
                L.quant_us = (double) (p1.quant_ns - p9_pool0.quant_ns) / 1000.0;
                L.barrier_us = (double) (p1.barrier_ns - p9_pool0.barrier_ns) / 1000.0;
                L.sum_us = (double) (p1.sum_ns - p9_pool0.sum_ns) / 1000.0;
                L.join_us = (double) (p1.join_ns - p9_pool0.join_ns) / 1000.0 + p9_join_us;
                L.fetch_us = p9_fetch_us;
                L.promo_us = p9_promo_us;
                L.la_us = p9_la_us;
                L.n_cpu = n_cpu;
                L.n_ready = n_cpu;
                L.n_cold = 0;
                L.waves = n_cpu > 0 ? 1 : 0;
                p9_add_layer(L, m.ordinal);
            }
            } else {
            // ---- wave-split order (default): RAM-ready CPU experts run while this layer's exact cold reads are in
            //      flight; cold experts run after the reads complete.  Same hot split / had_hot / join, same CPU job
            //      k order, per-job arithmetic and ascending-j sum (bit-identical CPU partial sum).
            int ready_idx[64], cold_idx[64], cold_ids[64];
            int n_ready = 0, n_cold = 0;
            for (int c = 0; c < n_cpu; ++c) {
                if (pager.is_ram_resident(m.ordinal, cpu_ids[c])) {
                    ready_idx[n_ready++] = c;
                } else {
                    cold_ids[n_cold] = cpu_ids[c];
                    cold_idx[n_cold] = c;
                    ++n_cold;
                }
            }
            NcCpuExpertJob jobs[64];
            // (1) Ready records: fetch_host drains any prior-layer lookahead batch on its first call (counted as
            //     NVMe wait) and pins each RAM-hit record at the current layer epoch.  With no ready jobs, drain
            //     the prior batch explicitly before mixing new reads into the async counters.
            const int sp_pf = dpb(DP_MOE_PAGER_H2D);
            std::chrono::steady_clock::time_point t_pg;
            if (dp_this) t_pg = std::chrono::steady_clock::now();
            if (n_ready > 0) {
                const P9Clock::time_point p9_f0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                for (int g = 0; g < n_ready; ++g) {
                    const int c = ready_idx[g];
                    const uint8_t* hrec = nullptr;
                    if (!pager.fetch_host(m.ordinal, cpu_ids[c], &hrec, err, nullptr)) return false;
                    jobs[c].rec = hrec;
                    jobs[c].route_weight = cpu_wts[c];
                }
                if (p9) p9_fetch_us += p9_us_since(p9_f0);
            } else {
                if (!pager.wait_prefetch_async(err)) return false;
            }
            // (2) Submit this layer's exact cold reads non-blocking; they run while the ready wave computes.
            if (n_cold > 0) {
                if (!pager.submit_cold_async(m.ordinal, cold_ids, n_cold, err)) return false;
            }
            if (dp_this)
                dp_pager_cpu_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
            dpe(sp_pf);
            // (3) Promotion early when nothing is cold (all selected experts already RAM/VRAM-resident); otherwise
            //     it runs after the cold records are fetched so every selected RAM expert is counted.  3B.5c:
            //     gated to early/mid MoE layers only (never the last 4, which overlap lm_head).
            if (vram_promote_enabled && n_cold == 0 && nc_vram_promote_layer_allowed(m.ordinal, cfg.n_moe_blocks)) {
                const P9Clock::time_point p9_pr0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                int promoted = 0;
                if (!pager.note_decode_layer(m.ordinal, ids_hoist, top_k, vram_promote_min_hits,
                                             &vram_promote_budget, &promoted, err))
                    return false;
                la_stat_promoted += (uint64_t) promoted;
                la_stat_promoted_bytes += (uint64_t) promoted * (uint64_t) expert_layout.record_bytes;
                if (p9) p9_promo_us = p9_us_since(p9_pr0);
            }
            // (4) Latent D2H sync only when the CPU pool has work (n_cpu == 0: skip entirely).
            if (n_cpu > 0) {
                const P9Clock::time_point p9_w0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                if (cudaEventSynchronize(ev_latent) != cudaSuccess) {
                    err = "NEMOCHONK: CPU-expert latent sync failed";
                    return false;
                }
                if (p9) p9_wait_h_us = p9_us_since(p9_w0);
            }
            // (5) Next-layer lookahead early when no cold batch occupies the async slot; otherwise it is submitted
            //     after the cold batch drains, just before the cold wave (pending semantics preserved).
            if (la && n_cold == 0) {
                const P9Clock::time_point p9_l0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                if (!lookahead_step(m.ordinal, ids_hoist, top_k, err)) return false;
                if (p9) p9_la_us = p9_us_since(p9_l0);
            }
            const int sp_cpu = dpb(DP_CPU_EXPERT_WAIT);
            std::chrono::steady_clock::time_point t_cpu;
            if (dp_this) t_cpu = std::chrono::steady_clock::now();
            const P9Clock::time_point p9_old0 = p9 ? P9Clock::now() : P9Clock::time_point{};
            int waves = 0;
            if (n_ready > 0) {
                cpu_pool->run_jobs_col4_vpdpwssd(jobs, n_cpu, ready_idx, n_ready, cs_w1_layout, cs_w2_layout,
                                                 h_latent_pinned, /*bf16_clamp=*/true, /*quantize_latent=*/true);
                ++waves;
            }
            if (n_cold > 0) {
                // Cold exact reads: wait for the submitted batch, fetch the RAM-hit host records, promote, submit
                // the next-layer lookahead, then run the cold wave (reusing the ready wave's latent quantisation).
                if (dp_this) t_pg = std::chrono::steady_clock::now();
                if (!pager.wait_prefetch_async(err)) return false;
                if (dp_this)
                    dp_pager_cpu_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pg).count();
                const P9Clock::time_point p9_fc0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                for (int g = 0; g < n_cold; ++g) {
                    const int c = cold_idx[g];
                    const uint8_t* hrec = nullptr;
                    if (!pager.fetch_host(m.ordinal, cpu_ids[c], &hrec, err, nullptr)) return false;
                    jobs[c].rec = hrec;
                    jobs[c].route_weight = cpu_wts[c];
                }
                if (p9) p9_fetch_us += p9_us_since(p9_fc0);
                if (vram_promote_enabled && nc_vram_promote_layer_allowed(m.ordinal, cfg.n_moe_blocks)) {
                    const P9Clock::time_point p9_pr0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                    int promoted = 0;
                    if (!pager.note_decode_layer(m.ordinal, ids_hoist, top_k, vram_promote_min_hits,
                                                 &vram_promote_budget, &promoted, err))
                        return false;
                    la_stat_promoted += (uint64_t) promoted;
                    la_stat_promoted_bytes += (uint64_t) promoted * (uint64_t) expert_layout.record_bytes;
                    if (p9) p9_promo_us = p9_us_since(p9_pr0);
                }
                if (la) {
                    const P9Clock::time_point p9_l0 = p9 ? P9Clock::now() : P9Clock::time_point{};
                    if (!lookahead_step(m.ordinal, ids_hoist, top_k, err)) return false;
                    if (p9) p9_la_us = p9_us_since(p9_l0);
                }
                cpu_pool->run_jobs_col4_vpdpwssd(jobs, n_cpu, cold_idx, n_cold, cs_w1_layout, cs_w2_layout,
                                                 h_latent_pinned, /*bf16_clamp=*/true,
                                                 /*quantize_latent=*/(n_ready == 0));
                ++waves;
            }
            if (n_cpu > 0) cpu_pool->sum_jobs_col4(n_cpu, LD, h_cpu_partial);
            const P9Clock::time_point p9_j0 = p9 ? P9Clock::now() : P9Clock::time_point{};
            std::atomic_thread_fence(std::memory_order_seq_cst);  // flush host stores before the join launch
            if (n_cpu > 0) {
                TRY_L(nc_cpu_partial_join(d_cpu_partial, routed_sum, LD, had_hot, err, stream));
                dpk(1);
            } else if (!had_hot) {
                TRY_L(nc_zero(routed_sum, LD, err, stream));
                dpk(1);
            }
            const P9Clock::time_point p9_end = p9 ? P9Clock::now() : P9Clock::time_point{};
            if (p9) p9_join_us = p9_us_since(p9_j0);
            if (dp_this)
                dp_cpu_wall_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu).count();
            dpe(sp_cpu);
            if (p9) {
                P9Layer L;
                const NcCpuPoolProf p1 = cpu_pool->prof();
                L.phase_us = std::chrono::duration<double, std::micro>(p9_end - p9_t0).count();
                L.old_wall_us = std::chrono::duration<double, std::micro>(p9_end - p9_old0).count();
                L.wait_h_us = p9_wait_h_us;
                L.wake_us = (double) (p1.wake_ns - p9_pool0.wake_ns) / 1000.0;
                L.pure_us = (double) (p1.pure_ns - p9_pool0.pure_ns) / 1000.0;
                L.nvme_us = (double) (pager.io_wait_ns() - p9_nvme0) / 1000.0;
                L.misc_us = L.phase_us - L.wait_h_us - L.wake_us - L.pure_us - L.nvme_us;
                L.pin_us = (double) (p1.pin_ns - p9_pool0.pin_ns) / 1000.0;
                L.quant_us = (double) (p1.quant_ns - p9_pool0.quant_ns) / 1000.0;
                L.barrier_us = (double) (p1.barrier_ns - p9_pool0.barrier_ns) / 1000.0;
                L.sum_us = (double) (p1.sum_ns - p9_pool0.sum_ns) / 1000.0;
                L.join_us = (double) (p1.join_ns - p9_pool0.join_ns) / 1000.0 + p9_join_us;
                L.fetch_us = p9_fetch_us;
                L.promo_us = p9_promo_us;
                L.la_us = p9_la_us;
                L.n_cpu = n_cpu;
                L.n_ready = n_ready;
                L.n_cold = n_cold;
                L.waves = waves;
                p9_add_layer(L, m.ordinal);
            }
            }
        }
        if (rk_sparse) {
            // Phase 3B.5c Task 3: wait for the sparse pre graph, gather the selected rows on the E-core pool into the
            // pinned 4-region staging buffer, issue one bulk H2D into the VRAM scratch, then launch the post graph
            // (compact sparse attention on the scratch + wo + post-mixer write/RMSNorm + shared expert).  Placed
            // after the CPU/join branch so CPU experts still overlap the GPU pre work; had_hot/join/routed_sum and
            // all pager/lookahead/promotion logic are unchanged.
            const int si = sparse_layer_of_block[(size_t) bi];
            const RamKvLayerPtrs& rl = ram_kv_layers[(size_t) si];
            const bool idx_bypass = (POS + 1) <= cfg.dsa_topk;
            const int n_sel = std::min(cfg.dsa_topk, POS + 1);
            auto rk_t0 = std::chrono::steady_clock::now();
            if (cudaEventSynchronize(ev_ram_pre) != cudaSuccess) {
                err = "NEMOCHONK: RAM-KV pre event sync failed";
                return false;
            }
            rk_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rk_t0).count();
            if (dp_this) dps();
            const int sp_rk = dpb(DP_RAM_KV);
            const int32_t* ids_src = idx_bypass ? ram_kv_iota_host.data() : h_ram_kv_sel;
            rk_t0 = std::chrono::steady_clock::now();
            ram_kv_pool->gather(rl.h_k, rl.h_v, rl.h_ksc, rl.h_vsc, ids_src, n_sel, ram_kv_geom, h_ram_kv_stage);
            rk_gather_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rk_t0).count();
            ++rk_gathers;
            rk_t0 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(d_ram_kv_scratch, h_ram_kv_stage, (size_t) ram_kv_geom.stage_bytes,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = "NEMOCHONK: RAM-KV staging H2D failed";
                return false;
            }
            rk_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rk_t0).count();
            rk_h2d_bytes += (uint64_t) ram_kv_geom.stage_bytes;
            dpk(1);
            dpe(sp_rk);
            ++rk_layers;
            const int sp_post = dpb(DP_GRAPH_SEG);
            if (!run_or_capture(lg_ram_post, mix_key((int) bi), [&]() {
                    return run_sparse_post_body(bw, (int) bi) && run_mix_tail_body(bw);
                }))
                return false;
            dpk(1);
            dpe(sp_post);
        }
    }

    // ---- lm_head: graph of wide read + RMSNorm + output GEMV; logits D2H + host argmax outside ----
    {
        const int sp_lh = dpb(DP_LMHEAD);
        if (!run_or_capture(lg_lmhead, 0u, [&]() -> bool {
                TRY_L(nc_wide_read(S0, S1, S2, H, readout_f[0], readout_f[1], readout_f[2], read_tmp, err, stream));
                TRY_L(nc_rmsnorm(read_tmp, final_norm, H, eps, h0, err, stream));
                TRY_L(nc_linear(h0, output_w, H, cfg.vocab_size, logits_dev, err, stream));
                return true;
            }))
            return false;
        dpk(1);
        const cudaError_t ce = cudaMemcpyAsync(logits_host.data(), logits_dev,
                                               (size_t) cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost,
                                               stream);
        if (ce != cudaSuccess) {
            err = std::string("NEMOCHONK: logits copy failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "NEMOCHONK: logits sync failed";
            return false;
        }
        dps();
        dpe(sp_lh);
    }
    int32_t arg = 0;
    float best = logits_host[0];
    for (int i = 1; i < cfg.vocab_size; ++i) {
        if (logits_host[(size_t) i] > best) {
            best = logits_host[(size_t) i];
            arg = i;
        }
    }
    prev_argmax = arg;
    if (dp_this) {
        cudaEventRecord(dp_tok_ev1, stream);
        cudaEventSynchronize(dp_tok_ev1);
        float tok_ms = 0.0f;
        cudaEventElapsedTime(&tok_ms, dp_tok_ev0, dp_tok_ev1);
        dp_span_ms += (double) tok_ms;
        for (size_t si = 0; si < dp_span_cursor; ++si) {
            float sms = 0.0f;
            if (cudaEventElapsedTime(&sms, dp_spans[si].ev0, dp_spans[si].ev1) == cudaSuccess) {
                dp_ms[dp_spans[si].bucket] += (double) sms;
            }
        }
        dp_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dp_t0).count();
        ++dp_tokens;
    }
    ++position_val;
    return true;
#undef TRY_L
}

// ----------------------------------------------------------------------------------------------------------------
// engine API
// ----------------------------------------------------------------------------------------------------------------

NcEngine::NcEngine() = default;
NcEngine::~NcEngine() = default;

std::unique_ptr<NcEngine> NcEngine::open(const NcOpenOptions& opts, std::string& err) {
    if (opts.model_dir.empty()) {
        err = "NEMOCHONK: no model directory";
        return nullptr;
    }
    auto impl = std::make_unique<Impl>();
    const auto t_open0 = std::chrono::steady_clock::now();
    auto open_ms = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    double t_load_ms = 0.0, t_state_ms = 0.0, t_pager_ms = 0.0, t_pool_ms = 0.0, t_la_ms = 0.0;
    if (!load_nemochonk_params(opts.model_dir + "/params.json", impl->cfg, err)) return nullptr;
    const char* bf = std::getenv("SLENDER_NC_BF16_TRUNK");
    impl->bf16_trunk = (bf != nullptr && bf[0] == '1');
    const char* cs_env = std::getenv("SLENDER_NC_CODESTRIPS_MXFP4");
    impl->use_codestrips_mxfp4 = (cs_env != nullptr && cs_env[0] == '1');
    const char* cg_env = std::getenv("SLENDER_NC_CUDA_GRAPHS");
    // M=1 decode now uses pure-CUDA coalesced warp GEMVs (no cublasGemmEx), so CUDA graphs stay enabled!
    impl->use_cuda_graphs = !(cg_env != nullptr && cg_env[0] == '0');
    const char* bp_env = std::getenv("SLENDER_NC_BATCHED_PREFILL");
    impl->use_batched_prefill = !(bp_env != nullptr && bp_env[0] == '0');
    const char* p12_env = std::getenv("SLENDER_NC_PAL12");
    impl->use_pal12 = !(p12_env != nullptr && p12_env[0] == '0');
    const char* dp_env = std::getenv("SLENDER_NC_DECODE_PROFILE");
    impl->decode_profile = (dp_env != nullptr && dp_env[0] == '1');
    // Phase 3B.5c P9 CPU-phase profiler: on with SLENDER_NC_CPU_PROF=1 or SLENDER_NC_DECODE_PROFILE=1.  Optional
    // per-layer [P9L] lines with SLENDER_NC_CPU_PROF_LAYERS=1.  Off: zero clock reads in the CPU phase.
    {
        const char* cp_env = std::getenv("SLENDER_NC_CPU_PROF");
        impl->cpu_prof = (cp_env != nullptr && cp_env[0] == '1') || impl->decode_profile;
        const char* cpl_env = std::getenv("SLENDER_NC_CPU_PROF_LAYERS");
        impl->cpu_prof_layers = (cpl_env != nullptr && cpl_env[0] == '1');
    }
    const char* mr_env = std::getenv("SLENDER_NC_MAPPED_ROUTER");
    impl->use_mapped_router = !(mr_env != nullptr && mr_env[0] == '0');
    // Phase 3A.7: one-launch fused MoE router; =0 keeps the old rmsnorm+gate+top-k+down sequence for A/B.
    const char* fr_env = std::getenv("SLENDER_NC_FUSED_ROUTER");
    impl->use_fused_router = !(fr_env != nullptr && fr_env[0] == '0');
    const char* fg_env = std::getenv("SLENDER_NC_FULL_GRAPH");
    impl->use_full_graph = !(fg_env != nullptr && fg_env[0] == '0');
    const char* fm_env = std::getenv("SLENDER_NC_FUSED_MISC");
    impl->use_fused_misc = !(fm_env != nullptr && fm_env[0] == '0');
    const char* ib_env = std::getenv("SLENDER_NC_IDX_BYPASS");
    impl->use_idx_bypass = !(ib_env != nullptr && ib_env[0] == '0');
    // NC-4: lossless CPU-expert path (default ON when the pager runs with a RAM cache) and d=+1 cold-only
    // lookahead (K=10 default, 0 disables; P4 pruned K>=16, so the env is clamped to <= 12 for A/B only).
    const char* ce_env = std::getenv("SLENDER_NC_CPU_EXPERTS");
    impl->cpu_experts_requested = !(ce_env != nullptr && ce_env[0] == '0');
    {
        // Phase 3B.5c: CPU-expert wave split (default ON; =0 restores the legacy prefetch-all single-wave order).
        const char* ws_env = std::getenv("SLENDER_NC_CPU_WAVE_SPLIT");
        impl->use_wave_split = !(ws_env != nullptr && ws_env[0] == '0');
    }
    {
        int k = 10;
        const char* lk_env = std::getenv("SLENDER_NC_LOOKAHEAD_K");
        if (lk_env != nullptr && lk_env[0] != '\0') {
            k = std::atoi(lk_env);
            if (k < 0) k = 0;
            if (k > 12) k = 12;
        }
        impl->lookahead_k = k;
        // 3B.5b confidence gate: low-confidence cold guesses are skipped.  Default: margin gate 0.02 below top-1
        // (sweep on 32K fixed-token A/B: 32K -> ~15 MB/tok cold reads, ~4.6 MB/tok over-fetch, 87% of predictions
        // used; ungated K=10 was ~149 MB/tok cold reads / ~101 MB/tok over-fetch).  An explicit env value (0
        // included) overrides the defaults; <= 0 disables that gate.
        impl->lookahead_min_score = 0.0f;
        if (const char* ms = std::getenv("SLENDER_NC_LOOKAHEAD_MIN_SCORE"); ms != nullptr && ms[0] != '\0') {
            const double v = std::atof(ms);
            impl->lookahead_min_score = v > 0.0 ? (float) v : 0.0f;
        }
        impl->lookahead_margin = 0.02f;
        if (const char* mg = std::getenv("SLENDER_NC_LOOKAHEAD_MARGIN"); mg != nullptr && mg[0] != '\0') {
            const double v = std::atof(mg);
            impl->lookahead_margin = v > 0.0 ? (float) v : 0.0f;
        }
    }
    {
        // 3B.5b Task 2: async decode VRAM promotion (default ON; =0 opts out for clean A/B).
        const char* vp = std::getenv("SLENDER_NC_VRAM_PROMOTE");
        impl->vram_promote_enabled = !(vp != nullptr && vp[0] == '0');
        // Phase 3B.5c A/B (3 interleaved reps each, 95B auto slots): MIN_HITS=3 raises 4K fixed decode-64 hits
        // 67.2% -> 70.8% (+3.6 pp, meets the 70% target) and 32K fixed 73.4% -> 74.1% (+0.7 pp, mean 41.15 vs
        // 42.86 ms, median 39.51 vs 44.12), and the 32K normal low-hit stream 19.6% -> 20.3% (NVMe 1731 vs 1709,
        // cold 9.46 vs 9.27 MB/tok) at ~+2 ms mean on that stream; 4K fixed costs ~+1.6 ms mean.  Promotion count
        // drops (4K fixed 184 vs 189; 32K fixed 176 vs 189; 32K normal 90 vs 93) because the promoted set is hotter.
        // Default changed to 3 after that A/B; SLENDER_NC_VRAM_PROMOTE_MIN_HITS=2 restores the old default.
        impl->vram_promote_min_hits = 3;
        if (const char* mh = std::getenv("SLENDER_NC_VRAM_PROMOTE_MIN_HITS"); mh != nullptr && mh[0] != '\0') {
            const int v = std::atoi(mh);
            if (v >= 1) impl->vram_promote_min_hits = v;
        }
        impl->vram_promote_max_per_tok = 3;
        if (const char* mp = std::getenv("SLENDER_NC_VRAM_PROMOTE_MAX_PER_TOK"); mp != nullptr && mp[0] != '\0') {
            const int v = std::atoi(mp);
            if (v >= 0) impl->vram_promote_max_per_tok = v;
        }
        // 3B.5b Task 3: local multi-segment CUDA graphs (default ON; =0 opts out for clean A/B).
        const char* lge = std::getenv("SLENDER_NC_LOCAL_GRAPHS");
        impl->use_local_graphs = !(lge != nullptr && lge[0] == '0');
        // PROFILE=1 measures the ungraphed kernel-level stage table (no graph capture, so every stage has an event);
        // SLENDER_NC_PROFILE_GRAPHS=1 keeps the local graphs on under PROFILE with segment-level attribution.
        const char* pge = std::getenv("SLENDER_NC_PROFILE_GRAPHS");
        impl->profile_graphs = (pge != nullptr && pge[0] == '1');
    }
    {
        const cudaError_t se = cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
        if (se != cudaSuccess) {
            err = std::string("NEMOCHONK: cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(se);
            return nullptr;
        }
    }
    // OOM-safe auto default resolved BEFORE load_weights (before `tok_embeddings` is uploaded): explicit
    // --host-embed/--no-host-embed, else explicit SLENDER_NC_HOST_EMBED, else free VRAM < 10.5 GiB -> host RAM.
    // It only changes where the BF16 embedding table lives; the forward math and outputs are identical either way.
    resolve_host_embed(opts.host_embed, impl->host_embed);
    // Phase 3B.5a: resolve the PAL12 sidecar cache path before load_weights.  SLENDER_NC_PAL12_CACHE=0 disables it;
    // an explicit path (a file, or a directory that holds nc_pal12_cache.bin) overrides the default beside the bank.
    {
        bool enabled = impl->use_pal12;
        std::string path;
        const char* pc = std::getenv("SLENDER_NC_PAL12_CACHE");
        std::error_code ec;
        if (pc != nullptr && std::strcmp(pc, "0") == 0) {
            enabled = false;
        } else if (pc != nullptr && pc[0] != '\0') {
            if (std::filesystem::is_directory(pc, ec)) {
                path = (std::filesystem::path(pc) / "nc_pal12_cache.bin").string();
            } else {
                path = pc;
            }
        } else {
            const std::filesystem::path bank_path(resolve_bank_path(opts));
            std::filesystem::path dir = bank_path.parent_path();
            if (dir.empty()) dir = ".";
            path = (dir / "nc_pal12_cache.bin").string();
        }
        impl->pal12_cache_enabled = enabled && !path.empty();
        impl->pal12_cache_path = path;
    }
    // Phase 3B.5c Task 3: resolve SLENDER_NC_RAM_KV (pinned-RAM FP8 KV for the sparse layers) before alloc_state, so
    // the KV arena / prefill mirror are allocated there and the auto VRAM-slot formula can add the mirror bytes back.
    // Auto ON iff the effective max context > 36,864 (4K / `--ctx 36864` runs stay on VRAM KV); `=1` forces ON, `=0`
    // forces OFF; an invalid value warns and falls back to auto.  The synth 2x32 geometry and the tensor-dump path
    // force OFF (the dump reference path keeps the full VRAM KV).  The effective capacity formula matches alloc_state.
    {
        int64_t cap = opts.max_context > 0 ? (int64_t) opts.max_context
                                           : (int64_t) std::min(impl->cfg.max_position_embeddings, 8192);
        if (cap > impl->cfg.max_position_embeddings) cap = impl->cfg.max_position_embeddings;
        if (cap < 0) cap = 0;
        impl->ram_kv_effective_ctx = cap;
        std::vector<int> sparse_blocks;
        for (const BlockDesc& bd : impl->cfg.blocks) {
            if (bd.mixer == MixerKind::SparseMqa && bd.index >= 0 &&
                bd.index < (int) impl->cfg.blocks.size())
                sparse_blocks.push_back(bd.index);
        }
        std::sort(sparse_blocks.begin(), sparse_blocks.end());
        sparse_blocks.erase(std::unique(sparse_blocks.begin(), sparse_blocks.end()), sparse_blocks.end());
        impl->sparse_blocks = sparse_blocks;
        impl->sparse_layer_of_block.assign(impl->cfg.blocks.size(), -1);
        for (size_t s = 0; s < sparse_blocks.size(); ++s)
            impl->sparse_layer_of_block[(size_t) sparse_blocks[s]] = (int) s;
        const int n_sparse = (int) sparse_blocks.size();
        const bool geo_ok = cap > 0 && n_sparse > 0 && impl->cfg.num_q_heads == 16 && impl->cfg.head_dim == 256 &&
                            impl->cfg.kv_block_size() == 128 && impl->cfg.dsa_topk == 2048 &&
                            impl->cfg.dsa_head_dim > 0 && impl->cfg.n_moe_blocks > 0;
        const char* dump_env = std::getenv("SLENDER_NC_DUMP_TENSORS");
        const bool dump_requested = (dump_env != nullptr && dump_env[0] != '\0');
        const char* rk_env = std::getenv("SLENDER_NC_RAM_KV");
        const NcRamKvPolicy pol = nc_ram_kv_policy(rk_env, cap, geo_ok && !dump_requested);
        impl->ram_kv_geometry_ok = geo_ok;
        impl->ram_kv_forced = pol.forced;
        impl->ram_kv_auto_on = pol.auto_on;
        impl->ram_kv_enabled = pol.enabled;
        if (pol.invalid_env) {
            std::fprintf(stderr,
                         "nemochonk: NC-RAMKV: invalid SLENDER_NC_RAM_KV='%s' (expected 1 or 0); treating as auto "
                         "(%s; effective ctx %lld)\n",
                         rk_env, pol.auto_on ? "ON" : "OFF", (long long) cap);
        }
        if (impl->ram_kv_enabled) {
            impl->ram_kv_n_sparse = n_sparse;
            impl->ram_kv_geom = nc_ram_kv_geometry(cap, n_sparse, impl->cfg.head_dim, impl->cfg.kv_block_size(),
                                                   impl->cfg.dsa_head_dim, impl->cfg.dsa_topk);
        } else {
            const char* why = "auto: effective ctx <= 36864";
            if (pol.explicit_off) {
                why = "explicit SLENDER_NC_RAM_KV=0";
            } else if (!geo_ok) {
                why = "geometry not supported (needs 16 heads x 256, kv_block 128, dsa_topk 2048, sparse blocks)";
            } else if (dump_requested) {
                why = "tensor dump path keeps VRAM KV";
            }
            std::fprintf(stderr, "nemochonk: NC-RAMKV: OFF (%s; effective ctx %lld; auto threshold > %lld; %s)\n",
                         why, (long long) cap, (long long) kNcRamKvAutoMinContext,
                         pol.forced ? "SLENDER_NC_RAM_KV=1 forced but gated off" : "no override");
        }
    }
    // load_weights() scopes the mmapped checkpoint to itself, so the 4 shard views are unmapped as soon as the trunk
    // upload + host-embed copy finish — before the pager allocates the RAM cache and before inference begins.
    impl->open_pre_ms = open_ms(t_open0);
    if (!impl->load_weights(opts.model_dir, err)) return nullptr;
    t_load_ms = open_ms(t_open0);

    if (!impl->alloc_state(opts.max_context, err)) return nullptr;
    t_state_ms = open_ms(t_open0);
    impl->gdp_graphs.assign(impl->blocks.size(), nullptr);
    impl->ffn_graphs.assign(impl->blocks.size(), nullptr);

    if (impl->cfg.n_moe_blocks > 0) {
        impl->expert_layout = make_expert_layout(impl->cfg);
        // Bank paths: explicit --ssd/--bank (and --ssd2/--bank2), else SLENDER_NC_BANK (and SLENDER_NC_BANK2), else
        // <model_dir>/nc_experts.bank (single drive).  An empty bank2 means one drive; it is never guessed.
        std::string bank = resolve_bank_path(opts);
        std::string bank2 = opts.bank_path2;
        if (bank2.empty()) {
            const char* env_bank2 = std::getenv("SLENDER_NC_BANK2");
            if (env_bank2 != nullptr && env_bank2[0] != '\0') bank2 = env_bank2;
        }
        // Bank layout: explicit --bank-layout raw|col4, else SLENDER_NC_BANK_LAYOUT, else <bank>.meta sidecar, else raw.
        if (opts.bank_layout == 1) {
            impl->bank_is_col4 = true;
        } else if (opts.bank_layout == 0) {
            impl->bank_is_col4 = false;
        } else {
            const char* env_layout = std::getenv("SLENDER_NC_BANK_LAYOUT");
            if (env_layout != nullptr && std::strcmp(env_layout, "col4") == 0) {
                impl->bank_is_col4 = true;
            } else if (env_layout != nullptr && std::strcmp(env_layout, "raw") == 0) {
                impl->bank_is_col4 = false;
            } else {
                ExpertBankLayout meta_layout = ExpertBankLayout::Raw;
                if (read_expert_bank_meta_layout(bank, meta_layout)) {
                    impl->bank_is_col4 = (meta_layout == ExpertBankLayout::Col4);
                }
            }
        }
        // RAM cache budget: explicit --ram-cache-gib/--ram, else SLENDER_NC_RAM_CACHE_GIB, else auto-sized from
        // available host RAM (see resolve_ram_cache_gib).  Never overrides an explicit flag or env value.  The
        // auto rule subtracts the extra pinned RAM-KV bytes (outside the 10 GiB expert cache) when RAM KV is on.
        double gib = 0.0;
        const double extra_pinned = impl->ram_kv_enabled ? (double) impl->ram_kv_geom.pinned_total_bytes : 0.0;
        if (!resolve_ram_cache_gib(opts.ram_cache_gib, extra_pinned, gib, err)) return nullptr;
        const double bytes = gib * 1024.0 * 1024.0 * 1024.0;
        const size_t ram_bytes = bytes >= (double) std::numeric_limits<size_t>::max()
                                     ? std::numeric_limits<size_t>::max()
                                     : (size_t) bytes;
        // VRAM cache slots: explicit --vram-slots (1..14336), else --vram-cache-gib / SLENDER_NC_VRAM_CACHE_GIB
        // (0 = auto from post-alloc_state free VRAM minus 0.75 GiB reserve), else SLENDER_NC_VRAM_SLOTS (1..14336),
        // else 32.
        const int max_slots = std::max(1, impl->cfg.n_moe_blocks * impl->cfg.num_experts);
        int vram_slots = 32;
        double vram_cache_gib = opts.vram_cache_gib;
        if (vram_cache_gib < 0.0) {
            const char* env_vg = std::getenv("SLENDER_NC_VRAM_CACHE_GIB");
            if (env_vg != nullptr && env_vg[0] != '\0') {
                if (!parse_env_double("SLENDER_NC_VRAM_CACHE_GIB", -1.0, vram_cache_gib, err)) return nullptr;
            }
        }
        if (opts.vram_slots > 0) {
            vram_slots = std::min(max_slots, std::max(1, opts.vram_slots));
        } else if (vram_cache_gib >= 0.0) {
            size_t budget_bytes = 0;
            if (vram_cache_gib == 0.0) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    const size_t reserve = (size_t) (0.75 * 1024.0 * 1024.0 * 1024.0);
                    budget_bytes = (free_b > reserve) ? (free_b - reserve) : 0;
                    // Phase 3B.5c Task 3: RAM-KV auto-slot budget.  The prefill mirror is carved from the reserved
                    // tail of this same slot block (not extra VRAM) and released to the cache at the first decode
                    // finalize, so the long-context budget is just (free VRAM - 0.75 GiB) with the RAM-KV-only
                    // scratch + static iota (~1.04 MiB) added back: ~1,251 slots (vs ~1,056 with native VRAM KV).
                    // At short ctx (<= 36,864) the removed native main KV is subtracted as well, so the slot count
                    // equals RAM_KV=0 exactly (4K/32K parity: 1,292/1,237 -> same seed set and execution path).
                    if (impl->ram_kv_enabled) {
                        const int64_t adj = nc_ram_kv_slot_budget_adjust_bytes(
                            impl->ram_kv_geom, impl->ram_kv_enabled, impl->ram_kv_effective_ctx);
                        const bool long_ctx = impl->ram_kv_effective_ctx > kNcRamKvAutoMinContext;
                        if (adj > 0) {
                            budget_bytes += (size_t) adj;
                        } else if (adj < 0) {
                            const size_t sub = (size_t) (-adj);
                            budget_bytes = (budget_bytes > sub) ? (budget_bytes - sub) : 0;
                        }
                        std::fprintf(stderr,
                                     "nemochonk: NC-RAMKV: auto VRAM slot budget adjust %+.2f MiB (scratch+iota "
                                     "%.2f MiB added back%s; effective ctx %lld; mirror %.2f MiB carved from the reserved "
                                     "slot tail, not extra VRAM)\n",
                                     (double) adj / (1024.0 * 1024.0),
                                     (double) (impl->ram_kv_geom.stage_bytes + impl->ram_kv_geom.sel_bytes) /
                                         (1024.0 * 1024.0),
                                     long_ctx ? "" : " - native main KV so slots equal RAM_KV=0",
                                     (long long) impl->ram_kv_effective_ctx,
                                     (double) impl->ram_kv_geom.mirror_bytes / (1024.0 * 1024.0));
                    }
                }
            } else {
                budget_bytes = (size_t) (vram_cache_gib * 1024.0 * 1024.0 * 1024.0);
            }
            const size_t rec_b = (size_t) impl->expert_layout.record_bytes;
            const size_t auto_slots = (rec_b > 0) ? (budget_bytes / rec_b) : 0;
            vram_slots = std::max(1, (int) std::min<size_t>((size_t) max_slots, auto_slots > 0 ? auto_slots : 32));
        } else {
            double slots_d = 32.0;
            if (!parse_env_double("SLENDER_NC_VRAM_SLOTS", 32.0, slots_d, err)) return nullptr;
            vram_slots = std::max(1, (int) std::min((double) max_slots, slots_d));
        }
        if (!impl->pager.open(bank, bank2, impl->expert_layout, impl->cfg.n_moe_blocks, ram_bytes, vram_slots, err)) {
            if (err.rfind("NEMOCHONK pager: primary bank open failed", 0) == 0 ||
                err.rfind("NEMOCHONK pager: bank size mismatch", 0) == 0) {
                const std::string out_bank = opts.model_dir + "/nc_experts.bank";
                err += "\n  hint: build the primary expert bank with: nc_pack_bank <model_dir> <out_bank>\n"
                       "        e.g. nc_pack_bank \"" +
                       opts.model_dir + "\" \"" + out_bank +
                       "\"\n"
                       "        or point the engine at an existing bank with --ssd <path> (alias --bank) or "
                       "SLENDER_NC_BANK=<path>; for two drives pass --ssd2 <path> (alias --bank2) or "
                       "SLENDER_NC_BANK2=<path> with a full copy of the bank";
            }
            return nullptr;
        }
        t_pager_ms = open_ms(t_open0);
        // Phase 3B.5c P9: enable the pager's NVMe-wait accumulator only when the CPU profiler is on (zero cost off).
        impl->pager.set_io_timing(impl->cpu_prof);
        // Phase 3A.7: all-VRAM zero-sync expert mode now also covers raw banks (local synth full-graph);
        // real 95B uses col4 and is unchanged. Raw all-VRAM is skipped when CodeStrips MXFP4 is enabled
        // (that opt-in path expects the host-record flow), and can be disabled with SLENDER_NC_RAW_ALLVRAM=0
        // to restore the old scalar host-id raw path (A/B and parity bisection).
        const char* ra_env = std::getenv("SLENDER_NC_RAW_ALLVRAM");
        const bool raw_allvram = !(ra_env != nullptr && ra_env[0] == '0');
        const bool allow_all_vram =
            impl->bank_is_col4 || (raw_allvram && !impl->use_codestrips_mxfp4);
        if (allow_all_vram && impl->pager.all_vram_resident() && impl->cfg.top_k <= kNcMoeM1MaxK) {
            if (!impl->pager.preload_all_to_vram(err, impl->stream)) return nullptr;
            impl->all_vram_preloaded = true;
            std::fprintf(stderr, "nemochonk: full-VRAM zero-sync expert mode ON (%d slots, fixed slot==record)\n",
                         impl->pager.vram_slots());
        }
        if (bank2.empty()) {
            std::fprintf(stderr, "nemochonk: expert bank: %s (single drive, layout=%s)\n", bank.c_str(),
                         impl->bank_is_col4 ? "col4" : "raw");
        } else {
            std::fprintf(stderr,
                         "nemochonk: expert banks: drive 0 %s (even expert ids), drive 1 %s (odd expert ids); "
                         "layout=%s; reads split by expert_id & 1\n",
                         bank.c_str(), bank2.c_str(), impl->bank_is_col4 ? "col4" : "raw");
        }
        // NC-4: initialize the lossless CPU-expert pool and/or the d=+1 lookahead host tables (only when the pager is
        // actually used; the all-VRAM path and top_k > 10 stay GPU-only).
        if (!impl->all_vram_preloaded && impl->cfg.top_k <= kNcMoeM1MaxK && impl->cfg.n_moe_blocks > 0) {
            const int H = impl->cfg.hidden_size;
            const int E = impl->cfg.num_experts;
            const int LD = impl->cfg.expert_latent_dim;
            const bool want_cpu =
                impl->cpu_experts_requested && impl->bank_is_col4 && impl->pager.ram_slots() > 0;
            // Lookahead is wired to the CPU-expert path: there are no in-flight weight H2D copies whose pinned RAM
            // source slots a speculative eviction could race.  With CPU_EXPERTS=0 lookahead stays off (the GPU path
            // already overlaps its exact prefetch behind the mixer/shared work).
            const bool want_la = impl->lookahead_k > 0 && impl->cfg.n_moe_blocks > 1 && want_cpu;
            if (impl->lookahead_k > 0 && !want_cpu) {
                std::fprintf(stderr, "nemochonk: NC-4 lookahead OFF (CPU experts off; lookahead rides the CPU-expert path)\n");
            }
            if (want_cpu) {
                if (cudaHostAlloc(reinterpret_cast<void**>(&impl->h_latent_pinned), (size_t) LD * sizeof(float),
                                  cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(reinterpret_cast<void**>(&impl->h_cpu_partial), (size_t) LD * sizeof(float),
                                  cudaHostAllocMapped) != cudaSuccess ||
                    cudaEventCreateWithFlags(&impl->ev_latent, cudaEventDisableTiming) != cudaSuccess) {
                    err = "NEMOCHONK: NC-4 CPU-expert pinned staging allocation failed";
                    return nullptr;
                }
                if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl->d_cpu_partial), impl->h_cpu_partial, 0) !=
                    cudaSuccess) {
                    err = "NEMOCHONK: NC-4 mapped pinned device alias failed";
                    return nullptr;
                }
                // Phase 3B.5c pool configuration: thread count, bounded spin/park, small-batch thread policy.
                // SLENDER_NC_CPU_THREADS=0 (default) = all P-core logical CPUs primary-first; SLENDER_NC_CPU_SPIN_US
                // (default 3000; 0 = park immediately); SLENDER_NC_CPU_SMALL_BATCH_THREADS (default 0 = off) with
                // SLENDER_NC_CPU_SMALL_BATCH_MAX (default 3 CPU jobs); pin the main thread once at open.
                NcCpuExpertPool::Options po;
                po.prof = impl->cpu_prof;
                if (const char* v = std::getenv("SLENDER_NC_CPU_THREADS"); v != nullptr && v[0] != '\0')
                    po.num_threads = std::atoi(v);
                if (const char* v = std::getenv("SLENDER_NC_CPU_SPIN_US"); v != nullptr && v[0] != '\0')
                    po.spin_us = std::atoi(v);
                if (const char* v = std::getenv("SLENDER_NC_CPU_SMALL_BATCH_THREADS"); v != nullptr && v[0] != '\0')
                    po.small_batch_threads = std::atoi(v);
                if (const char* v = std::getenv("SLENDER_NC_CPU_SMALL_BATCH_MAX"); v != nullptr && v[0] != '\0')
                    po.small_batch_max = std::atoi(v);
                impl->cpu_pool = std::make_unique<NcCpuExpertPool>(po);
                impl->cpu_pool->pin_main();  // pin once at open; restored by the pool destructor
                std::fprintf(stderr,
                             "nemochonk: NC-4 CPU pool: cpu_threads=%d spin_us=%d small_batch_threads=%d "
                             "small_batch_max=%d wave_split=%d pin=open\n",
                             impl->cpu_pool->num_threads(), po.spin_us >= 0 ? po.spin_us : 3000,
                             po.small_batch_threads >= 0 ? po.small_batch_threads : 0,
                             po.small_batch_max >= 0 ? po.small_batch_max : 3, impl->use_wave_split ? 1 : 0);
                impl->cpu_experts_live = true;
                std::fprintf(stderr,
                             "nemochonk: NC-4 CPU experts ON: %d P-core threads (%s), %zu pinned RAM slots; non-VRAM "
                             "routed experts execute on host (zero weight H2D)\n",
                             impl->cpu_pool->num_threads(),
                             impl->cpu_pool->avx_vnni() ? "AVX-VNNI vpdpwssd" : "AVX2 exact fallback",
                             impl->pager.ram_slots());
            } else if (impl->cpu_experts_requested) {
                std::fprintf(stderr, "nemochonk: NC-4 CPU experts OFF (%s)\n",
                             !impl->bank_is_col4 ? "bank is not Col4Interleaved"
                                                 : "no pinned RAM cache (--ram-cache-gib 0)");
            }
            t_pool_ms = open_ms(t_open0);
            if (want_la) {
                // Phase 3B.5b: the predictor runs on the GPU against the resident W_router tables; no host gate/norm
                // copies and no 36 KB/token h_sc D2H.  Only the <= K predicted ids and K+1 confidence scores are
                // published to non-WC mapped pinned memory for the host-side gate + async prefetch submit.
                impl->moe_block_by_ord.assign((size_t) impl->cfg.n_moe_blocks, -1);
                for (size_t bi = 0; bi < impl->blocks.size(); ++bi) {
                    const BlockW& bw = impl->blocks[bi];
                    if (bw.ffn == FfnKind::Moe && bw.moe.ordinal >= 0 && bw.moe.ordinal < impl->cfg.n_moe_blocks)
                        impl->moe_block_by_ord[(size_t) bw.moe.ordinal] = (int) bi;
                }
                bool complete = true;
                for (const int bi : impl->moe_block_by_ord) {
                    if (bi < 0) {
                        complete = false;
                        break;
                    }
                    const MoeW& tm = impl->blocks[(size_t) bi].moe;
                    if (tm.gate == nullptr || tm.shortcut_norm == nullptr || tm.biases_dev == nullptr) complete = false;
                }
                if (complete) {
                    const size_t n_la = (size_t) impl->cfg.n_moe_blocks;
                    int32_t* hids = nullptr;
                    float* hscores = nullptr;
                    bool ok = cudaHostAlloc(reinterpret_cast<void**>(&hids), n_la * 64 * sizeof(int32_t),
                                            cudaHostAllocMapped) == cudaSuccess;
                    if (ok)
                        ok = cudaHostAlloc(reinterpret_cast<void**>(&hscores), n_la * 65 * sizeof(float),
                                           cudaHostAllocMapped) == cudaSuccess;
                    if (ok) ok = cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl->d_la_ids), hids, 0) == cudaSuccess;
                    if (ok)
                        ok = cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl->d_la_scores), hscores, 0) == cudaSuccess;
                    void* psc = nullptr;
                    void* ptk = nullptr;
                    if (ok) ok = cudaMalloc(&psc, (size_t) E * sizeof(float)) == cudaSuccess;
                    if (ok) ok = cudaMalloc(&ptk, sizeof(uint32_t)) == cudaSuccess;
                    if (ok) ok = cudaMemset(ptk, 0, sizeof(uint32_t)) == cudaSuccess;
                    if (!ok) {
                        if (hids) cudaFreeHost(hids);
                        if (hscores) cudaFreeHost(hscores);
                        if (psc) cudaFree(psc);
                        if (ptk) cudaFree(ptk);
                        impl->d_la_ids = nullptr;
                        impl->d_la_scores = nullptr;
                        std::fprintf(stderr, "nemochonk: NC-4 lookahead OFF (GPU lookahead buffers allocation failed)\n");
                    } else {
                        std::memset(hids, 0, n_la * 64 * sizeof(int32_t));
                        std::memset(hscores, 0, n_la * 65 * sizeof(float));
                        impl->h_la_ids = hids;
                        impl->h_la_scores = hscores;
                        impl->allocs.push_back(psc);
                        impl->allocs.push_back(ptk);
                        impl->la_score_scratch = static_cast<float*>(psc);
                        impl->la_ticket = static_cast<uint32_t*>(ptk);
                        impl->la_pred_ids.assign(n_la * 64, 0);
                        impl->la_pred_cold.assign(n_la * 64, 0u);
                        impl->la_pred_n.assign(n_la, 0);
                        impl->lookahead_live = true;
                        std::fprintf(stderr,
                                     "nemochonk: NC-4 lookahead ON (GPU): d=+1 K=%d zero-shot next-router on W_router, "
                                     "min_score=%.3f margin=%.3f (%.1f KiB mapped output)\n",
                                     impl->lookahead_k, impl->lookahead_min_score, impl->lookahead_margin,
                                     (double) (n_la * (64 * 4 + 65 * 4)) / 1024.0);
                    }
                } else {
                    std::fprintf(stderr, "nemochonk: NC-4 lookahead OFF (incomplete MoE gate/norm tables)\n");
                }
            }
            t_la_ms = open_ms(t_open0);
        }
    }
    // Phase 3B.5a: prefill-guided domain-warm seeding is active for the streamed col4 pager with a pinned RAM cache
    // (the all-VRAM synth mode already preloads every record).  SLENDER_NC_PREFILL_VRAM_SEED=0 opts out for clean A/B.
    {
        const char* sv = std::getenv("SLENDER_NC_PREFILL_VRAM_SEED");
        const bool want = !(sv != nullptr && sv[0] == '0');
        impl->prefill_seed_enabled = want && !impl->all_vram_preloaded && impl->bank_is_col4 &&
                                     impl->pager.is_open() && impl->pager.ram_slots() > 0 &&
                                     impl->cfg.n_moe_blocks > 0 && impl->cfg.num_experts > 0;
        if (impl->prefill_seed_enabled) {
            impl->prefill_expert_counts.assign((size_t) impl->cfg.n_moe_blocks * (size_t) impl->cfg.num_experts, 0u);
            impl->decode_expert_counts.assign((size_t) impl->cfg.n_moe_blocks * (size_t) impl->cfg.num_experts, 0u);
            impl->recent_expert_counts.assign((size_t) impl->cfg.n_moe_blocks * (size_t) impl->cfg.num_experts, 0u);
            impl->prefill_tokens_counted = 0;
            impl->decode_requests = 0;
            impl->decode_vram_hits_base = 0;
            impl->seed_recent_w = 1;
            if (const char* rec_env = std::getenv("SLENDER_NC_SEED_RECENT")) {
                impl->seed_recent = std::atoi(rec_env);
                if (impl->seed_recent < 0) impl->seed_recent = 0;
            }
            if (const char* rw_env = std::getenv("SLENDER_NC_SEED_RECENT_W")) {
                impl->seed_recent_w = std::atoi(rw_env);
                if (impl->seed_recent_w < 0) impl->seed_recent_w = 0;
            }
            impl->prefill_counts_dirty = false;
            impl->prefill_seeded = false;
            std::fprintf(stderr,
                         "nemochonk: prefill VRAM seed ON: top-%d VRAM slots + per-layer RAM retention "
                         "(SLENDER_NC_PREFILL_VRAM_SEED=0 disables)\n",
                         impl->pager.vram_slots());
        } else {
            std::fprintf(stderr, "nemochonk: prefill VRAM seed OFF\n");
        }
    }
    {
        const double total = open_ms(t_open0);
        std::fprintf(stderr,
                     "nemochonk: open %.1f ms (pre %.1f, ck_open %.1f, load_body %.1f, alloc_state %.1f, "
                     "pager_open %.1f, cpu_pool %.1f, lookahead %.1f, misc %.1f)\n",
                     total, impl->open_pre_ms, impl->ld_ck_open_ms, t_load_ms - impl->open_pre_ms - impl->ld_ck_open_ms,
                     t_state_ms - t_load_ms, t_pager_ms - t_state_ms,
                     t_pool_ms > 0.0 ? t_pool_ms - t_pager_ms : 0.0, t_la_ms > 0.0 ? t_la_ms - t_pool_ms : 0.0,
                     total - (t_la_ms > 0.0 ? t_la_ms : t_pager_ms));
    }
    impl->dump.open_from_env();
    if (impl->dump.fail_if(err)) return nullptr;

    auto engine = std::unique_ptr<NcEngine>(new NcEngine());
    engine->impl_ = std::move(impl);
    return engine;
}

int NcEngine::vocab() const { return impl_ ? impl_->cfg.vocab_size : 0; }
int NcEngine::eos_id() const { return impl_ ? impl_->cfg.eos_id : 2; }
int64_t NcEngine::capacity() const { return impl_ ? impl_->capacity_val : 0; }
int64_t NcEngine::position() const { return impl_ ? impl_->position_val : 0; }
bool NcEngine::bf16_trunk() const { return impl_ && impl_->bf16_trunk; }
int32_t NcEngine::last_argmax() const { return impl_ ? impl_->prev_argmax : 0; }
const float* NcEngine::last_logits() const {
    return impl_ ? impl_->logits_host.data() : nullptr;
}
bool NcEngine::forward_token(int32_t tok, std::string& err) {
    if (!impl_) {
        err = "NEMOCHONK: engine not open";
        return false;
    }
    return impl_->forward(tok, err);
}
bool NcEngine::Impl::forward_chunk_batched(const int32_t* toks, int C, std::string& err) {
    if (C <= 0) return true;
    if (position_val + C > capacity_val) {
        err = "NEMOCHONK: context capacity exceeded in forward_chunk_batched";
        return false;
    }
    const int H = cfg.hidden_size;
    const int E = cfg.num_experts;
    const int TK = cfg.top_k;
    const int LH = cfg.expert_latent_dim;
    const int EH = cfg.expert_hidden_dim;
    const float eps = cfg.norm_eps;
    const float dsa_eps = cfg.dsa_norm_eps;
    const int heads = cfg.gdp_heads;
    const int Hh = cfg.gdp_householder;
    const int qk = cfg.gdp_qk_head_dim;
    const int vd = cfg.gdp_v_head_dim;
    const int kv_block = cfg.kv_block_size();
    const int base_pos = (int) position_val;
    // Phase 3B.5c Task 3: batched prefill reads/writes the sparse-layer KV in the VRAM mirror (the existing
    // nc_kv_quant_store_batched / nc_sparse_attn_batched kernels are unchanged).  The mirror is held across all
    // prompt chunks and is copied D2H + freed at the first decode forward().  A new batched prefill after a decode
    // phase re-allocates the mirror lazily.
    if (ram_kv_enabled) {
        if (!ensure_ram_kv_mirror(err)) return false;
        ram_kv_mirror_dirty = true;
    }
    // Phase 3B.5a: a new prompt restarts the prefill frequency totals; a continuation chunk keeps accumulating.
    // Any retained RAM marks from an earlier chunk are released here so this chunk's streaming has the full cache,
    // and are re-established per layer from the cumulative counts.
    if (prefill_seed_enabled) {
        if (base_pos == 0) {
            std::fill(prefill_expert_counts.begin(), prefill_expert_counts.end(), 0u);
            std::fill(recent_expert_counts.begin(), recent_expert_counts.end(), 0u);
            prefill_tokens_counted = 0;
            prefill_counts_dirty = false;
            prefill_seeded = false;
            prefill_borrowed_tail = false;
        }
        prefill_tokens_counted += (uint64_t) C;
        pager.clear_ram_retained();
    }
    const char* prof_env = std::getenv("SLENDER_NC_PROFILE");
    const bool do_prof = (prof_env != nullptr && prof_env[0] == '1');
    double t_gdp = 0.0, t_attn = 0.0, t_dense = 0.0, t_moe_pref = 0.0, t_moe_comp = 0.0, t_lmhead = 0.0;
    double t_gdp_unp = 0.0, t_gdp_gemm = 0.0, t_gdp_rec = 0.0;
    double t_attn_proj = 0.0, t_attn_idx = 0.0, t_attn_topk = 0.0, t_attn_sp = 0.0;
    double t_moe_fetch = 0.0, t_moe_gemm = 0.0, t_moe_shared = 0.0;
    auto prof_stamp = [&]() {
        if (do_prof) cudaStreamSynchronize(stream);
        return std::chrono::steady_clock::now();
    };
    auto prof_add = [](double& acc, std::chrono::steady_clock::time_point t0,
                       std::chrono::steady_clock::time_point t1) {
        acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    const int q_dim = heads * qk;
    const int k_dim = heads * Hh * qk;
    const int v_dim = heads * Hh * vd;
    const int conv_dim = q_dim + k_dim + v_dim;
    const int g_out_dim = heads * vd;
    const int sq_dim = cfg.num_q_heads * cfg.head_dim;

    struct BorrowGuard {
        NcExpertPager* p = nullptr;
        PrefillArena* ar = nullptr;
        bool active = false;
        ~BorrowGuard() {
            if (p) p->set_streaming_no_d2h(false);
            if (active) {
                if (ar) ar->release();
                if (p) p->restore_tail_vram();
            }
        }
    } borrow_guard;
    borrow_guard.p = &pager;
    borrow_guard.ar = &prefill_arena;
    pager.set_streaming_no_d2h(true);

    const size_t work_max = (size_t) std::max({conv_dim, cfg.dense_ffn_dim, EH});
    const int want_cap = std::max(C, 512);
    const int tile_cap = std::min(want_cap, 512);
    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    auto calc_dev_bytes = [&](int cap) -> size_t {
        const int tc = std::min(cap, 512);
        size_t tot = 0;
        auto add = [&](size_t b) { tot += align256(b); };
        const size_t f = sizeof(float);
        add((size_t) cap * H * f * 3);   // S0, S1, S2
        add((size_t) tc * H * f * 6);    // read, h_mix, h_sc, h_ffn, update, mixer_out
        add((size_t) tc * E * f);        // router_logits
        add((size_t) cap * TK * f * 2);  // router_weights, flat_weights
        add((size_t) cap * TK * sizeof(int32_t) * 2);
        add((size_t) cap * LH * f * 2);  // latent, routed_sum
        add((size_t) tc * LH * f * 3);   // routed_normed, bucket_x, bucket_y
        add((size_t) tc * H * f * 2);    // routed_out, shared_out
        add((size_t) tc * work_max * f * 2);
        add((size_t) tc * g_out_dim * f * 3);
        add((size_t) tc * heads * f);
        add((size_t) tc * heads * Hh * f);
        add((size_t) tc * sq_dim * f * 2);
        add((size_t) tc * cfg.head_dim * f * 2);
        if (host_embed) add((size_t) tc * H * sizeof(uint16_t));
        add((size_t) tc * conv_dim * f);
        add((size_t) tc * (q_dim + k_dim) * f);
        add((size_t) tc * (heads + heads * Hh) * f);
        add((size_t) tc * H * f);                                                        // idx_qin_tile
        add((size_t) tc * (size_t) cfg.dsa_indexer_heads * (size_t) cfg.dsa_head_dim * f);  // idx_qraw_tile
        add((size_t) tc * (size_t) cfg.dsa_head_dim * f);                                // idx_kraw_tile
        add((size_t) tc * (size_t) cfg.dsa_indexer_heads * f);                           // idx_w_tile
        add((size_t) tc * (size_t) cfg.dsa_indexer_heads * (size_t) cfg.dsa_head_dim);   // idx_qbytes_tile
        add((size_t) tc * (size_t) cfg.dsa_indexer_heads * f);                           // idx_wprime_tile
        add((size_t) 16 * (size_t) cfg.dsa_indexer_heads * (size_t) cfg.dsa_head_dim * sizeof(uint16_t));
        add((size_t) 16 * (size_t) cfg.dsa_topk * sizeof(int32_t));
        add((size_t) 16 * 16u * 16u * 258u * f);  // sp_split_scratch (split_k=16)
        return tot + 4096u;
    };

    uint8_t* borrow_ptr = nullptr;
    size_t borrow_bytes = 0;
    size_t borrow_off = 0;
    if (C > prefill_arena.cap_c && C > 512) {
        std::string berr;
        if (pager.borrow_tail_vram(calc_dev_bytes(want_cap), &borrow_ptr, &borrow_bytes, berr, stream)) {
            borrow_guard.active = true;
            prefill_borrowed_tail = true;
        }
    }

    if (borrow_guard.active || C > prefill_arena.cap_c || (host_embed && prefill_arena.c_embed_dev == nullptr)) {
        prefill_arena.release();
        const int cap = want_cap;
        auto d_alloc = [&](size_t bytes, void** out) -> bool {
            if (borrow_guard.active) {
                const size_t aligned = align256(bytes);
                if (borrow_off + aligned > borrow_bytes) {
                    err = "NEMOCHONK: borrowed prefill arena overflow";
                    return false;
                }
                *out = borrow_ptr + borrow_off;
                borrow_off += aligned;
                return true;
            }
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                err = "NEMOCHONK: PrefillArena cudaMalloc failed";
                return false;
            }
            prefill_arena.dev_ptrs.push_back(p);
            *out = p;
            return true;
        };
        auto d_f32 = [&](size_t n, float** out) { return d_alloc(n * sizeof(float), reinterpret_cast<void**>(out)); };
        auto d_i32 = [&](size_t n, int32_t** out) { return d_alloc(n * sizeof(int32_t), reinterpret_cast<void**>(out)); };
        auto d_u16 = [&](size_t n, uint16_t** out) { return d_alloc(n * sizeof(uint16_t), reinterpret_cast<void**>(out)); };
        auto h_pin = [&](size_t bytes, void** out) -> bool {
            void* p = nullptr;
            if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) {
                err = "NEMOCHONK: PrefillArena cudaHostAlloc failed";
                return false;
            }
            prefill_arena.host_pinned_ptrs.push_back(p);
            *out = p;
            return true;
        };

        PrefillArena& a = prefill_arena;
        const bool ok_a =
            d_f32((size_t) cap * H, &a.c_S0) && d_f32((size_t) cap * H, &a.c_S1) && d_f32((size_t) cap * H, &a.c_S2) &&
            d_f32((size_t) tile_cap * H, &a.c_read) && d_f32((size_t) tile_cap * H, &a.c_h_mix) &&
            d_f32((size_t) tile_cap * H, &a.c_h_sc) && d_f32((size_t) tile_cap * H, &a.c_h_ffn) &&
            d_f32((size_t) tile_cap * H, &a.c_update) && d_f32((size_t) tile_cap * H, &a.c_mixer_out) &&
            d_f32((size_t) tile_cap * E, &a.c_router_logits) && d_f32((size_t) cap * TK, &a.c_router_weights) &&
            d_i32((size_t) cap * TK, &a.c_router_ids) && d_i32((size_t) cap * TK, &a.c_flat_ids) &&
            d_f32((size_t) cap * TK, &a.c_flat_weights) &&
            d_f32((size_t) cap * LH, &a.c_latent) && d_f32((size_t) cap * LH, &a.c_routed_sum) &&
            d_f32((size_t) tile_cap * LH, &a.c_routed_normed) && d_f32((size_t) tile_cap * H, &a.c_routed_out) &&
            d_f32((size_t) tile_cap * H, &a.c_shared_out) &&
            d_f32((size_t) tile_cap * LH, &a.c_bucket_x) && d_f32((size_t) tile_cap * LH, &a.c_bucket_y) &&
            d_f32((size_t) tile_cap * work_max, &a.c_work_a) && d_f32((size_t) tile_cap * work_max, &a.c_work_b) &&
            d_f32((size_t) tile_cap * g_out_dim, &a.c_ggate) &&
            d_f32((size_t) tile_cap * heads, &a.c_gdecay) && d_f32((size_t) tile_cap * heads * Hh, &a.c_gbeta) &&
            d_f32((size_t) tile_cap * g_out_dim, &a.c_gdpo) && d_f32((size_t) tile_cap * g_out_dim, &a.c_gdpnorm) &&
            d_f32((size_t) tile_cap * sq_dim, &a.c_sq) && d_f32((size_t) tile_cap * cfg.head_dim, &a.c_sk) &&
            d_f32((size_t) tile_cap * cfg.head_dim, &a.c_sv) && d_f32((size_t) tile_cap * sq_dim, &a.c_sattn) &&
            (!host_embed || d_u16((size_t) tile_cap * H, &a.c_embed_dev)) &&
            d_f32((size_t) std::min(cap, 512) * conv_dim, &a.gdp_conv_tile) &&
            d_f32((size_t) std::min(cap, 512) * (q_dim + k_dim), &a.gdp_qkn_tile) &&
            d_f32((size_t) std::min(cap, 512) * (heads + heads * Hh), &a.gdp_gbeta_tile) &&
            d_f32((size_t) tile_cap * H, &a.idx_qin_tile) &&
            d_f32((size_t) tile_cap * (size_t) cfg.dsa_indexer_heads * (size_t) cfg.dsa_head_dim, &a.idx_qraw_tile) &&
            d_f32((size_t) tile_cap * (size_t) cfg.dsa_head_dim, &a.idx_kraw_tile) &&
            d_f32((size_t) tile_cap * (size_t) cfg.dsa_indexer_heads, &a.idx_w_tile) &&
            d_alloc((size_t) tile_cap * (size_t) cfg.dsa_indexer_heads * (size_t) cfg.dsa_head_dim,
                    reinterpret_cast<void**>(&a.idx_qbytes_tile)) &&
            d_f32((size_t) tile_cap * (size_t) cfg.dsa_indexer_heads, &a.idx_wprime_tile) &&
            d_u16((size_t) 16 * (size_t) cfg.dsa_indexer_heads * (size_t) cfg.dsa_head_dim, &a.idx_q_bf16_scratch) &&
            d_alloc((size_t) 16 * (size_t) cfg.dsa_topk * sizeof(int32_t),
                    reinterpret_cast<void**>(&a.idx_ids_tile)) &&
            d_f32((size_t) 16 * 16u * 16u * 258u, &a.sp_split_scratch) &&
            h_pin((size_t) cap * TK * sizeof(int32_t), reinterpret_cast<void**>(&a.h_rids)) &&
            h_pin((size_t) cap * TK * sizeof(float), reinterpret_cast<void**>(&a.h_rwts)) &&
            h_pin((size_t) cap * TK * sizeof(int32_t), reinterpret_cast<void**>(&a.h_flat_ids)) &&
            h_pin((size_t) cap * TK * sizeof(float), reinterpret_cast<void**>(&a.h_flat_wts)) &&
            (!host_embed || h_pin((size_t) tile_cap * H * sizeof(uint16_t), reinterpret_cast<void**>(&a.h_embed_stage)));
        if (!ok_a) {
            prefill_arena.release();
            return false;
        }
        prefill_arena.cap_c = cap;
        prefill_arena.cap_gdp_tile = std::min(cap, 512);
    }

    PrefillArena& a = prefill_arena;
    float *c_S0 = a.c_S0, *c_S1 = a.c_S1, *c_S2 = a.c_S2;
    float *c_read = a.c_read, *c_h_mix = a.c_h_mix, *c_h_sc = a.c_h_sc, *c_h_ffn = a.c_h_ffn;
    float *c_update = a.c_update, *c_mixer_out = a.c_mixer_out;
    float *c_router_logits = a.c_router_logits, *c_router_weights = a.c_router_weights;
    int32_t *c_router_ids = a.c_router_ids;
    float *c_latent = a.c_latent, *c_routed_sum = a.c_routed_sum, *c_routed_normed = a.c_routed_normed;
    float *c_routed_out = a.c_routed_out, *c_shared_out = a.c_shared_out;
    float *c_bucket_x = a.c_bucket_x, *c_bucket_y = a.c_bucket_y;
    float *c_gmixed = a.c_work_a;
    float *c_ffn_mid = a.c_work_a, *c_ffn_act = a.c_work_b;
    float *c_shared_mid = a.c_work_a, *c_shared_act = a.c_work_b;
    float *c_bucket_mid = a.c_work_a, *c_bucket_act = a.c_work_b;
    float *c_ggate = a.c_ggate, *c_gdecay = a.c_gdecay, *c_gbeta = a.c_gbeta;
    float *c_gdpo = a.c_gdpo, *c_gdpnorm = a.c_gdpnorm;
    float *c_sq = a.c_sq, *c_sk = a.c_sk, *c_sv = a.c_sv, *c_sattn = a.c_sattn;

    auto linear_apply_batched_n = [&](const LinearW& w, const float* X, int m, float* Y) -> bool {
        if (!w.mxfp8) return nc_linear_batched(X, w.w, w.in, w.out, m, Y, err, stream);
        if (m >= 2 && nc_linear_mxfp8_batched(X, w.wq, w.ws, w.in, w.out, m, Y, err, stream)) return true;
        err.clear();
        for (int t = 0; t < m; ++t) {
            if (!linear_apply(w, X + (int64_t) t * w.in, Y + (int64_t) t * w.out, err)) return false;
        }
        return true;
    };

    // 1. Gather embeddings for all C tokens into c_S0/c_S1/c_S2 via sub-tiled pinned DMA (zero OOM at C=32K).
    bool ok = true;
    const int emb_tile = std::max(1, a.cap_gdp_tile);
    if (host_embed) {
        for (int t0 = 0; t0 < C && ok; t0 += emb_tile) {
            const int em = std::min(emb_tile, C - t0);
            for (int dt = 0; dt < em; ++dt) {
                const int32_t tok = toks[t0 + dt];
                if (tok < 0 || tok >= cfg.vocab_size) {
                    err = "NEMOCHONK: token id out of range in forward_chunk_batched";
                    return false;
                }
                std::memcpy(a.h_embed_stage + (size_t) dt * (size_t) H,
                            embed_host.data() + (size_t) tok * (size_t) H,
                            (size_t) H * sizeof(uint16_t));
            }
            if (cudaMemcpyAsync(a.c_embed_dev, a.h_embed_stage, (size_t) em * (size_t) H * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = "NEMOCHONK: chunk pinned embedding H2D failed";
                return false;
            }
            ok = nc_bf16_to_f32(a.c_embed_dev, c_S0 + (int64_t) t0 * H, (int64_t) em * H, err, stream);
            if (ok && em == emb_tile && t0 + em < C) {
                if (cudaStreamSynchronize(stream) != cudaSuccess) {
                    err = "NEMOCHONK: embed stage sync failed";
                    ok = false;
                }
            }
        }
    } else {
        for (int t = 0; t < C && ok; ++t) {
            const int32_t tok = toks[t];
            if (tok < 0 || tok >= cfg.vocab_size) {
                err = "NEMOCHONK: token id out of range in forward_chunk_batched";
                return false;
            }
            ok = nc_embed(embed, H, tok, c_S0 + (int64_t) t * H, err, stream);
        }
    }
    if (ok) {
        const size_t bytes = (size_t) C * H * sizeof(float);
        if (cudaMemcpyAsync(c_S1, c_S0, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(c_S2, c_S0, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            err = "NEMOCHONK: chunk stream copy failed";
            ok = false;
        }
    }

    std::vector<int> unique_experts;
    unique_experts.reserve((size_t) E);
    std::vector<int> exp_counts((size_t) E);
    std::vector<int> exp_offsets((size_t) E);
    std::vector<int> exp_WritePos((size_t) E);

    // 2. Block loop over all 40 blocks (T_tile = 512 sub-tiled inside C_win <= 32,768).
    const int tile_n = std::max(1, a.cap_gdp_tile);
    for (size_t bi = 0; bi < blocks.size() && ok; ++bi) {
        const BlockW& bw = blocks[bi];
        // MoE Sub-pass A: pre-mixer shortcut read -> router top-k + latent down-proj (strictly pre-mixer streams!).
        bool moe_async_submitted = false;
        if (bw.ffn == FfnKind::Moe) {
            const MoeW& m = bw.moe;
            for (int t0 = 0; t0 < C && ok; t0 += tile_n) {
                const int tm = std::min(tile_n, C - t0);
                const int64_t h_off = (int64_t) t0 * H;
                ok = nc_wide_read_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off, H, tm,
                                          m.shortcut_read_f[0], m.shortcut_read_f[1], m.shortcut_read_f[2],
                                          c_read, err, stream) &&
                     nc_rmsnorm_batched(c_read, m.shortcut_norm, H, tm, eps, c_h_sc, err, stream) &&
                     nc_linear_batched(c_h_sc, m.gate, H, E, tm, c_router_logits, err, stream) &&
                     nc_moe_router_topk_batched(c_router_logits, m.biases_dev, E, TK, cfg.routed_scale, tm,
                                                c_router_ids + (int64_t) t0 * TK,
                                                c_router_weights + (int64_t) t0 * TK, err, stream) &&
                     nc_linear_batched(c_h_sc, m.down, H, LH, tm, c_latent + (int64_t) t0 * LH, err, stream);
            }
            if (!ok) break;
            // Phase 1c: Sort router assignments & launch non-blocking D: prefetch BEFORE the mixer runs,
            // overlapping sequential NVMe reads completely with GDP / Sparse Attn GPU compute!
            const size_t total_assign = (size_t) C * (size_t) TK;
            if (cudaMemcpyAsync(a.h_rids, c_router_ids, total_assign * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaMemcpyAsync(a.h_rwts, c_router_weights, total_assign * sizeof(float),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "NEMOCHONK: chunk router D2H failed";
                ok = false;
                break;
            }
            std::fill(exp_counts.begin(), exp_counts.end(), 0);
            for (size_t idx = 0; idx < total_assign; ++idx) {
                const int32_t eid = a.h_rids[idx];
                if (eid < 0 || eid >= E) {
                    err = "NEMOCHONK: router expert id out of range in forward_chunk_batched";
                    ok = false;
                    break;
                }
                ++exp_counts[(size_t) eid];
                if (prefill_seed_enabled) {
                    ++prefill_expert_counts[(size_t) m.ordinal * (size_t) E + (size_t) eid];
                    prefill_counts_dirty = true;
                }
            }
            if (prefill_seed_enabled && seed_recent > 0) {
                // Recency window: the last `seed_recent` tokens of this chunk (the prompt tail for single-chunk).
                const int t_lo = C > seed_recent ? C - seed_recent : 0;
                for (size_t idx = (size_t) t_lo * (size_t) TK; idx < total_assign; ++idx) {
                    const int32_t eid = a.h_rids[idx];
                    ++recent_expert_counts[(size_t) m.ordinal * (size_t) E + (size_t) eid];
                }
            }
            if (!ok) break;
            unique_experts.clear();
            int running_off = 0;
            for (int e = 0; e < E; ++e) {
                exp_offsets[(size_t) e] = running_off;
                exp_WritePos[(size_t) e] = running_off;
                if (exp_counts[(size_t) e] > 0) {
                    unique_experts.push_back(e);
                    running_off += exp_counts[(size_t) e];
                }
            }
            for (int t = 0; t < C; ++t) {
                for (int k = 0; k < TK; ++k) {
                    const int eid = a.h_rids[(size_t) t * TK + k];
                    const float wt = a.h_rwts[(size_t) t * TK + k];
                    const int pos_out = exp_WritePos[(size_t) eid]++;
                    a.h_flat_ids[pos_out] = (int32_t) t;
                    a.h_flat_wts[pos_out] = wt;
                }
            }
            if (cudaMemcpyAsync(a.c_flat_ids, a.h_flat_ids, total_assign * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(a.c_flat_weights, a.h_flat_wts, total_assign * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = "NEMOCHONK: flat routing metadata H2D failed";
                ok = false;
                break;
            }
            pager.begin_layer();
            if (!pager.submit_prefetch_async(m.ordinal, unique_experts.data(), (int) unique_experts.size(), err,
                                             stream)) {
                ok = false;
                break;
            }
            moe_async_submitted = true;
        }

        if (bw.mixer == MixerKind::Gdp) {
            const auto _pt0 = prof_stamp();
            const GdpW& g = bw.gdp;
            const float qscale = 1.0f / std::sqrt((float) qk);
            float* t_qn = a.gdp_qkn_tile;
            float* t_kn = a.gdp_qkn_tile + (size_t) tile_n * g.q_dim;
            float* t_gg = a.gdp_gbeta_tile;
            float* t_gb = a.gdp_gbeta_tile + (size_t) tile_n * heads;
            // Phase 1b: Unpack each valid pal12 GDP weight matrix ONCE per layer per C_win (64x less unpack at C=32K).
            const size_t n_wq = (size_t) H * (size_t) g.q_dim;
            const size_t n_wk = (size_t) H * (size_t) g.k_dim;
            const size_t n_wv = (size_t) H * (size_t) g.v_dim;
            const size_t n_wog = (size_t) H * (size_t) g.out_dim;
            const size_t n_wd = (size_t) H * (size_t) heads;
            const size_t n_wb = (size_t) H * (size_t) (heads * Hh);
            const size_t n_wo = (size_t) g.out_dim * (size_t) H;
            size_t total_pal_elems = 0;
            if (g.wq_pal.valid()) total_pal_elems += n_wq;
            if (g.wk_pal.valid()) total_pal_elems += n_wk;
            if (g.wv_pal.valid()) total_pal_elems += n_wv;
            if (g.wo_gate_pal.valid()) total_pal_elems += n_wog;
            if (g.w_decay_pal.valid()) total_pal_elems += n_wd;
            if (g.w_beta_pal.valid()) total_pal_elems += n_wb;
            if (g.wo_pal.valid()) total_pal_elems += n_wo;
            const uint16_t *w_wq = g.wq, *w_wk = g.wk, *w_wv = g.wv;
            const uint16_t *w_wog = g.wo_gate, *w_wd = g.w_decay, *w_wb = g.w_beta, *w_wo = g.wo;
            bool cached_pal = false;
            if (total_pal_elems > 0) {
                const auto _gu0 = prof_stamp();
                if (total_pal_elems > a.cap_gdp_layer_bf16) {
                    if (a.gdp_layer_bf16 != nullptr) {
                        auto it = std::find(a.dev_ptrs.begin(), a.dev_ptrs.end(), static_cast<void*>(a.gdp_layer_bf16));
                        if (it != a.dev_ptrs.end()) a.dev_ptrs.erase(it);
                        cudaFree(a.gdp_layer_bf16);
                        a.gdp_layer_bf16 = nullptr;
                        a.cap_gdp_layer_bf16 = 0;
                    }
                    void* gp = nullptr;
                    if (cudaMalloc(&gp, total_pal_elems * sizeof(uint16_t)) == cudaSuccess) {
                        a.dev_ptrs.push_back(gp);
                        a.gdp_layer_bf16 = static_cast<uint16_t*>(gp);
                        a.cap_gdp_layer_bf16 = total_pal_elems;
                    }
                }
                if (a.gdp_layer_bf16 != nullptr && total_pal_elems <= a.cap_gdp_layer_bf16) {
                    cached_pal = true;
                    size_t off = 0;
                    auto unp = [&](const NcPal12Dev& pal, size_t n, const uint16_t*& dst) -> bool {
                        if (!pal.valid()) return true;
                        uint16_t* p = a.gdp_layer_bf16 + off;
                        off += n;
                        dst = p;
                        return nc_pal12_unpack_to_bf16(pal, p, err, stream);
                    };
                    ok = unp(g.wq_pal, n_wq, w_wq) && unp(g.wk_pal, n_wk, w_wk) && unp(g.wv_pal, n_wv, w_wv) &&
                         unp(g.wo_gate_pal, n_wog, w_wog) && unp(g.w_decay_pal, n_wd, w_wd) &&
                         unp(g.w_beta_pal, n_wb, w_wb) && unp(g.wo_pal, n_wo, w_wo);
                }
                if (do_prof) prof_add(t_gdp_unp, _gu0, prof_stamp());
            }
            auto lin_gdp = [&](const float* x, const uint16_t* cw, const uint16_t* rw, const NcPal12Dev& pw,
                               int in_d, int out_d, int m, float* y, int ldy) -> bool {
                if (cached_pal || !pw.valid()) {
                    if (ldy == out_d) return nc_linear_batched(x, cw, in_d, out_d, m, y, err, stream);
                    return nc_linear_batched_strided(x, cw, in_d, out_d, m, y, ldy, err, stream);
                }
                return gdp_linear_batched(x, rw, pw, in_d, out_d, m, y, ldy, err);
            };
            for (int t0 = 0; t0 < C && ok; t0 += tile_n) {
                const int m = std::min(tile_n, C - t0);
                const int64_t h_off = (int64_t) t0 * H;
                const auto _gg0 = prof_stamp();
                uint16_t* h_mix_bf16 = reinterpret_cast<uint16_t*>(c_shared_out);
                ok = nc_wide_read_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off, H, m,
                                          bw.read_f[0], bw.read_f[1], bw.read_f[2], c_read, err, stream) &&
                     nc_rmsnorm_batched(c_read, bw.attn_norm, H, m, eps, c_h_mix, err, stream) &&
                     nc_f32_to_bf16(c_h_mix, h_mix_bf16, (int64_t) m * H, err, stream);
                auto lin_gdp_bx = [&](const uint16_t* cw, const uint16_t* rw, const NcPal12Dev& pw,
                                      int out_d, float* y, int ldy) -> bool {
                    if (cached_pal || !pw.valid()) {
                        return nc_linear_bf16x_bf16w(h_mix_bf16, cw, H, out_d, m, y, ldy, err, stream);
                    }
                    return gdp_linear_batched(c_h_mix, rw, pw, H, out_d, m, y, ldy, err);
                };
                if (ok) {
                    // Wave 1d-2: Fuse contiguous unpacked pal12 [wq; wk; wv] into 1 cublasGemmEx call (3 -> 1).
                    if (cached_pal && g.wq_pal.valid() && g.wk_pal.valid() && g.wv_pal.valid() &&
                        w_wk == w_wq + (size_t) g.q_dim * (size_t) H &&
                        w_wv == w_wk + (size_t) g.k_dim * (size_t) H) {
                        ok = nc_linear_bf16x_bf16w(h_mix_bf16, w_wq, H, g.conv_dim, m, c_gmixed, g.conv_dim,
                                                   err, stream);
                    } else {
                        ok = lin_gdp_bx(w_wq, g.wq, g.wq_pal, g.q_dim, c_gmixed, g.conv_dim) &&
                             lin_gdp_bx(w_wk, g.wk, g.wk_pal, g.k_dim, c_gmixed + g.q_dim, g.conv_dim) &&
                             lin_gdp_bx(w_wv, g.wv, g.wv_pal, g.v_dim, c_gmixed + g.q_dim + g.k_dim, g.conv_dim);
                    }
                    if (ok) {
                        if (cached_pal && g.w_decay_pal.valid() && g.w_beta_pal.valid() &&
                            w_wb == w_wd + (size_t) heads * (size_t) H) {
                            // Fuse contiguous [w_decay; w_beta] (96 x 3072) into 1 GEMM (saves 2,048 launches).
                            const int db_out = heads + heads * Hh;
                            ok = lin_gdp_bx(w_wog, g.wo_gate, g.wo_gate_pal, g.out_dim, c_ggate, g.out_dim) &&
                                 nc_linear_bf16x_bf16w(h_mix_bf16, w_wd, H, db_out, m, a.c_work_b, db_out, err, stream);
                            if (ok) {
                                // Unpack [m, db_out] -> c_gdecay[m, heads] and c_gbeta[m, heads*Hh] via 2D async copies.
                                ok = (cudaMemcpy2DAsync(c_gdecay, (size_t) heads * sizeof(float),
                                                        a.c_work_b, (size_t) db_out * sizeof(float),
                                                        (size_t) heads * sizeof(float), (size_t) m,
                                                        cudaMemcpyDeviceToDevice, stream) == cudaSuccess) &&
                                     (cudaMemcpy2DAsync(c_gbeta, (size_t) (heads * Hh) * sizeof(float),
                                                        a.c_work_b + heads, (size_t) db_out * sizeof(float),
                                                        (size_t) (heads * Hh) * sizeof(float), (size_t) m,
                                                        cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
                                if (!ok) err = "NEMOCHONK: fused decay/beta unpack failed";
                            }
                        } else {
                            ok = lin_gdp_bx(w_wog, g.wo_gate, g.wo_gate_pal, g.out_dim, c_ggate, g.out_dim) &&
                                 lin_gdp_bx(w_wd, g.w_decay, g.w_decay_pal, heads, c_gdecay, heads) &&
                                 lin_gdp_bx(w_wb, g.w_beta, g.w_beta_pal, heads * Hh, c_gbeta, heads * Hh);
                        }
                    }
                }
                if (do_prof) prof_add(t_gdp_gemm, _gg0, prof_stamp());
                if (!ok) break;
                const auto _gr0 = prof_stamp();
                ok = nc_causal_conv_silu_batched(c_gmixed, g.conv_dim,
                                                 g.conv, conv_state[bi], g.conv_dim, cfg.gdp_conv_kernel, m,
                                                 a.gdp_conv_tile, err, stream) &&
                     nc_gdp_l2norm_gates_batched(a.gdp_conv_tile, c_gdecay, c_gbeta,
                                                 g.dt_bias, g.A_log,
                                                 heads, Hh, qk, vd, g.conv_dim, m, qscale, 1e-6f,
                                                 t_qn, t_kn, t_gg, t_gb, err, stream) &&
                     nc_gdp_recurrence_batched(t_qn, t_kn,
                                               a.gdp_conv_tile + g.q_dim + g.k_dim, g.conv_dim,
                                               t_gg, t_gb, gdp_state[bi],
                                               heads, Hh, qk, vd, m, c_gdpo, err, stream) &&
                     nc_rmsnorm_gated_batched(c_gdpo, c_ggate, g.o_norm, heads, vd, m, eps, c_gdpnorm, err, stream);
                if (do_prof) prof_add(t_gdp_rec, _gr0, prof_stamp());
                if (!ok) break;
                const auto _gg1 = prof_stamp();
                if (cached_pal || !g.wo_pal.valid()) {
                    ok = nc_f32_to_bf16(c_gdpnorm, h_mix_bf16, (int64_t) m * g.out_dim, err, stream) &&
                         nc_linear_bf16x_bf16w(h_mix_bf16, w_wo, g.out_dim, H, m, c_mixer_out, H, err, stream);
                } else {
                    ok = lin_gdp(c_gdpnorm, w_wo, g.wo, g.wo_pal, g.out_dim, H, m, c_mixer_out, H);
                }
                if (ok) {
                    ok = nc_wide_write_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off, c_mixer_out, H, m,
                                               bw.ret_f[0], bw.ret_f[1], bw.ret_f[2],
                                               bw.write_f[0], bw.write_f[1], bw.write_f[2], err, stream);
                }
                if (do_prof) prof_add(t_gdp_gemm, _gg1, prof_stamp());
            }
            if (do_prof) prof_add(t_gdp, _pt0, prof_stamp());
        } else {
            const auto _pt0 = prof_stamp();
            const SparseW& sp = bw.sparse;
            const float wscale = (1.0f / std::sqrt((float) cfg.dsa_head_dim)) *
                                 (1.0f / std::sqrt((float) cfg.dsa_indexer_heads));
            const float attn_scale = 1.0f / std::sqrt((float) cfg.head_dim);
            const int need_ld = base_pos + C;
            // Wave 1d-3: Direct E4M3 m16n8k32 indexer scoring on sm_89+ (heads=4, dim=128)
            // eliminates idx_k_bf16_cache and dots_scratch so tq_step stays 16 even at ctx=150K.
            const bool use_e4m3_idx = nc_native_mxfp8_prefill_enabled() &&
                                      sp.has_indexer &&
                                      cfg.dsa_indexer_heads == 4 &&
                                      cfg.dsa_head_dim == 128;
            // Strictly cap dots_scratch at 64 MiB for BF16 fallback path.
            constexpr size_t k_dots_cap_f32 = 16u * 1024u * 1024u;
            const size_t dots_per_tok = (size_t) std::max(1, cfg.dsa_indexer_heads) * (size_t) std::max(1, need_ld);
            const int tq_step = (!use_e4m3_idx && sp.has_indexer && need_ld > cfg.dsa_topk)
                                    ? std::max(1, std::min(16, (int) (k_dots_cap_f32 / dots_per_tok)))
                                    : 16;
            if (sp.has_indexer && need_ld > cfg.dsa_topk) {
                if (need_ld > a.cap_scores_ld) {
                    if (a.scores_tile != nullptr) {
                        auto it = std::find(a.dev_ptrs.begin(), a.dev_ptrs.end(), static_cast<void*>(a.scores_tile));
                        if (it != a.dev_ptrs.end()) a.dev_ptrs.erase(it);
                        cudaFree(a.scores_tile);
                        a.scores_tile = nullptr;
                        a.cap_scores_ld = 0;
                    }
                    void* sp_p = nullptr;
                    const size_t sbytes = (size_t) 16 * (size_t) need_ld * sizeof(float);
                    if (cudaMalloc(&sp_p, sbytes) != cudaSuccess) {
                        err = "NEMOCHONK: cudaMalloc failed (scores_tile)";
                        ok = false;
                    } else {
                        a.dev_ptrs.push_back(sp_p);
                        a.scores_tile = static_cast<float*>(sp_p);
                        a.cap_scores_ld = need_ld;
                    }
                }
                if (!use_e4m3_idx && ok && need_ld > a.cap_k_bf16_ld) {
                    if (a.idx_k_bf16_cache != nullptr) {
                        auto it = std::find(a.dev_ptrs.begin(), a.dev_ptrs.end(),
                                            static_cast<void*>(a.idx_k_bf16_cache));
                        if (it != a.dev_ptrs.end()) a.dev_ptrs.erase(it);
                        cudaFree(a.idx_k_bf16_cache);
                        a.idx_k_bf16_cache = nullptr;
                        a.cap_k_bf16_ld = 0;
                    }
                    void* kp = nullptr;
                    const size_t kbytes = (size_t) need_ld * (size_t) cfg.dsa_head_dim * sizeof(uint16_t);
                    if (cudaMalloc(&kp, kbytes) != cudaSuccess) {
                        err = "NEMOCHONK: cudaMalloc failed (idx_k_bf16_cache)";
                        ok = false;
                    } else {
                        a.dev_ptrs.push_back(kp);
                        a.idx_k_bf16_cache = static_cast<uint16_t*>(kp);
                        a.cap_k_bf16_ld = need_ld;
                    }
                }
                const size_t need_dots_f32 = (size_t) tq_step * dots_per_tok;
                if (!use_e4m3_idx && ok && need_dots_f32 > a.cap_dots_f32) {
                    if (a.idx_dots_scratch != nullptr) {
                        auto it = std::find(a.dev_ptrs.begin(), a.dev_ptrs.end(),
                                            static_cast<void*>(a.idx_dots_scratch));
                        if (it != a.dev_ptrs.end()) a.dev_ptrs.erase(it);
                        cudaFree(a.idx_dots_scratch);
                        a.idx_dots_scratch = nullptr;
                        a.cap_dots_f32 = 0;
                    }
                    void* dp = nullptr;
                    if (cudaMalloc(&dp, need_dots_f32 * sizeof(float)) != cudaSuccess) {
                        err = "NEMOCHONK: cudaMalloc failed (idx_dots_scratch)";
                        ok = false;
                    } else {
                        a.dev_ptrs.push_back(dp);
                        a.idx_dots_scratch = static_cast<float*>(dp);
                        a.cap_dots_f32 = need_dots_f32;
                    }
                }
            }
            // Pre-convert already-cached indexer keys [0..base_pos) from E4M3 -> BF16 (BF16 fallback only).
            if (!use_e4m3_idx && ok && sp.has_indexer && need_ld > cfg.dsa_topk && base_pos > 0) {
                const auto _ai0 = prof_stamp();
                ok = nc_e4m3_to_bf16_u16(idx_k_cache[bi], a.idx_k_bf16_cache,
                                         (int64_t) base_pos * (int64_t) cfg.dsa_head_dim, err, stream);
                if (do_prof) prof_add(t_attn_idx, _ai0, prof_stamp());
            }
            for (int sp0 = 0; sp0 < C && ok; sp0 += tile_n) {
                const int sm = std::min(tile_n, C - sp0);
                const int64_t h_off = (int64_t) sp0 * H;
                const int sp_base = base_pos + sp0;
                const auto _ap0 = prof_stamp();
                ok = nc_wide_read_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off, H, sm,
                                          bw.read_f[0], bw.read_f[1], bw.read_f[2], c_read, err, stream) &&
                     nc_rmsnorm_batched(c_read, bw.attn_norm, H, sm, eps, c_h_mix, err, stream) &&
                     linear_apply_batched_n(sp.wq, c_h_mix, sm, c_sq) &&
                     linear_apply_batched_n(sp.wk, c_h_mix, sm, c_sk) &&
                     linear_apply_batched_n(sp.wv, c_h_mix, sm, c_sv);
                if (ok && sp.has_indexer) {
                    ok = nc_layernorm_batched(c_h_mix, sp.qnorm_w, sp.qnorm_b, H, sm, dsa_eps, a.idx_qin_tile, err,
                                              stream) &&
                         linear_apply_batched_n(sp.idx_wq_b, a.idx_qin_tile, sm, a.idx_qraw_tile) &&
                         linear_apply_batched_n(sp.idx_wk, c_h_mix, sm, a.idx_kraw_tile) &&
                         linear_apply_batched_n(sp.idx_weights, c_h_mix, sm, a.idx_w_tile) &&
                         nc_indexer_q_quant_batched(a.idx_qraw_tile, a.idx_w_tile, wscale,
                                                    cfg.dsa_indexer_heads, cfg.dsa_head_dim, sm,
                                                    a.idx_qbytes_tile, a.idx_wprime_tile, err, stream) &&
                         nc_indexer_k_store_batched(a.idx_kraw_tile, sp.knorm_w, sp.knorm_b, cfg.dsa_head_dim, dsa_eps,
                                                    sp_base, sm, idx_k_cache[bi], idx_k_scales[bi], err, stream);
                }
                if (ok) {
                    ok = nc_kv_quant_store_batched(c_sk, c_sv, cfg.head_dim, kv_block, sp_base, sm,
                                                   k_cache[bi], k_scales[bi], v_cache[bi], v_scales[bi], err, stream);
                }
                if (!use_e4m3_idx && ok && sp.has_indexer && need_ld > cfg.dsa_topk) {
                    const int64_t new_off = (int64_t) sp_base * (int64_t) cfg.dsa_head_dim;
                    const int64_t new_n = (int64_t) sm * (int64_t) cfg.dsa_head_dim;
                    ok = nc_e4m3_to_bf16_u16(idx_k_cache[bi] + new_off, a.idx_k_bf16_cache + new_off, new_n, err,
                                             stream);
                }
                if (do_prof) prof_add(t_attn_proj, _ap0, prof_stamp());
                if (!ok) break;
                for (int dt0 = 0; dt0 < sm && ok; dt0 += tq_step) {
                    const int tq = std::min(tq_step, sm - dt0);
                    const int tile_base = sp_base + dt0;
                    const bool need_score = sp.has_indexer && (tile_base + tq) > cfg.dsa_topk;
                    if (need_score) {
                        const auto _ai1 = prof_stamp();
                        const uint8_t* qb = a.idx_qbytes_tile +
                                            (size_t) dt0 * (size_t) cfg.dsa_indexer_heads * (size_t) cfg.dsa_head_dim;
                        const float* wp = a.idx_wprime_tile + (size_t) dt0 * (size_t) cfg.dsa_indexer_heads;
                        if (use_e4m3_idx) {
                            ok = nc_indexer_scores_e4m3_sm89(qb, wp, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                                             idx_k_cache[bi], idx_k_scales[bi],
                                                             tq, tile_base, a.cap_scores_ld, a.scores_tile,
                                                             err, stream);
                        } else {
                            ok = nc_indexer_scores_tc_batched(qb, wp, cfg.dsa_indexer_heads, cfg.dsa_head_dim,
                                                              a.idx_k_bf16_cache, idx_k_scales[bi],
                                                              tq, tile_base, a.cap_scores_ld, a.scores_tile,
                                                              a.idx_q_bf16_scratch, a.idx_dots_scratch, err, stream);
                        }
                        if (do_prof) prof_add(t_attn_idx, _ai1, prof_stamp());
                        if (!ok) break;
                        const auto _at0 = prof_stamp();
                        ok = nc_dsa_topk_gpu_batched(a.scores_tile, a.cap_scores_ld,
                                                     tq, tile_base, cfg.dsa_topk, a.idx_ids_tile, err, stream);
                        if (do_prof) prof_add(t_attn_topk, _at0, prof_stamp());
                        if (!ok) break;
                    }
                    const auto _as0 = prof_stamp();
                    ok = nc_sparse_attn_batched(c_sq + (int64_t) dt0 * sq_dim,
                                                k_cache[bi], k_scales[bi], v_cache[bi], v_scales[bi],
                                                a.idx_ids_tile, cfg.dsa_topk, tq, tile_base, cfg.dsa_topk,
                                                cfg.num_q_heads, cfg.head_dim, kv_block, attn_scale,
                                                c_sattn + (int64_t) dt0 * sq_dim, err, stream,
                                                a.sp_split_scratch, 16);
                    if (do_prof) prof_add(t_attn_sp, _as0, prof_stamp());
                }
                if (ok) {
                    const auto _ap1 = prof_stamp();
                    ok = linear_apply_batched_n(sp.wo, c_sattn, sm, c_mixer_out) &&
                         nc_wide_write_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off, c_mixer_out, H, sm,
                                               bw.ret_f[0], bw.ret_f[1], bw.ret_f[2],
                                               bw.write_f[0], bw.write_f[1], bw.write_f[2], err, stream);
                    if (do_prof) prof_add(t_attn_proj, _ap1, prof_stamp());
                }
            }
            if (do_prof) prof_add(t_attn, _pt0, prof_stamp());
        }
        if (!ok) break;

        if (bw.ffn != FfnKind::None) {
            if (bw.ffn == FfnKind::Dense) {
                const auto _pt0 = prof_stamp();
                const DenseW& d = bw.dense;
                for (int d0 = 0; d0 < C && ok; d0 += tile_n) {
                    const int dm = std::min(tile_n, C - d0);
                    const int64_t h_off = (int64_t) d0 * H;
                    ok = nc_wide_read_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off, H, dm,
                                              bw.ffn_read_f[0], bw.ffn_read_f[1], bw.ffn_read_f[2],
                                              c_read, err, stream) &&
                         nc_rmsnorm_batched(c_read, bw.ffn_norm, H, dm, eps, c_h_ffn, err, stream) &&
                         linear_apply_batched_n(d.w1, c_h_ffn, dm, c_ffn_mid) &&
                         nc_clamped_relu2(c_ffn_mid, dm * cfg.dense_ffn_dim, false, c_ffn_act, err, stream) &&
                         linear_apply_batched_n(d.w2, c_ffn_act, dm, c_update) &&
                         nc_wide_write_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off, c_update, H, dm,
                                               bw.ffn_ret_f[0], bw.ffn_ret_f[1], bw.ffn_ret_f[2],
                                               bw.ffn_write_f[0], bw.ffn_write_f[1], bw.ffn_write_f[2], err, stream);
                }
                if (do_prof) prof_add(t_dense, _pt0, prof_stamp());
            } else {
                const MoeW& m = bw.moe;
                if (!moe_async_submitted) {
                    const size_t total_assign = (size_t) C * (size_t) TK;
                    if (cudaMemcpyAsync(a.h_rids, c_router_ids, total_assign * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaMemcpyAsync(a.h_rwts, c_router_weights, total_assign * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                        cudaStreamSynchronize(stream) != cudaSuccess) {
                        err = "NEMOCHONK: chunk router D2H failed";
                        ok = false;
                        break;
                    }
                    std::fill(exp_counts.begin(), exp_counts.end(), 0);
                    for (size_t idx = 0; idx < total_assign; ++idx) {
                        const int32_t eid = a.h_rids[idx];
                        if (eid < 0 || eid >= E) {
                            err = "NEMOCHONK: router expert id out of range in forward_chunk_batched";
                            ok = false;
                            break;
                        }
                        ++exp_counts[(size_t) eid];
                        if (prefill_seed_enabled) {
                            ++prefill_expert_counts[(size_t) m.ordinal * (size_t) E + (size_t) eid];
                            prefill_counts_dirty = true;
                        }
                    }
                    if (!ok) break;
                    unique_experts.clear();
                    int running_off = 0;
                    for (int e = 0; e < E; ++e) {
                        exp_offsets[(size_t) e] = running_off;
                        exp_WritePos[(size_t) e] = running_off;
                        if (exp_counts[(size_t) e] > 0) {
                            unique_experts.push_back(e);
                            running_off += exp_counts[(size_t) e];
                        }
                    }
                    for (int t = 0; t < C; ++t) {
                        for (int k = 0; k < TK; ++k) {
                            const int eid = a.h_rids[(size_t) t * TK + k];
                            const float wt = a.h_rwts[(size_t) t * TK + k];
                            const int pos_out = exp_WritePos[(size_t) eid]++;
                            a.h_flat_ids[pos_out] = (int32_t) t;
                            a.h_flat_wts[pos_out] = wt;
                        }
                    }
                    if (cudaMemcpyAsync(a.c_flat_ids, a.h_flat_ids, total_assign * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                        cudaMemcpyAsync(a.c_flat_weights, a.h_flat_wts, total_assign * sizeof(float),
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        err = "NEMOCHONK: flat routing metadata H2D failed";
                        ok = false;
                        break;
                    }
                }

                ok = nc_zero(c_routed_sum, C * LH, err, stream);
                if (!ok) break;

                // Exposed wait for the background D: prefetch launched before the mixer.
                const auto _mp0 = prof_stamp();
                if (moe_async_submitted) {
                    if (!pager.wait_prefetch_async(err)) {
                        ok = false;
                        break;
                    }
                } else {
                    pager.begin_layer();
                    if (!pager.prefetch(m.ordinal, unique_experts.data(), (int) unique_experts.size(), err, stream)) {
                        ok = false;
                        break;
                    }
                }
                if (do_prof) prof_add(t_moe_pref, _mp0, prof_stamp());

                // Wave 1d-1: >= sm_89 native block-scaled MXFP4 x MXFP8 with tile_n = 2048 carved from idle gdp_layer_bf16.
                const bool use_native_sm89 = nc_native_mxfp8_prefill_enabled();
                const int exp_tile_n = 2048;
                auto align256_s = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
                const size_t sm89_xq_b = align256_s((size_t) exp_tile_n * (size_t) LH);
                const size_t sm89_xs_b = align256_s((size_t) exp_tile_n * (size_t) (LH >> 5));
                const size_t sm89_mq_b = align256_s((size_t) exp_tile_n * (size_t) EH);
                const size_t sm89_ms_b = align256_s((size_t) exp_tile_n * (size_t) (EH >> 5));
                const size_t sm89_y_b = align256_s((size_t) exp_tile_n * (size_t) LH * sizeof(float));
                const size_t sm89_need_b = sm89_xq_b + sm89_xs_b + sm89_mq_b + sm89_ms_b + sm89_y_b;
                const bool can_use_sm89_moe = use_native_sm89 &&
                                              (a.gdp_layer_bf16 != nullptr) &&
                                              (a.cap_gdp_layer_bf16 * sizeof(uint16_t) >= sm89_need_b) &&
                                              ((LH & 31) == 0) && ((EH & 31) == 0);
                uint8_t* sm89_base = can_use_sm89_moe ? reinterpret_cast<uint8_t*>(a.gdp_layer_bf16) : nullptr;
                uint8_t* sm89_xq = sm89_base;
                uint8_t* sm89_xs = sm89_base ? (sm89_xq + sm89_xq_b) : nullptr;
                uint8_t* sm89_mq = sm89_base ? (sm89_xs + sm89_xs_b) : nullptr;
                uint8_t* sm89_ms = sm89_base ? (sm89_mq + sm89_mq_b) : nullptr;
                float* sm89_y = sm89_base ? reinterpret_cast<float*>(sm89_ms + sm89_ms_b) : nullptr;

                // Phase 1c fallback: Dequant each expert w1/w2 ONCE per layer into idle gdp_layer_bf16 (0 extra VRAM).
                const size_t exp_w_elems = (size_t) LH * (size_t) EH;
                const bool can_cache_exp = (a.gdp_layer_bf16 != nullptr && a.cap_gdp_layer_bf16 >= 2u * exp_w_elems);
                uint16_t* exp_w1_bf16 = can_cache_exp ? a.gdp_layer_bf16 : nullptr;
                uint16_t* exp_w2_bf16 = can_cache_exp ? (a.gdp_layer_bf16 + exp_w_elems) : nullptr;

                const auto _mc0 = prof_stamp();
                // Wave 1d-2: Device-side grouped MoE dispatch using idle gdp_layer_bf16 (0 extra VRAM).
                // Collapses 44K per-expert launches down to ~750 grouped launches (3 launches per group).
                const size_t gdp_bytes = (a.gdp_layer_bf16 != nullptr) ? (a.cap_gdp_layer_bf16 * sizeof(uint16_t)) : 0u;
                const size_t meta_reserve = 65536u;
                const size_t per_row_b = (size_t) LH + (size_t) (LH >> 5) + (size_t) EH + (size_t) (EH >> 5);
                const bool can_grouped_sm89 = use_native_sm89 &&
                                              (a.gdp_layer_bf16 != nullptr) &&
                                              (gdp_bytes > meta_reserve + 4096u * 4096u) &&
                                              ((LH & 31) == 0) && ((EH & 31) == 0) &&
                                              ((int) unique_experts.size() <= 512) &&
                                              ((int) unique_experts.size() <= pager.vram_slots());
                if (can_grouped_sm89) {
                    const size_t data_bytes = gdp_bytes - meta_reserve;
                    const int max_grp_rows = (int) ((data_bytes / (per_row_b + 64u)) & ~size_t(255u));
                    const size_t n_u = unique_experts.size();
                    // Wave 1d-5: Overlap RAM->VRAM H2D promotions on dedicated copy_stream with
                    // grouped MoE w1/w2 compute on compute_stream (hides ~1.41 s H2D behind ~1.73 s compute!).
                    void* copy_s = pager.copy_stream();
                    cudaStream_t h2d_s = (copy_s != nullptr) ? static_cast<cudaStream_t>(copy_s) : stream;
                    const bool use_copy_st = (copy_s != nullptr);
                    if (use_copy_st && !pager.copy_wait_compute(stream, err)) {
                        ok = false;
                    }
                    // Pre-group expert indices (zero GPU work) so H2D runs strictly group-by-group.
                    struct ExpertGroupPlan {
                        size_t g0, g1;
                        int32_t src_start, rows, tiles;
                        bool oversized;
                        int32_t ov_off, ov_cnt;
                    };
                    std::vector<ExpertGroupPlan> plans;
                    plans.reserve(64);
                    {
                        size_t p0 = 0;
                        while (p0 < n_u) {
                            size_t p1 = p0;
                            int grp_rows = 0, grp_tiles = 0;
                            const int src_start = exp_offsets[(size_t) unique_experts[p0]];
                            while (p1 < n_u) {
                                const int e = unique_experts[p1];
                                const int cnt = exp_counts[(size_t) e];
                                if (p1 > p0 && grp_rows + cnt > max_grp_rows) break;
                                if (p1 == p0 && cnt > max_grp_rows) break;
                                if (exp_offsets[(size_t) e] != src_start + grp_rows) break;
                                grp_rows += cnt;
                                grp_tiles += (cnt + 127) / 128;
                                ++p1;
                            }
                            if (p1 == p0) {
                                const int e = unique_experts[p0];
                                const int total_cnt = exp_counts[(size_t) e];
                                int done = 0;
                                while (done < total_cnt) {
                                    const int take = std::min(max_grp_rows, total_cnt - done);
                                    plans.push_back({p0, p0 + 1, src_start + done, take, (take + 127) / 128,
                                                     true, done, take});
                                    done += take;
                                }
                                ++p0;
                            } else {
                                plans.push_back({p0, p1, src_start, grp_rows, grp_tiles, false, 0, 0});
                                p0 = p1;
                            }
                        }
                    }
                    // Fetch/copy group-by-group on copy_stream; compute_stream waits per-group event & runs w1/w2!
                    if (ok && max_grp_rows >= 256) {
                        constexpr size_t kMaxSlots = 1024u;
                        constexpr size_t kPtrB = (kMaxSlots * sizeof(const uint8_t*) + 255u) & ~size_t(255u);
                        constexpr size_t kI32B = (kMaxSlots * sizeof(int32_t) + 255u) & ~size_t(255u);
                        constexpr size_t kLayerMetaB = 4u * kPtrB + 3u * kI32B;
                        static uint8_t* h_meta_ring[28] = {};
                        static bool h_meta_init = false;
                        if (!h_meta_init) {
                            for (int s = 0; s < 28; ++s) {
                                if (cudaHostAlloc(&h_meta_ring[s], kLayerMetaB, cudaHostAllocDefault) != cudaSuccess) {
                                    err = "NEMOCHONK: pinned grouped MoE meta ring alloc failed";
                                    ok = false;
                                    break;
                                }
                            }
                            h_meta_init = ok;
                        }
                        if (!ok) break;
                        static int ring_idx = 0;
                        uint8_t* hm = h_meta_ring[ring_idx];
                        ring_idx = (ring_idx + 1) % 28;

                        uint8_t* base = reinterpret_cast<uint8_t*>(a.gdp_layer_bf16);
                        const size_t xq_b = align256_s((size_t) max_grp_rows * (size_t) LH);
                        const size_t xs_b = align256_s((size_t) max_grp_rows * (size_t) (LH >> 5));
                        const size_t mq_b = align256_s((size_t) max_grp_rows * (size_t) EH);
                        const size_t ms_b = align256_s((size_t) max_grp_rows * (size_t) (EH >> 5));
                        uint8_t* g_xq = base;
                        uint8_t* g_xs = g_xq + xq_b;
                        uint8_t* g_mq = g_xs + xs_b;
                        uint8_t* g_ms = g_mq + mq_b;
                        uint8_t* g_meta = base + data_bytes;
                        if (xq_b + xs_b + mq_b + ms_b > data_bytes || kLayerMetaB > meta_reserve) {
                            ok = false;
                            err = "NEMOCHONK: grouped MoE scratch overflow";
                            break;
                        }
                        const uint8_t** hw1l = reinterpret_cast<const uint8_t**>(hm);
                        const uint8_t** hw1s = reinterpret_cast<const uint8_t**>(hm + kPtrB);
                        const uint8_t** hw2l = reinterpret_cast<const uint8_t**>(hm + 2u * kPtrB);
                        const uint8_t** hw2s = reinterpret_cast<const uint8_t**>(hm + 3u * kPtrB);
                        int32_t* hroff = reinterpret_cast<int32_t*>(hm + 4u * kPtrB);
                        int32_t* hrcnt = reinterpret_cast<int32_t*>(hm + 4u * kPtrB + kI32B);
                        int32_t* htoff = reinterpret_cast<int32_t*>(hm + 4u * kPtrB + 2u * kI32B);
                        const uint8_t** dw1l = reinterpret_cast<const uint8_t**>(g_meta);
                        const uint8_t** dw1s = reinterpret_cast<const uint8_t**>(g_meta + kPtrB);
                        const uint8_t** dw2l = reinterpret_cast<const uint8_t**>(g_meta + 2u * kPtrB);
                        const uint8_t** dw2s = reinterpret_cast<const uint8_t**>(g_meta + 3u * kPtrB);
                        int32_t* droff = reinterpret_cast<int32_t*>(g_meta + 4u * kPtrB);
                        int32_t* drcnt = reinterpret_cast<int32_t*>(g_meta + 4u * kPtrB + kI32B);
                        int32_t* dtoff = reinterpret_cast<int32_t*>(g_meta + 4u * kPtrB + 2u * kI32B);

                        int32_t e_cur = 0, t_cur = 0;
                        std::vector<const uint8_t*> cached_rec(n_u, nullptr);
                        for (size_t pi = 0; pi < plans.size() && ok; ++pi) {
                            const ExpertGroupPlan& pl = plans[pi];
                            const int32_t ne = (int32_t) (pl.g1 - pl.g0);
                            const auto _mf0 = do_prof ? std::chrono::steady_clock::now()
                                                      : std::chrono::steady_clock::time_point{};
                            int grp_r = 0, grp_t = 0;
                            for (int32_t li = 0; li < ne; ++li) {
                                const size_t gi = pl.g0 + (size_t) li;
                                const int e = unique_experts[gi];
                                const uint8_t* rec = cached_rec[gi];
                                if (rec == nullptr) {
                                    if (!pager.fetch(m.ordinal, e, &rec, err, h2d_s)) {
                                        ok = false;
                                        break;
                                    }
                                    cached_rec[gi] = rec;
                                }
                                const int32_t di = e_cur + li;
                                hw1l[di] = rec + cs_w1_layout.low_codes_off;
                                hw1s[di] = rec + cs_w1_layout.scales_off;
                                hw2l[di] = rec + cs_w1_bytes + cs_w2_layout.low_codes_off;
                                hw2s[di] = rec + cs_w1_bytes + cs_w2_layout.scales_off;
                                const int cnt = pl.oversized ? pl.ov_cnt : exp_counts[(size_t) e];
                                hroff[di] = grp_r;
                                hrcnt[di] = cnt;
                                htoff[t_cur + li] = grp_t;
                                grp_r += cnt;
                                grp_t += (cnt + 127) / 128;
                            }
                            if (!ok) break;
                            htoff[t_cur + ne] = grp_t;
                            // Upload this group's pinned metadata slice asynchronously on copy_stream.
                            if (cudaMemcpyAsync(dw1l + e_cur, hw1l + e_cur, (size_t) ne * sizeof(uint8_t*),
                                                cudaMemcpyHostToDevice, h2d_s) != cudaSuccess ||
                                cudaMemcpyAsync(dw1s + e_cur, hw1s + e_cur, (size_t) ne * sizeof(uint8_t*),
                                                cudaMemcpyHostToDevice, h2d_s) != cudaSuccess ||
                                cudaMemcpyAsync(dw2l + e_cur, hw2l + e_cur, (size_t) ne * sizeof(uint8_t*),
                                                cudaMemcpyHostToDevice, h2d_s) != cudaSuccess ||
                                cudaMemcpyAsync(dw2s + e_cur, hw2s + e_cur, (size_t) ne * sizeof(uint8_t*),
                                                cudaMemcpyHostToDevice, h2d_s) != cudaSuccess ||
                                cudaMemcpyAsync(droff + e_cur, hroff + e_cur, (size_t) ne * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, h2d_s) != cudaSuccess ||
                                cudaMemcpyAsync(drcnt + e_cur, hrcnt + e_cur, (size_t) ne * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, h2d_s) != cudaSuccess ||
                                cudaMemcpyAsync(dtoff + t_cur, htoff + t_cur, (size_t) (ne + 1) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, h2d_s) != cudaSuccess) {
                                err = "NEMOCHONK: pinned grouped MoE slice H2D failed";
                                ok = false;
                                break;
                            }
                            if (use_copy_st) {
                                if (!pager.record_copy_event((int) pi, err) ||
                                    !pager.wait_copy_event((int) pi, stream, err)) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (do_prof) prof_add(t_moe_fetch, _mf0, std::chrono::steady_clock::now());

                            const auto _mg0 = do_prof ? std::chrono::steady_clock::now()
                                                      : std::chrono::steady_clock::time_point{};
                            NcMoeGroupMeta gm;
                            gm.num_experts = ne;
                            gm.total_rows = grp_r;
                            gm.total_m_tiles = grp_t;
                            gm.d_w1_low = dw1l + e_cur;
                            gm.d_w1_sc = dw1s + e_cur;
                            gm.d_w2_low = dw2l + e_cur;
                            gm.d_w2_sc = dw2s + e_cur;
                            gm.d_row_off = droff + e_cur;
                            gm.d_row_cnt = drcnt + e_cur;
                            gm.d_tile_off = dtoff + t_cur;
                            gm.d_src_ids = a.c_flat_ids + pl.src_start;
                            gm.d_src_wts = a.c_flat_weights + pl.src_start;
                            gm.w1_chunks = cs_w1_layout.chunks;
                            gm.w1_groups = cs_w1_layout.groups;
                            gm.w2_chunks = cs_w2_layout.chunks;
                            gm.w2_groups = cs_w2_layout.groups;
                            ok = nc_moe_grouped_mlp_sm89(gm, c_latent, c_routed_sum, LH, EH,
                                                         g_xq, g_xs, g_mq, g_ms, err, stream);
                            if (do_prof) prof_add(t_moe_gemm, _mg0, std::chrono::steady_clock::now());
                            e_cur += ne;
                            t_cur += ne + 1;
                        }
                        if (ok && use_copy_st) ok = pager.record_compute_done(stream, err);
                    }
                } else {
                for (int e : unique_experts) {
                    const uint8_t* rec = nullptr;
                    const auto _mf0 = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (!pager.fetch(m.ordinal, e, &rec, err, stream)) {
                        ok = false;
                        break;
                    }
                    if (do_prof) prof_add(t_moe_fetch, _mf0, std::chrono::steady_clock::now());
                    const int off = exp_offsets[(size_t) e];
                    const int bcnt = exp_counts[(size_t) e];
                    const int32_t* d_bids = a.c_flat_ids + off;
                    const float* d_bwts = a.c_flat_weights + off;
                    const uint8_t* cs_w1 = rec;
                    const uint8_t* cs_w2 = rec + cs_w1_bytes;
                    const auto _mg0 = do_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (can_use_sm89_moe) {
                        for (int b0 = 0; b0 < bcnt && ok; b0 += exp_tile_n) {
                            const int bm = std::min(exp_tile_n, bcnt - b0);
                            ok = nc_mxfp4_expert_mlp_gathered_sm89(cs_w1_layout, cs_w1, cs_w2_layout, cs_w2,
                                                                   c_latent, d_bids + b0, bm, LH, EH,
                                                                   sm89_xq, sm89_xs, sm89_mq, sm89_ms, sm89_y,
                                                                   err, stream) &&
                                 nc_scatter_add_rows(c_routed_sum, sm89_y, d_bids + b0, d_bwts + b0, LH, bm, err,
                                                     stream);
                        }
                    } else if (can_cache_exp && bcnt > 8) {
                        ok = nc_mxfp4_dequant_col4_to_bf16(cs_w1_layout, cs_w1, exp_w1_bf16, err, stream) &&
                             nc_mxfp4_dequant_col4_to_bf16(cs_w2_layout, cs_w2, exp_w2_bf16, err, stream);
                        for (int b0 = 0; b0 < bcnt && ok; b0 += tile_n) {
                            const int bm = std::min(tile_n, bcnt - b0);
                            ok = nc_mxfp4_expert_mlp_gathered_bf16(exp_w1_bf16, exp_w2_bf16, c_latent, d_bids + b0,
                                                                   bm, LH, EH, c_bucket_y, err, stream) &&
                                 nc_scatter_add_rows(c_routed_sum, c_bucket_y, d_bids + b0, d_bwts + b0, LH, bm, err,
                                                     stream);
                        }
                    } else {
                        for (int b0 = 0; b0 < bcnt && ok; b0 += tile_n) {
                            const int bm = std::min(tile_n, bcnt - b0);
                            ok = nc_gather_rows(c_latent, d_bids + b0, LH, bm, c_bucket_x, err, stream) &&
                                 nc_mxfp4_linear_codestrips_batched(cs_w1_desc, cs_w1_layout, cs_w1, c_bucket_x, bm, EH,
                                                                    c_bucket_mid, err, stream) &&
                                 nc_clamped_relu2(c_bucket_mid, bm * EH, true, c_bucket_act, err, stream) &&
                                 nc_mxfp4_linear_codestrips_batched(cs_w2_desc, cs_w2_layout, cs_w2, c_bucket_act, bm, LH,
                                                                    c_bucket_y, err, stream) &&
                                 nc_scatter_add_rows(c_routed_sum, c_bucket_y, d_bids + b0, d_bwts + b0, LH, bm, err,
                                                     stream);
                        }
                    }
                    if (do_prof) prof_add(t_moe_gemm, _mg0, std::chrono::steady_clock::now());
                    if (!ok) break;
                }
                }  // end else (!can_grouped_sm89)
                if (!ok) break;
                // Shared expert: native MXFP8xMXFP8 on sm_89+ (zero BF16 weight dequant), BF16 fallback otherwise.
                const auto _ms0 = prof_stamp();
                const uint16_t* sh_w1_bf = m.shared_w1.mxfp8 ? nullptr : m.shared_w1.w;
                const uint16_t* sh_w2_bf = m.shared_w2.mxfp8 ? nullptr : m.shared_w2.w;
                if (!use_native_sm89 && a.gdp_layer_bf16 != nullptr && m.shared_w1.mxfp8 && m.shared_w2.mxfp8) {
                    const size_t n1 = (size_t) m.shared_w1.in * (size_t) m.shared_w1.out;
                    const size_t n2 = (size_t) m.shared_w2.in * (size_t) m.shared_w2.out;
                    if (n1 + n2 <= a.cap_gdp_layer_bf16) {
                        uint16_t* p1 = a.gdp_layer_bf16;
                        uint16_t* p2 = a.gdp_layer_bf16 + n1;
                        ok = nc_mxfp8_dequant_to_bf16(m.shared_w1.wq, m.shared_w1.ws, m.shared_w1.in, m.shared_w1.out,
                                                      p1, err, stream) &&
                             nc_mxfp8_dequant_to_bf16(m.shared_w2.wq, m.shared_w2.ws, m.shared_w2.in, m.shared_w2.out,
                                                      p2, err, stream);
                        if (ok) {
                            sh_w1_bf = p1;
                            sh_w2_bf = p2;
                        }
                    }
                }
                for (int m0 = 0; m0 < C && ok; m0 += tile_n) {
                    const int mm = std::min(tile_n, C - m0);
                    const int64_t h_off = (int64_t) m0 * H;
                    ok = nc_wide_read_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off, H, mm,
                                              bw.ffn_read_f[0], bw.ffn_read_f[1], bw.ffn_read_f[2],
                                              c_read, err, stream) &&
                         nc_rmsnorm_batched(c_read, bw.ffn_norm, H, mm, eps, c_h_ffn, err, stream) &&
                         nc_rmsnorm_batched(c_routed_sum + (int64_t) m0 * LH, m.routed_norm, LH, mm, eps,
                                            c_routed_normed, err, stream) &&
                         nc_linear_batched(c_routed_normed, m.up, LH, H, mm, c_routed_out, err, stream) &&
                         (sh_w1_bf != nullptr
                              ? nc_linear_batched(c_h_ffn, sh_w1_bf, m.shared_w1.in, m.shared_w1.out, mm, c_shared_mid,
                                                  err, stream)
                              : linear_apply_batched_n(m.shared_w1, c_h_ffn, mm, c_shared_mid)) &&
                         nc_clamped_relu2(c_shared_mid, mm * EH, false, c_shared_act, err, stream) &&
                         (sh_w2_bf != nullptr
                              ? nc_linear_batched(c_shared_act, sh_w2_bf, m.shared_w2.in, m.shared_w2.out, mm,
                                                  c_shared_out, err, stream)
                              : linear_apply_batched_n(m.shared_w2, c_shared_act, mm, c_shared_out)) &&
                         nc_add_wide_write_batched(c_S0 + h_off, c_S1 + h_off, c_S2 + h_off,
                                                   c_routed_out, c_shared_out, H, mm,
                                                   bw.ffn_ret_f[0], bw.ffn_ret_f[1], bw.ffn_ret_f[2],
                                                   bw.ffn_write_f[0], bw.ffn_write_f[1], bw.ffn_write_f[2], err, stream);
                }
                if (do_prof) prof_add(t_moe_shared, _ms0, prof_stamp());
                if (do_prof) prof_add(t_moe_comp, _mc0, prof_stamp());
                // Phase 3B.5a: retain this layer's top-ranked experts in pinned RAM (sticky) so late layers'
                // streaming cannot evict early layers before the post-prefill seed.  All experts this layer used
                // are still RAM-resident here, so this is a pure mark (no SSD read).
                if (ok && prefill_seed_enabled && !all_vram_preloaded) {
                    if (!pin_prefill_ram_layer(m.ordinal, err)) {
                        ok = false;
                        break;
                    }
                }
            }
        }
    }

    // 3. Final readout + lm_head ONLY on the last token (C - 1), saving (C - 1) * 1.50 GiB bandwidth!
    if (ok) {
        const auto _pl0 = prof_stamp();
        const int64_t last_off = (int64_t) (C - 1) * H;
        ok = nc_wide_read(c_S0 + last_off, c_S1 + last_off, c_S2 + last_off, H,
                          readout_f[0], readout_f[1], readout_f[2], read_tmp, err, stream) &&
             nc_rmsnorm(read_tmp, final_norm, H, eps, h0, err, stream) &&
             nc_linear(h0, output_w, H, cfg.vocab_size, logits_dev, err, stream);
        if (ok) {
            if (cudaMemcpyAsync(logits_host.data(), logits_dev, (size_t) cfg.vocab_size * sizeof(float),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "NEMOCHONK: chunk logits sync failed";
                ok = false;
            }
        }
        if (do_prof) {
            prof_add(t_lmhead, _pl0, std::chrono::steady_clock::now());
            std::fprintf(stderr,
                         "[nc_profile chunk C=%d] gdp=%.1f ms (unp=%.1f gemm=%.1f rec=%.1f), "
                         "attn=%.1f ms (proj=%.1f idx=%.1f topk=%.1f sp=%.1f), dense=%.1f ms, "
                         "moe_prefetch=%.1f ms, moe_compute=%.1f ms (fetch=%.1f gemm=%.1f sh=%.1f), lmhead=%.1f ms\n",
                         C, t_gdp, t_gdp_unp, t_gdp_gemm, t_gdp_rec,
                         t_attn, t_attn_proj, t_attn_idx, t_attn_topk, t_attn_sp, t_dense,
                         t_moe_pref, t_moe_comp, t_moe_fetch, t_moe_gemm, t_moe_shared, t_lmhead);
        }
    }

    if (!ok) return false;

    int32_t arg = 0;
    float best = logits_host[0];
    for (int i = 1; i < cfg.vocab_size; ++i) {
        if (logits_host[(size_t) i] > best) {
            best = logits_host[(size_t) i];
            arg = i;
        }
    }
    prev_argmax = arg;
    position_val += C;
    return true;
}

bool NcEngine::forward_chunk(const int32_t* toks, int n, std::string& err) {
    if (!impl_) {
        err = "NEMOCHONK: engine not open";
        return false;
    }
    if (n <= 0) return true;
    if (toks == nullptr) {
        err = "NEMOCHONK: forward_chunk received null token pointer";
        return false;
    }
    // Phase 3B.5b: a new request starts with no in-flight promotions and clear decode hit / lookahead accounting.
    if (!impl_->pager.reset_decode_promotions(err)) return false;
    std::fill(impl_->la_pred_n.begin(), impl_->la_pred_n.end(), 0);
    impl_->la_stat_layers = 0;
    impl_->la_stat_pred = 0;
    impl_->la_stat_gated = 0;
    impl_->la_stat_cold = 0;
    impl_->la_stat_cold_used = 0;
    impl_->la_stat_used = 0;
    impl_->la_stat_tokens = 0;
    impl_->la_stat_promoted = 0;
    impl_->la_stat_promoted_bytes = 0;
    impl_->vram_promote_budget = 0;
    // NC-4: the P-core CPU-expert path (and its d=+1 lookahead) is a decode-step path only.  Prompt/prefill calls
    // stay on the GPU expert path, which is also what fills the VRAM expert cache that the decode step later hits
    // (hot VRAM experts -> GPU grouped M1, non-VRAM -> CPU pool).  Restore the flags on every return path.
    const bool saved_cpu_live = impl_->cpu_experts_live;
    const bool saved_la_live = impl_->lookahead_live;
    struct Nc4PrefillScope {
        Impl* im;
        bool cpu;
        bool la;
        ~Nc4PrefillScope() {
            im->cpu_experts_live = cpu;
            im->lookahead_live = la;
        }
    } nc4_scope{impl_.get(), saved_cpu_live, saved_la_live};
    impl_->cpu_experts_live = false;
    impl_->lookahead_live = false;
    if (n > 1 && impl_->bank_is_col4 && !impl_->dump.enabled() && impl_->use_batched_prefill) {
        int win = 32768;
        if (const char* wenv = std::getenv("SLENDER_NC_PREFILL_WIN")) {
            const int parsed = std::atoi(wenv);
            if (parsed >= 2 && parsed <= 32768) win = parsed;
        }
        int done = 0;
        while (done < n) {
            const int step = std::min(win, n - done);
            if (step == 1) {
                if (!impl_->forward(toks[done], err)) return false;
            } else {
                if (!impl_->forward_chunk_batched(toks + done, step, err)) return false;
            }
            done += step;
        }
        // Phase 3B.5c Task 3: while the RAM-KV prefill mirror is reserved in the VRAM slot tail, defer the seed
        // epilogue.  A chunk-end seed would only see the reduced usable slot count (full - reserved) and the
        // cumulative prompt counts are complete only after the last chunk; finalize_ram_kv_for_decode() runs the one
        // full-slot seed from pinned RAM after releasing the reservation, then sets the decode NVMe/RAM-hit baselines.
        if (impl_->ram_kv_enabled && impl_->ram_kv_mirror_live) return true;
        // Phase 3B.5a: the borrowed VRAM tail has been released by forward_chunk_batched (BorrowGuard); with the
        // prefill stream synced, pin the per-layer RAM retention set and bulk-seed the VRAM cache from it.
        if (impl_->prefill_seed_enabled && !impl_->finish_prefill_seed(err)) return false;
        // 3B.5b: decode-side pager attribution starts after prefill + seeding.
        impl_->decode_nvme_base = impl_->pager.nvme_reads();
        impl_->decode_ram_hits_base = impl_->pager.ram_hits();
        return true;
    }
    for (int i = 0; i < n; ++i) {
        if (!impl_->forward(toks[i], err)) return false;
    }
    impl_->decode_nvme_base = impl_->pager.nvme_reads();
    impl_->decode_ram_hits_base = impl_->pager.ram_hits();
    return true;
}
bool NcEngine::reset(std::string& err) {
    if (!impl_) {
        err = "NEMOCHONK: engine not open";
        return false;
    }
    if (!impl_->zero_state(err)) return false;
    // Phase 3B.5c Task 3: a reset releases any reserved RAM-KV prefill mirror (the pager tail slots return to the
    // expert cache) and clears the sparse full-cache pointers; the pinned host KV was zeroed by zero_state.  The
    // next batched prefill re-reserves the mirror; a token-by-token prompt uses the decode RAM-KV path directly.
    if (impl_->ram_kv_mirror_live) {
        impl_->pager.release_tail_reservation();
        impl_->d_ram_kv_mirror = nullptr;
        impl_->ram_kv_mirror_live = false;
        impl_->ram_kv_mirror_dirty = false;
        impl_->clear_ram_kv_caches();
    }
    impl_->position_val = 0;
    impl_->prev_argmax = 0;
    std::fill(impl_->logits_host.begin(), impl_->logits_host.end(), 0.0f);
    // Phase 3B.5a: a fresh sequence starts a fresh prefill frequency count and releases retained RAM marks.
    if (impl_->prefill_seed_enabled) {
        std::fill(impl_->prefill_expert_counts.begin(), impl_->prefill_expert_counts.end(), 0u);
        std::fill(impl_->recent_expert_counts.begin(), impl_->recent_expert_counts.end(), 0u);
        impl_->prefill_tokens_counted = 0;
        impl_->prefill_counts_dirty = false;
        impl_->prefill_seeded = false;
        impl_->prefill_borrowed_tail = false;
        impl_->pager.clear_ram_retained();
    }
    // Phase 3B.5b: fresh request -> drain any in-flight promotion and clear per-request counters.
    if (!impl_->pager.reset_decode_promotions(err)) return false;
    std::fill(impl_->la_pred_n.begin(), impl_->la_pred_n.end(), 0);
    impl_->la_stat_layers = impl_->la_stat_pred = impl_->la_stat_gated = 0;
    impl_->la_stat_cold = impl_->la_stat_cold_used = impl_->la_stat_used = 0;
    impl_->la_stat_tokens = impl_->la_stat_promoted = impl_->la_stat_promoted_bytes = 0;
    impl_->vram_promote_budget = 0;
    return true;
}
uint64_t NcEngine::nvme_reads() const { return impl_ ? impl_->pager.nvme_reads() : 0; }
uint64_t NcEngine::ram_hits() const { return impl_ ? impl_->pager.ram_hits() : 0; }
uint64_t NcEngine::vram_hits() const { return impl_ ? impl_->pager.vram_hits() : 0; }
uint64_t NcEngine::records_fetched() const { return impl_ ? impl_->pager.records_fetched() : 0; }
size_t NcEngine::ram_slots() const { return impl_ ? impl_->pager.ram_slots() : 0; }
int NcEngine::vram_slots() const { return impl_ ? impl_->pager.vram_slots() : 0; }

}  // namespace slender::nemochonk
